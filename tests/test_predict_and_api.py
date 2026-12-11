import io

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from deepfake_detector import evaluate
from deepfake_detector.predict import Predictor


def _png_bytes(path) -> bytes:
    buf = io.BytesIO()
    Image.open(path).save(buf, format="PNG")
    return buf.getvalue()


def _first_image(tiny_dataset, cls="fake"):
    return sorted((tiny_dataset / "test" / cls).glob("*.png"))[0]


def _make_video(tiny_dataset, out_path):
    frames = sorted((tiny_dataset / "test" / "fake").glob("*.png"))
    w = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 64))
    for f in frames:
        w.write(cv2.imread(str(f)))
    w.release()
    return out_path


def test_predictor_image_and_gradcam(tiny_checkpoint, tiny_dataset):
    p = Predictor(tiny_checkpoint, device="cpu")
    img = Image.open(_first_image(tiny_dataset)).convert("RGB")
    res = p.predict_image(img)
    assert res["label"] in {"REAL", "FAKE", "UNCERTAIN"}
    assert 0.0 <= res["prob_fake"] <= 1.0
    overlay = p.gradcam(img)
    assert overlay.size == img.size


def test_predictor_video(tiny_checkpoint, tiny_dataset, tmp_path):
    video = _make_video(tiny_dataset, tmp_path / "clip.mp4")
    res = Predictor(tiny_checkpoint, device="cpu").predict_video(video, num_frames=4)
    assert res["frames_analyzed"] == 4
    assert len(res["frames"]) == 4


def test_evaluate_writes_report(tiny_checkpoint, tiny_dataset, tmp_path):
    m = evaluate.main(["--data-dir", str(tiny_dataset), "--checkpoint", str(tiny_checkpoint),
                       "--num-workers", "0", "--out-dir", str(tmp_path), "--robustness"])
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "confusion_matrix.png").exists()
    assert (tmp_path / "robustness.png").exists()
    assert "jpeg_q50" in m["robustness"]


def test_api(tiny_checkpoint, tiny_dataset, tmp_path, monkeypatch):
    monkeypatch.setenv("DFD_MODEL", str(tiny_checkpoint))
    import api.main as api_main
    api_main._predictor = None  # force reload with the test checkpoint
    client = TestClient(api_main.app)

    h = client.get("/api/health").json()
    assert h["model_loaded"] is True and h["model"] == "simple_cnn"

    assert client.get("/").status_code == 200

    img = _png_bytes(_first_image(tiny_dataset))
    r = client.post("/api/predict/image?gradcam=true&spectrum=true", files={"file": ("x.png", img, "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["label"] in {"REAL", "FAKE", "UNCERTAIN"}
    assert body["gradcam"].startswith("data:image/png;base64,")
    assert body["spectrum"].startswith("data:image/png;base64,")

    bad = client.post("/api/predict/image", files={"file": ("x.txt", b"not an image", "text/plain")})
    assert bad.status_code == 400

    video = _make_video(tiny_dataset, tmp_path / "clip.mp4").read_bytes()
    r = client.post("/api/predict/video?num_frames=3&thumbnails=true", files={"file": ("clip.mp4", video, "video/mp4")})
    assert r.status_code == 200, r.text
    assert r.json()["frames_analyzed"] == 3
    assert r.json()["frames"][0]["thumbnail"].startswith("data:image/jpeg;base64,")


def test_api_without_model(monkeypatch, tmp_path):
    monkeypatch.setenv("DFD_MODEL", str(tmp_path / "missing.pt"))
    import api.main as api_main
    api_main._predictor = None
    client = TestClient(api_main.app)
    assert client.get("/api/health").json()["model_loaded"] is False
    img = Image.fromarray(np.zeros((32, 32, 3), np.uint8))
    buf = io.BytesIO(); img.save(buf, format="PNG")
    r = client.post("/api/predict/image", files={"file": ("x.png", buf.getvalue(), "image/png")})
    assert r.status_code == 503
    api_main._predictor = None
