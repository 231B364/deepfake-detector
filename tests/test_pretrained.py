"""Tests for the pretrained backend. The real model is ~1 GB and needs internet, so a
small stand-in with the same call signature (images, crops, batch_size) -> list[float]
replaces it here."""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from deepfake_detector import evaluate, pretrained
from deepfake_detector.pretrained import PRETRAINED_NAME, PretrainedPredictor, load_predictor


class FakeDetector:
    """Mimics SmaugImageDetect: returns P(AI) from mean brightness, records calls."""

    device = "cpu"

    def __init__(self):
        self.calls = []

    @classmethod
    def from_pretrained(cls, path, device=None):
        return cls()

    def __call__(self, images, crops=3, batch_size=16):
        assert crops in (1, 3)
        self.calls.append((len(images), crops))
        return [float(np.asarray(im, dtype=np.float32).mean() / 255.0) for im in images]


@pytest.fixture
def fake_model(monkeypatch, tmp_path):
    monkeypatch.setattr(pretrained, "_load_detector_class", lambda repo, rev: (FakeDetector, tmp_path))


def _img(value: int) -> Image.Image:
    return Image.new("RGB", (64, 48), (value, value, value))


def test_verdicts_follow_probability():
    p = PretrainedPredictor(detector=FakeDetector())
    assert p.predict_image(_img(250))["label"] == "FAKE"
    assert p.predict_image(_img(5))["label"] == "REAL"
    assert p.predict_image(_img(128))["label"] == "UNCERTAIN"
    assert p.info()["model"] == PRETRAINED_NAME
    assert p.supports_gradcam is False


def test_crops_option_is_passed_through():
    det = FakeDetector()
    PretrainedPredictor(detector=det, crops=1).predict_image(_img(200))
    assert det.calls == [(1, 1)]
    with pytest.raises(ValueError):
        PretrainedPredictor(detector=det, crops=2)


def test_load_predictor_builds_pretrained(fake_model):
    p = load_predictor("pretrained")
    assert isinstance(p, PretrainedPredictor)
    with pytest.raises(ValueError):
        load_predictor("nope")


def test_predict_paths_and_video(tiny_dataset, tmp_path):
    from tests.test_predict_and_api import _make_video

    p = PretrainedPredictor(detector=FakeDetector())
    paths = sorted((tiny_dataset / "test" / "real").glob("*.png"))
    probs = p.predict_paths(paths, batch_size=3)
    assert probs.shape == (len(paths),) and ((probs >= 0) & (probs <= 1)).all()
    res = p.predict_video(_make_video(tiny_dataset, tmp_path / "clip.mp4"), num_frames=4)
    assert res["frames_analyzed"] == 4


def test_evaluate_with_pretrained_backend(fake_model, tiny_dataset, tmp_path):
    m = evaluate.main(["--data-dir", str(tiny_dataset), "--backend", "pretrained",
                       "--out-dir", str(tmp_path), "--robustness"])
    assert m["model"] == PRETRAINED_NAME
    assert (tmp_path / "metrics.json").exists()
    assert "blur_r1" in m["robustness"]


def test_api_with_pretrained_backend(fake_model, monkeypatch):
    monkeypatch.setenv("DFD_BACKEND", "pretrained")
    import api.main as api_main

    api_main._predictor = None
    try:
        client = TestClient(api_main.app)
        h = client.get("/api/health").json()
        assert h["model_loaded"] is True and h["model"] == PRETRAINED_NAME

        buf = io.BytesIO()
        _img(240).save(buf, format="PNG")
        r = client.post("/api/predict/image?gradcam=true&spectrum=true",
                        files={"file": ("x.png", buf.getvalue(), "image/png")})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["label"] == "FAKE" and body["model"] == PRETRAINED_NAME
        assert "gradcam" not in body  # not supported for this backend
        assert body["spectrum"].startswith("data:image/png;base64,")
    finally:
        api_main._predictor = None
