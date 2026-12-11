"""FastAPI backend: serves the web app and a JSON API used by the web app and
the Chrome extension.

Run from the repository root:
    python -m uvicorn api.main:app --reload --port 8000
then open http://127.0.0.1:8000  (interactive API docs: http://127.0.0.1:8000/docs)

Environment variables:
    DFD_BACKEND     checkpoint | pretrained   (default checkpoint)
                    "pretrained" uses the ready-made Smaug detector, no training needed
                    (pip install -r requirements-pretrained.txt first)
    DFD_MODEL       checkpoint path   (default models/deepfake_detector.pt)
    DFD_FACE_CROP   "1" to crop faces before classifying (for face-swap models)
    DFD_DEVICE      auto | cpu | cuda | mps
"""

from __future__ import annotations

import base64
import io
import os
import tempfile
import threading
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from deepfake_detector import DEFAULT_CHECKPOINT, __version__
from deepfake_detector.predict import VIDEO_EXTS, Predictor
from deepfake_detector.pretrained import load_predictor

MAX_IMAGE_MB = 15
MAX_VIDEO_MB = 150
STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="Deepfake Detector API",
    version=__version__,
    description="Detect AI-generated / manipulated images and videos.",
)
# The Chrome extension and local dev pages call this API from other origins.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_predictor: Optional[Predictor] = None
_load_error: Optional[str] = None
_lock = threading.Lock()  # PyTorch models aren't guaranteed thread-safe for Grad-CAM hooks


def model_path() -> str:
    return os.getenv("DFD_MODEL", DEFAULT_CHECKPOINT)


def backend() -> str:
    return os.getenv("DFD_BACKEND", "checkpoint").strip().lower()


def get_predictor() -> Predictor:
    global _predictor, _load_error
    if _predictor is None:
        try:
            _predictor = load_predictor(
                backend(),
                model_path(),
                device=os.getenv("DFD_DEVICE", "auto"),
                face_crop=os.getenv("DFD_FACE_CROP", "0") == "1",
            )
            _load_error = None
        except (OSError, ImportError, ValueError) as exc:  # missing file/packages, no internet
            _load_error = str(exc)
            raise HTTPException(503, detail=_load_error) from exc
    return _predictor


def _read_limited(upload: UploadFile, max_mb: int) -> bytes:
    data = upload.file.read(max_mb * 1024 * 1024 + 1)
    if len(data) > max_mb * 1024 * 1024:
        raise HTTPException(413, detail=f"File too large (max {max_mb} MB)")
    if not data:
        raise HTTPException(400, detail="Empty file")
    return data


def _to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format=fmt, **({"quality": 82} if fmt == "JPEG" else {}))
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------------------------- routes
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    """Is the server up, and is a trained model available?"""
    try:
        info = get_predictor().info()
        return {"status": "ok", "model_loaded": True, "version": __version__, **info}
    except HTTPException:
        return {"status": "ok", "model_loaded": False, "version": __version__,
                "error": _load_error, "model_path": model_path(), "backend": backend()}


@app.post("/api/reload")
def reload_model():
    """Reload the checkpoint from disk (after you retrain)."""
    global _predictor
    with _lock:
        _predictor = None
        return {"reloaded": True, **get_predictor().info()}


@app.post("/api/predict/image")
def predict_image(
    file: UploadFile = File(..., description="JPG / PNG / WEBP / BMP image"),
    gradcam: bool = Query(False, description="Also return a Grad-CAM heatmap (slower)"),
    spectrum: bool = Query(False, description="Also return the image's Fourier spectrum"),
):
    predictor = get_predictor()
    data = _read_limited(file, MAX_IMAGE_MB)
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(400, detail="Could not read this file as an image") from exc

    with _lock:
        result = predictor.predict_image(img)
        if gradcam and predictor.supports_gradcam:
            result["gradcam"] = _to_data_url(predictor.gradcam(img))
        if spectrum:
            result["spectrum"] = _to_data_url(predictor.spectrum(img))
    result.update({"filename": file.filename, "width": img.width, "height": img.height,
                   "model": predictor.ckpt["model_name"]})
    return result


@app.post("/api/predict/video")
def predict_video(
    file: UploadFile = File(..., description="MP4 / AVI / MOV / MKV / WEBM video"),
    num_frames: int = Query(16, ge=1, le=64, description="Frames to sample"),
    thumbnails: bool = Query(False, description="Include a small JPEG of every sampled frame"),
):
    predictor = get_predictor()
    suffix = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
    if suffix not in VIDEO_EXTS:
        raise HTTPException(400, detail=f"Unsupported video type {suffix}. Use one of {sorted(VIDEO_EXTS)}")
    data = _read_limited(file, MAX_VIDEO_MB)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(data)
        tmp.close()
        with _lock:
            result = predictor.predict_video(tmp.name, num_frames, thumbnails=thumbnails)
        for entry in result["frames"]:
            if "thumbnail" in entry:
                entry["thumbnail"] = _to_data_url(entry["thumbnail"], fmt="JPEG")
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    finally:
        os.unlink(tmp.name)
    result.update({"filename": file.filename, "model": predictor.ckpt["model_name"]})
    return result
