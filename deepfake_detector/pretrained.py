"""Use a ready-made, pretrained AI-image detector instead of a checkpoint you trained.

The models you train with this repo are only as good as their training data, and
modern generators (GPT Image, Nano Banana / Gemini, Midjourney 7, FLUX.2, ...) are
very hard to catch without a large, up-to-date dataset. This module wraps an
open-source detector that was trained on those generators, so the CLI, the web app
and the evaluation script can use it with no training at all.

Model: abacusai/Smaug-AI-Image-Detector (Apache-2.0)
    https://huggingface.co/abacusai/Smaug-AI-Image-Detector
    A fine-tune of Google's EmbeddingGemma-2 (439M parameters). Each image is scored
    on up to three 528x528 crops at native resolution, so fine generator traces are
    not destroyed by downscaling. Runs on CUDA, Apple Silicon or CPU (~1 GB).

Install the extra packages once:
    pip install -r requirements-pretrained.txt

The weights (~1 GB) download from Hugging Face on first use and are cached
(%USERPROFILE%\\.cache\\huggingface on Windows, ~/.cache/huggingface elsewhere).

Usage:
    python -m deepfake_detector.predict photo.jpg --backend pretrained
    set DFD_BACKEND=pretrained && python -m uvicorn api.main:app --port 8000
    python -m deepfake_detector.evaluate --data-dir data/custom --backend pretrained
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

from .predict import Predictor

PRETRAINED_REPO = "abacusai/Smaug-AI-Image-Detector"
# Pinned commit: the repo ships Python code that we import, so we only run a version
# that has been reviewed. To try a newer release, change this hash (or pass revision=).
PRETRAINED_REVISION = "c7c95951e04a87b884a4ad479401b1128c3903bd"
PRETRAINED_NAME = "smaug_pretrained"  # shown as "model" in the API / web app

_INSTALL_HINT = (
    "The pretrained detector needs extra packages. Install them with:\n"
    "    pip install -r requirements-pretrained.txt"
)


def _load_detector_class(repo: str, revision: str):
    """Download the model repo (cached) and import its SmaugImageDetect class."""
    try:
        from huggingface_hub import snapshot_download
        import sentence_transformers  # noqa: F401  (imported by the model's own code)
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc

    try:
        path = Path(snapshot_download(repo, revision=revision))
    except Exception as exc:  # network/proxy/auth errors come in many types
        raise OSError(
            f"Could not download {repo} from Hugging Face ({type(exc).__name__}: {exc}). "
            "The first run needs internet access to huggingface.co; after that the cached "
            "copy is used."
        ) from exc
    module_file = path / "smaug_image_detect.py"
    if not module_file.exists():
        raise FileNotFoundError(f"{module_file} missing from {repo}@{revision}")
    spec = importlib.util.spec_from_file_location("smaug_image_detect", module_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SmaugImageDetect, path


class PretrainedPredictor(Predictor):
    """Same interface as `Predictor` (images, videos, verdicts, spectrum), backed by
    the pretrained Smaug detector. Grad-CAM is not available for this model."""

    supports_gradcam = False

    def __init__(self, device: str = "auto", face_crop: bool = False, crops: int = 3,
                 threshold: float = 0.5, repo: str = PRETRAINED_REPO,
                 revision: str = PRETRAINED_REVISION, detector=None):
        if crops not in (1, 3):
            raise ValueError("crops must be 1 (faster) or 3 (more accurate)")
        self.crops = crops
        self.threshold = float(threshold)
        self.repo, self.revision = repo, revision
        if detector is None:  # `detector` lets tests inject a stand-in
            cls, path = _load_detector_class(repo, revision)
            detector = cls.from_pretrained(str(path), device=None if device == "auto" else device)
        self.detector = detector
        self.device = getattr(detector, "device", device)
        self.model = None
        self.img_size = 528
        self.transform = None
        # Mirrors the checkpoint dict so the API/web app can treat both backends alike.
        self.ckpt = {"model_name": PRETRAINED_NAME, "img_size": self.img_size,
                     "threshold": self.threshold, "created_at": None, "metrics": {}}
        self.face_cropper = None
        if face_crop:
            from .faces import FaceCropper
            self.face_cropper = FaceCropper()

    def info(self) -> dict:
        return {
            "model": PRETRAINED_NAME,
            "backend": "pretrained",
            "source": f"https://huggingface.co/{self.repo}",
            "revision": self.revision,
            "img_size": self.img_size,
            "crops": self.crops,
            "threshold": round(self.threshold, 4),
            "trained_at": None,
            "val_metrics": {},
            "device": str(self.device),
            "face_crop": self.face_cropper is not None,
        }

    def _probs(self, imgs: list[Image.Image], batch_size: int = 16) -> np.ndarray:
        if not imgs:
            return np.array([])
        out = self.detector(list(imgs), crops=self.crops, batch_size=batch_size)
        return np.asarray(out, dtype=np.float32).reshape(-1)

    def gradcam(self, img: Image.Image) -> Image.Image:
        raise NotImplementedError("Grad-CAM is only available for models trained with this repo")

    def predict_paths(self, paths: list[Path], pre_transform: Optional[Callable] = None,
                      batch_size: int = 16) -> np.ndarray:
        """Probabilities for many image files, loading them in batches (for evaluation)."""
        from tqdm import tqdm

        probs = []
        for i in tqdm(range(0, len(paths), batch_size), leave=False, ncols=90, desc="eval"):
            batch = []
            for p in paths[i:i + batch_size]:
                with Image.open(p) as im:
                    img = im.convert("RGB")
                if pre_transform is not None:
                    img = pre_transform(img)
                batch.append(self._prepare(img)[0])
            probs.append(self._probs(batch, batch_size))
        return np.concatenate(probs) if probs else np.array([])


BACKENDS = ("checkpoint", "pretrained")


def load_predictor(backend: str = "checkpoint", checkpoint: Optional[str] = None,
                   device: str = "auto", face_crop: bool = False, crops: int = 3) -> Predictor:
    """Build the right predictor for `backend` ('checkpoint' or 'pretrained')."""
    if backend == "pretrained":
        return PretrainedPredictor(device=device, face_crop=face_crop, crops=crops)
    if backend == "checkpoint":
        from . import DEFAULT_CHECKPOINT

        return Predictor(checkpoint or DEFAULT_CHECKPOINT, device=device, face_crop=face_crop)
    raise ValueError(f"Unknown backend '{backend}'. Choose from {BACKENDS}")
