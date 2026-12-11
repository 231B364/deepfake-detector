"""Run a trained detector on images, folders or videos.

Examples
--------
    python -m deepfake_detector.predict path/to/photo.jpg
    python -m deepfake_detector.predict path/to/folder --gradcam-dir outputs/gradcam
    python -m deepfake_detector.predict clip.mp4 --frames 24 --face-crop
    python -m deepfake_detector.predict photo.jpg --json
    python -m deepfake_detector.predict photo.jpg --backend pretrained   # no training needed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image

from . import DEFAULT_CHECKPOINT
from .checkpoint import load_checkpoint
from .data import IMG_EXTS, build_transforms
from .gradcam import GradCAM, overlay_heatmap, spectrum_image
from .utils import get_device

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
MIN_CONFIDENCE = 0.60  # below this confidence the verdict is reported as UNCERTAIN


class Predictor:
    """Loads a checkpoint once, then classifies any number of images / videos."""

    supports_gradcam = True

    def __init__(self, checkpoint: str | Path = DEFAULT_CHECKPOINT, device: str = "auto",
                 face_crop: bool = False):
        self.device = get_device(device)
        self.model, self.ckpt = load_checkpoint(checkpoint, self.device)
        self.img_size = int(self.ckpt["img_size"])
        self.threshold = float(self.ckpt.get("threshold", 0.5))
        self.transform = build_transforms(self.img_size, train=False)
        self.face_cropper = None
        if face_crop:
            from .faces import FaceCropper
            self.face_cropper = FaceCropper()

    # ------------------------------------------------------------------ info
    def info(self) -> dict:
        return {
            "model": self.ckpt["model_name"],
            "img_size": self.img_size,
            "threshold": round(self.threshold, 4),
            "trained_at": self.ckpt.get("created_at"),
            "val_metrics": {k: v for k, v in self.ckpt.get("metrics", {}).items()
                            if k in ("accuracy", "auc", "f1", "precision", "recall", "n")},
            "device": str(self.device),
            "face_crop": self.face_cropper is not None,
        }

    # ------------------------------------------------------------- internals
    def _prepare(self, img: Image.Image) -> tuple[Image.Image, bool]:
        img = img.convert("RGB")
        if self.face_cropper is not None:
            return self.face_cropper.crop(img)
        return img, False

    def _verdict(self, p: float) -> dict:
        # confidence = how far p is from the decision threshold, rescaled to [0.5, 1]
        if p >= self.threshold:
            conf = 0.5 + 0.5 * (p - self.threshold) / max(1e-6, 1 - self.threshold)
        else:
            conf = 0.5 + 0.5 * (self.threshold - p) / max(1e-6, self.threshold)
        if conf < MIN_CONFIDENCE:
            label = "UNCERTAIN"
        else:
            label = "FAKE" if p >= self.threshold else "REAL"
        return {"label": label, "prob_fake": round(p, 4), "confidence": round(float(conf), 4),
                "threshold": round(self.threshold, 4)}

    @torch.no_grad()
    def _probs(self, imgs: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(imgs), batch_size):
            x = torch.stack([self.transform(im) for im in imgs[i:i + batch_size]]).to(self.device)
            out.append(torch.sigmoid(self.model(x)).float().cpu().numpy())
        return np.concatenate(out) if out else np.array([])

    # ---------------------------------------------------------------- images
    def predict_image(self, img: Image.Image) -> dict:
        prepared, face = self._prepare(img)
        p = float(self._probs([prepared])[0])
        res = self._verdict(p)
        res["face_found"] = face if self.face_cropper is not None else None
        return res

    def gradcam(self, img: Image.Image) -> Image.Image:
        """Return the (face-cropped, if enabled) image with a Grad-CAM heatmap overlay."""
        prepared, _ = self._prepare(img)
        x = self.transform(prepared).unsqueeze(0).to(self.device)
        cam = GradCAM(self.model)
        try:
            heatmap, _ = cam(x)
        finally:
            cam.remove()
        view = prepared.copy()
        view.thumbnail((512, 512))
        return overlay_heatmap(view, heatmap)

    def spectrum(self, img: Image.Image) -> Image.Image:
        """Fourier spectrum of the (face-cropped, if enabled) image, for display."""
        prepared, _ = self._prepare(img)
        return spectrum_image(prepared)

    # ---------------------------------------------------------------- videos
    @staticmethod
    def sample_frames(path: str | Path, num_frames: int = 16) -> list[tuple[int, Image.Image]]:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        frames: list[tuple[int, Image.Image]] = []
        if total > 0:
            wanted = sorted(set(np.linspace(0, total - 1, num=min(num_frames, total)).astype(int)))
            for idx in wanted:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if ok:
                    frames.append((int(idx), Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))))
        if not frames:  # some codecs don't report length / support seeking: read sequentially
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            all_frames, idx = [], 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                all_frames.append((idx, frame))
                idx += 1
            keep = np.linspace(0, len(all_frames) - 1, num=min(num_frames, len(all_frames))).astype(int) \
                if all_frames else []
            frames = [(all_frames[i][0], Image.fromarray(cv2.cvtColor(all_frames[i][1], cv2.COLOR_BGR2RGB)))
                      for i in keep]
        cap.release()
        if not frames:
            raise ValueError(f"No frames could be read from {path}")
        return frames

    def predict_video(self, path: str | Path, num_frames: int = 16,
                      thumbnails: bool = False, thumb_size: int = 160) -> dict:
        """Classify sampled frames and average them. With thumbnails=True each frame
        entry also carries a small PIL image under 'thumbnail' (used by the web app)."""
        frames = self.sample_frames(path, num_frames)
        prepared = [self._prepare(im) for _, im in frames]
        probs = self._probs([im for im, _ in prepared])
        # Aggregate: mean probability; also report how many frames individually look fake.
        mean_p = float(np.mean(probs))
        res = self._verdict(mean_p)
        res.update({
            "frames_analyzed": len(frames),
            "fake_frame_ratio": round(float(np.mean(probs >= self.threshold)), 4),
            "max_prob_fake": round(float(np.max(probs)), 4),
            "frames": [{"frame": idx, "prob_fake": round(float(p), 4)}
                       for (idx, _), p in zip(frames, probs)],
            "fps": self._fps(path),
            "faces_found": int(sum(f for _, f in prepared)) if self.face_cropper else None,
        })
        if thumbnails:
            for entry, (_, im) in zip(res["frames"], frames):
                thumb = im.copy()
                thumb.thumbnail((thumb_size, thumb_size))
                entry["thumbnail"] = thumb
        return res

    @staticmethod
    def _fps(path: str | Path) -> float | None:
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
        cap.release()
        return round(float(fps), 3) if fps and fps > 0 else None


# ---------------------------------------------------------------------- CLI
def _collect(inputs: list[str]) -> list[Path]:
    paths: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            paths += sorted(q for q in p.rglob("*") if q.suffix.lower() in IMG_EXTS | VIDEO_EXTS)
        elif p.exists():
            paths.append(p)
        else:
            print(f"[skip] not found: {p}")
    return paths


def main(argv: Optional[list[str]] = None) -> list[dict]:
    ap = argparse.ArgumentParser(description="Detect deepfake / AI-generated images and videos")
    ap.add_argument("inputs", nargs="+", help="Image/video files or folders")
    ap.add_argument("--backend", default="checkpoint", choices=["checkpoint", "pretrained"],
                    help="'checkpoint': a model you trained (--checkpoint). 'pretrained': the "
                         "ready-made Smaug detector (pip install -r requirements-pretrained.txt)")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--face-crop", action="store_true", help="Crop to the largest face first")
    ap.add_argument("--fast", action="store_true", help="Pretrained backend: score 1 crop instead of 3")
    ap.add_argument("--frames", type=int, default=16, help="Frames to sample per video")
    ap.add_argument("--gradcam-dir", default=None, help="Save Grad-CAM heatmaps for images here")
    ap.add_argument("--json", action="store_true", help="Print results as JSON")
    args = ap.parse_args(argv)

    from .pretrained import load_predictor

    predictor = load_predictor(args.backend, args.checkpoint, args.device, args.face_crop,
                               crops=1 if args.fast else 3)
    if args.gradcam_dir and not predictor.supports_gradcam:
        print("[note] Grad-CAM isn't available for the pretrained backend; skipping --gradcam-dir")
        args.gradcam_dir = None
    gradcam_dir = Path(args.gradcam_dir) if args.gradcam_dir else None
    if gradcam_dir:
        gradcam_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for path in _collect(args.inputs):
        try:
            if path.suffix.lower() in VIDEO_EXTS:
                res = predictor.predict_video(path, args.frames)
            else:
                with Image.open(path) as im:
                    img = im.convert("RGB")
                res = predictor.predict_image(img)
                if gradcam_dir:
                    out = gradcam_dir / f"{path.stem}_gradcam.png"
                    predictor.gradcam(img).save(out)
                    res["gradcam"] = str(out)
        except Exception as exc:  # keep going on bad files
            res = {"label": "ERROR", "error": str(exc)}
        res["file"] = str(path)
        results.append(res)
        if not args.json:
            if res["label"] == "ERROR":
                print(f"{path}: ERROR - {res['error']}")
            else:
                extra = f"  ({res['frames_analyzed']} frames)" if "frames_analyzed" in res else ""
                print(f"{res['label']:>9}  P(fake)={res['prob_fake']:.3f}  "
                      f"confidence={res['confidence']:.0%}  {path}{extra}")
    if args.json:
        print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
