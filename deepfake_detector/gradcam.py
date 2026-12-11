"""Grad-CAM: highlights the image regions that pushed the model towards 'fake'.

Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via
Gradient-based Localization", ICCV 2017.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module | None = None):
        self.model = model
        self.layer = target_layer if target_layer is not None else model.gradcam_layer()
        self._acts = None
        self._grads = None
        self._handle = self.layer.register_forward_hook(self._hook)

    def _hook(self, _module, _inp, out):
        self._acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "_grads", g))

    def remove(self) -> None:
        self._handle.remove()

    def __call__(self, x: torch.Tensor) -> tuple[np.ndarray, float]:
        """x: (1,3,H,W) normalised tensor. Returns (heatmap HxW in [0,1], prob_fake)."""
        self.model.eval()
        x = x.clone().requires_grad_(True)
        with torch.enable_grad():
            logit = self.model(x)
            self.model.zero_grad(set_to_none=True)
            logit.sum().backward()
        acts, grads = self._acts.detach(), self._grads.detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy(), float(torch.sigmoid(logit.detach()).item())


def overlay_heatmap(img: Image.Image, heatmap: np.ndarray) -> Image.Image:
    """Show where the model looked: cold regions are dimmed and desaturated,
    hot regions keep their colour and get a warm rose-to-amber glow."""
    rgb = np.asarray(img.convert("RGB")).astype(np.float32)
    h, w = rgb.shape[:2]
    hm = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    hm = np.clip(hm, 0, 1)[..., None]
    gray = rgb.mean(axis=2, keepdims=True).repeat(3, axis=2)
    dimmed = gray * 0.35 + 8
    rose = np.array([255, 122, 147], np.float32)   # matches the UI's "AI-generated" colour
    amber = np.array([239, 193, 90], np.float32)
    glow = rose * (1 - hm) + amber * hm
    lit = rgb * 0.55 + glow * 0.45
    out = dimmed * (1 - hm) + lit * hm
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def spectrum_image(img: Image.Image, size: int = 256) -> Image.Image:
    """Log-magnitude Fourier spectrum: the same signal the freq_fusion model's
    frequency branch reads. Periodic generator artifacts appear as bright dots or
    a grid away from the centre."""
    gray = np.asarray(img.convert("L").resize((size, size), Image.BICUBIC), dtype=np.float32)
    spec = np.fft.fftshift(np.fft.fft2(gray - gray.mean()))
    mag = np.log1p(np.abs(spec))
    lo, hi = np.percentile(mag, 1), np.percentile(mag, 99.7)
    t = np.clip((mag - lo) / (hi - lo + 1e-6), 0, 1) ** 1.4
    dark = np.array([21, 26, 35], np.float32)      # page background
    light = np.array([228, 232, 239], np.float32)  # page text
    out = dark * (1 - t[..., None]) + light * t[..., None]
    return Image.fromarray(out.astype(np.uint8))
