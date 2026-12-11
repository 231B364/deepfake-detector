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


def overlay_heatmap(img: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a [0,1] heatmap (any size) over a PIL image."""
    rgb = np.asarray(img.convert("RGB"))
    h, w = rgb.shape[:2]
    hm = cv2.resize((heatmap * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
    color = cv2.cvtColor(cv2.applyColorMap(hm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(rgb, 1 - alpha, color, alpha, 0)
    return Image.fromarray(blended)
