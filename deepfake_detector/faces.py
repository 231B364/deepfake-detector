"""Optional face cropping.

Deepfake *face-swap* datasets (FaceForensics++, Celeb-DF, DFDC) work much better
when the model only sees the face. We use OpenCV's built-in Haar cascade so no
extra model download is needed. If no face is found, the full image is used.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


class FaceCropper:
    def __init__(self, margin: float = 0.3, min_size: int = 40):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(cascade_path)
        if self.detector.empty():
            raise RuntimeError(f"Could not load face detector from {cascade_path}")
        self.margin = margin
        self.min_size = min_size

    def __call__(self, img: Image.Image) -> Image.Image:
        return self.crop(img)[0]

    def crop(self, img: Image.Image) -> tuple[Image.Image, bool]:
        """Return (cropped_image, face_found)."""
        rgb = np.asarray(img.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        faces = self.detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(self.min_size, self.min_size)
        )
        if len(faces) == 0:
            return img, False
        # Largest face wins.
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        mx, my = int(w * self.margin), int(h * self.margin)
        H, W = gray.shape
        x0, y0 = max(0, x - mx), max(0, y - my)
        x1, y1 = min(W, x + w + mx), min(H, y + h + my)
        return img.crop((x0, y0, x1, y1)), True
