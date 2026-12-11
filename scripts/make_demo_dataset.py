"""Generate a small SYNTHETIC real-vs-fake dataset so the whole pipeline can be
tested in a couple of minutes, with no downloads and no GPU.

How the two classes differ (this mimics a real phenomenon):
  * "real" images are rendered at full resolution and get camera-like sensor noise.
  * "fake" images are rendered at 1/4 resolution and upsampled the way GAN /
    diffusion decoders do (nearest-neighbour + a periodic 2x2 "checkerboard"
    pattern from transposed convolutions), with no sensor noise.

These upsampling fingerprints are exactly what real detectors pick up on
(see Frank et al., ICML 2020, "Leveraging Frequency Analysis for Deep Fake Image
Recognition"). The demo data is NOT a substitute for a real dataset: use it to
check that everything runs, then train on CIFAKE / 140k faces (docs/DATASETS.md).

Usage:
    python scripts/make_demo_dataset.py --out data/demo
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def _content(rng: np.random.Generator, size: int) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    a = rng.uniform(0, 2 * np.pi)
    g = np.cos(a) * xx + np.sin(a) * yy
    g = (g - g.min()) / (g.max() - g.min() + 1e-6)
    c1, c2 = rng.uniform(20, 235, 3), rng.uniform(20, 235, 3)
    img = (c1 * (1 - g[..., None]) + c2 * g[..., None]).astype(np.uint8)
    img = np.ascontiguousarray(img)
    s = size / 128.0
    for _ in range(int(rng.integers(3, 9))):
        color = tuple(int(v) for v in rng.uniform(0, 255, 3))
        kind = rng.integers(0, 3)
        cx, cy = (int(v) for v in rng.uniform(0, size, 2))
        if kind == 0:
            cv2.circle(img, (cx, cy), int(rng.uniform(6, 30) * s), color, -1, cv2.LINE_AA)
        elif kind == 1:
            axes = (int(rng.uniform(8, 40) * s), int(rng.uniform(4, 20) * s))
            cv2.ellipse(img, (cx, cy), axes, float(rng.uniform(0, 180)), 0, 360, color, -1, cv2.LINE_AA)
        else:
            x2, y2 = (int(v) for v in rng.uniform(0, size, 2))
            cv2.line(img, (cx, cy), (x2, y2), color, max(1, int(rng.uniform(1, 5) * s)), cv2.LINE_AA)
    return cv2.GaussianBlur(img, (3, 3), 0)


def make_real(rng: np.random.Generator, size: int) -> np.ndarray:
    img = _content(rng, size).astype(np.float32)
    img += rng.normal(0, rng.uniform(2.5, 6.0), img.shape)  # sensor noise
    return np.clip(img, 0, 255).astype(np.uint8)


def make_fake(rng: np.random.Generator, size: int) -> np.ndarray:
    img = _content(rng, size // 4)
    for _ in range(2):  # two 2x "decoder" upsampling stages
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST).astype(np.float32)
        eps = rng.uniform(0.03, 0.07)
        h, w = img.shape[:2]
        pattern = np.array([[1 + eps, 1 - eps], [1 - eps, 1 + eps]], np.float32)
        img = img * np.tile(pattern, (h // 2, w // 2))[..., None]
        img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0.6)
    return img


def main(argv=None):
    ap = argparse.ArgumentParser(description="Create a synthetic demo dataset")
    ap.add_argument("--out", default="data/demo")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--n-train", type=int, default=400, help="images per class")
    ap.add_argument("--n-val", type=int, default=100, help="images per class")
    ap.add_argument("--n-test", type=int, default=100, help="images per class")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    out = Path(args.out)
    counts = {"train": args.n_train, "val": args.n_val, "test": args.n_test}
    for split_i, (split, n) in enumerate(counts.items()):
        for cls, fn in (("real", make_real), ("fake", make_fake)):
            d = out / split / cls
            d.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(args.seed * 1000 + split_i * 10 + (cls == "fake"))
            for i in range(n):
                img = fn(rng, args.size)
                cv2.imwrite(str(d / f"{cls}_{i:05d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    total = 2 * sum(counts.values())
    print(f"Created {total} synthetic images in {out}/{{train,val,test}}/{{real,fake}}")


if __name__ == "__main__":
    main()
