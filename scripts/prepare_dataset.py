"""Split your OWN collection of real and fake images into train/val/test.

Use this when you collect images yourself (e.g. real photos from your phone and
fakes generated with Stable Diffusion, Midjourney, DALL-E, etc.).

    python scripts/prepare_dataset.py --real-dir my_real --fake-dir my_fake --out data/custom
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Split folders of real/fake images into train/val/test")
    ap.add_argument("--real-dir", required=True)
    ap.add_argument("--fake-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--move", action="store_true", help="Move instead of copy (saves disk space)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    op = shutil.move if args.move else shutil.copy2
    for cls, src in (("real", args.real_dir), ("fake", args.fake_dir)):
        files = sorted(p for p in Path(src).rglob("*") if p.suffix.lower() in IMG_EXTS)
        if not files:
            raise SystemExit(f"No images found in {src}")
        rng.shuffle(files)
        n_test, n_val = int(len(files) * args.test), int(len(files) * args.val)
        splits = {"test": files[:n_test], "val": files[n_test:n_test + n_val], "train": files[n_test + n_val:]}
        for split, paths in splits.items():
            dst = Path(args.out) / split / cls
            dst.mkdir(parents=True, exist_ok=True)
            for i, p in enumerate(paths):
                op(str(p), dst / f"{cls}_{i:06d}{p.suffix.lower()}")
            print(f"  {split:<5} {cls:<4} {len(paths):>6} images")
    print(f"Done -> {args.out}")


if __name__ == "__main__":
    main()
