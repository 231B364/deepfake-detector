"""Download and organise a public real-vs-fake dataset into the layout this
project expects:  data/<name>/{train,val,test}/{real,fake}/

Supported datasets (both on Kaggle):
  cifake     - 120k images (32x32): real CIFAR-10 photos vs Stable Diffusion images
               kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images
  faces140k  - 140k faces (256x256): real FFHQ faces vs StyleGAN faces
               kaggle.com/datasets/xhlulu/140k-real-and-fake-faces

Option A - Kaggle API (needs ~/.kaggle/kaggle.json, see docs/DATASETS.md):
    python scripts/download_dataset.py --name cifake

Option B - you downloaded the .zip in your browser:
    python scripts/download_dataset.py --name cifake --zip ~/Downloads/archive.zip

Use --max-per-class to keep only part of the data (handy on a laptop CPU):
    python scripts/download_dataset.py --name faces140k --max-per-class 5000
"""

from __future__ import annotations

import argparse
import random
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

DATASETS = {
    "cifake": "birdy654/cifake-real-and-ai-generated-synthetic-images",
    "faces140k": "xhlulu/140k-real-and-fake-faces",
}
SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "validation": "val", "test": "test"}
CLASSES = {"real", "fake"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def kaggle_download(slug: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    exe = shutil.which("kaggle")
    base = [exe] if exe else [sys.executable, "-m", "kaggle.cli"]
    cmd = base + ["datasets", "download", "-d", slug, "-p", str(dest), "--unzip"]
    print("Running:", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        sys.exit("Kaggle CLI not found. Run: pip install kaggle   (or use --zip, see docs/DATASETS.md)")
    except subprocess.CalledProcessError:
        sys.exit("Kaggle download failed. Check ~/.kaggle/kaggle.json, accept the dataset's rules on "
                 "kaggle.com, or download the zip manually and pass --zip.")


def find_split_class_dirs(root: Path) -> dict[tuple[str, str], list[Path]]:
    """Find every .../<split>/<real|fake>/ folder below root (case-insensitive)."""
    found: dict[tuple[str, str], list[Path]] = {}
    for d in root.rglob("*"):
        if d.is_dir() and d.name.lower() in CLASSES and d.parent.name.lower() in SPLIT_ALIASES:
            key = (SPLIT_ALIASES[d.parent.name.lower()], d.name.lower())
            found.setdefault(key, []).append(d)
    return found


def organise(raw: Path, out: Path, val_fraction: float, max_per_class: int | None, seed: int) -> None:
    found = find_split_class_dirs(raw)
    if not found:
        sys.exit(f"Could not find <split>/<real|fake> folders inside {raw}. Is this the right dataset?")
    rng = random.Random(seed)
    files: dict[tuple[str, str], list[Path]] = {}
    for key, dirs in found.items():
        files[key] = sorted(p for d in dirs for p in d.rglob("*") if p.suffix.lower() in IMG_EXTS)

    # Carve a validation split out of train if the dataset has none (CIFAKE).
    if not any(k[0] == "val" for k in files):
        for cls in CLASSES:
            tr = files.get(("train", cls), [])
            rng.shuffle(tr)
            n_val = int(len(tr) * val_fraction)
            files[("val", cls)], files[("train", cls)] = tr[:n_val], tr[n_val:]

    for (split, cls), paths in sorted(files.items()):
        if max_per_class:
            cap = max_per_class if split == "train" else max(1, max_per_class // 5)
            rng.shuffle(paths)
            paths = paths[:cap]
        dst = out / split / cls
        dst.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(paths):
            shutil.move(str(p), dst / f"{cls}_{i:06d}{p.suffix.lower()}")
        print(f"  {split:<5} {cls:<4} {len(paths):>7} images -> {dst}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Download + organise a real-vs-fake dataset")
    ap.add_argument("--name", choices=list(DATASETS), required=True)
    ap.add_argument("--zip", default=None, help="Use an already-downloaded zip instead of the Kaggle API")
    ap.add_argument("--out", default=None, help="Default: data/<name>")
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--max-per-class", type=int, default=None, help="Cap train images per class")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-raw", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out or f"data/{args.name}")
    raw = out.parent / f"_{args.name}_raw"
    if args.zip:
        print(f"Extracting {args.zip} ...")
        raw.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.zip) as zf:
            zf.extractall(raw)
    else:
        kaggle_download(DATASETS[args.name], raw)

    print(f"Organising into {out} ...")
    organise(raw, out, args.val_fraction, args.max_per_class, args.seed)
    if not args.keep_raw:
        shutil.rmtree(raw, ignore_errors=True)
    print(f"Done. Train with:\n  python -m deepfake_detector.train --data-dir {out}")


if __name__ == "__main__":
    main()
