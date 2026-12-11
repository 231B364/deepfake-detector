"""Turn a VIDEO deepfake dataset (FaceForensics++, Celeb-DF, DFDC ...) into an
image dataset of face crops.

Important: videos are split into train/val/test BEFORE frames are extracted, so
frames of the same video never appear in both train and test (that would leak
information and give fake-high accuracy - a classic viva question!).

    python scripts/extract_frames.py --real-videos videos/real --fake-videos videos/fake \
        --out data/celebdf --frames-per-video 10 --face-crop
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow running from repo root

from deepfake_detector.predict import VIDEO_EXTS, Predictor  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description="Extract (face) frames from real/fake videos")
    ap.add_argument("--real-videos", required=True)
    ap.add_argument("--fake-videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames-per-video", type=int, default=10)
    ap.add_argument("--face-crop", action="store_true")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--max-videos", type=int, default=None, help="Per class")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    cropper = None
    if args.face_crop:
        from deepfake_detector.faces import FaceCropper
        cropper = FaceCropper()

    rng = random.Random(args.seed)
    for cls, src in (("real", args.real_videos), ("fake", args.fake_videos)):
        vids = sorted(p for p in Path(src).rglob("*") if p.suffix.lower() in VIDEO_EXTS)
        rng.shuffle(vids)
        if args.max_videos:
            vids = vids[: args.max_videos]
        n_test, n_val = int(len(vids) * args.test), int(len(vids) * args.val)
        splits = {"test": vids[:n_test], "val": vids[n_test:n_test + n_val], "train": vids[n_test + n_val:]}
        for split, split_vids in splits.items():
            dst = Path(args.out) / split / cls
            dst.mkdir(parents=True, exist_ok=True)
            saved = 0
            for v in split_vids:
                try:
                    frames = Predictor.sample_frames(v, args.frames_per_video)
                except ValueError as exc:
                    print(f"  [skip] {exc}")
                    continue
                for idx, img in frames:
                    if cropper is not None:
                        img, found = cropper.crop(img)
                        if not found:
                            continue
                    img.save(dst / f"{v.stem}_f{idx:05d}.jpg", quality=95)
                    saved += 1
            print(f"  {split:<5} {cls:<4} {len(split_vids):>5} videos -> {saved:>6} frames")
    print(f"Done -> {args.out}")


if __name__ == "__main__":
    main()
