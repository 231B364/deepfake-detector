# Scripts

Run all scripts from the **repository root**. Add `--help` to any of them to see every option.

| Script | What it does | Example |
|---|---|---|
| `make_demo_dataset.py` | Creates a small synthetic dataset for testing the pipeline (no download) | `python scripts/make_demo_dataset.py --out data/demo` |
| `download_dataset.py` | Downloads CIFAKE or 140k faces from Kaggle (or uses a zip you downloaded) and organises it | `python scripts/download_dataset.py --name cifake --max-per-class 5000` |
| `prepare_dataset.py` | Splits your own `real/` and `fake/` folders into train/val/test | `python scripts/prepare_dataset.py --real-dir my_real --fake-dir my_fake --out data/custom` |
| `extract_frames.py` | Turns a video dataset into face-crop images, split by video (no leakage) | `python scripts/extract_frames.py --real-videos v/real --fake-videos v/fake --out data/celebdf --face-crop` |

Dataset details and download links: [`docs/DATASETS.md`](../docs/DATASETS.md).
