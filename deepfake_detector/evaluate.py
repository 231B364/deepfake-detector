"""Evaluate a trained checkpoint on the test split and produce report-ready figures.

Outputs (in --out-dir):
    metrics.json            accuracy, precision, recall, F1, ROC-AUC, confusion counts
    confusion_matrix.png
    roc_curve.png
    robustness.json/.png    (with --robustness) accuracy & AUC under JPEG, blur, resize, noise

Examples:
    python -m deepfake_detector.evaluate --data-dir data/cifake --robustness
    python -m deepfake_detector.evaluate --data-dir data/custom --backend pretrained
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from tqdm import tqdm

from . import DEFAULT_CHECKPOINT
from .checkpoint import load_checkpoint
from .data import jpeg_compress, make_dataset, make_loader
from .metrics import compute_metrics
from .utils import default_num_workers, get_device, get_logger

log = get_logger()


# ----------------------------------------------------------- perturbations
def _downscale(img: Image.Image, factor: float = 0.5) -> Image.Image:
    w, h = img.size
    small = img.resize((max(1, int(w * factor)), max(1, int(h * factor))), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)


def _noise(img: Image.Image, sigma: float = 8.0) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    rng = np.random.default_rng(0)
    arr = np.clip(arr + rng.normal(0, sigma, arr.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


# Named module-level functions (not lambdas) so they can be pickled and sent to
# DataLoader worker processes on Windows / Python 3.14+, which use "spawn"/"forkserver".
def _jpeg_q75(img: Image.Image) -> Image.Image:
    return jpeg_compress(img, 75)


def _jpeg_q50(img: Image.Image) -> Image.Image:
    return jpeg_compress(img, 50)


def _blur_r1(img: Image.Image) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(1.0))


PERTURBATIONS = {
    "clean": None,
    "jpeg_q75": _jpeg_q75,
    "jpeg_q50": _jpeg_q50,
    "blur_r1": _blur_r1,
    "resize_0.5x": _downscale,
    "noise_s8": _noise,
}


@torch.no_grad()
def predict_loader(model, loader, device):
    probs, labels = [], []
    for x, y in tqdm(loader, leave=False, ncols=90, desc="eval"):
        probs.append(torch.sigmoid(model(x.to(device))).float().cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(labels), np.concatenate(probs)


def _plots(y, p, m, out_dir: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    # Confusion matrix
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], ["real", "fake"]); ax.set_yticks([0, 1], ["real", "fake"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion matrix\n{title}")
    fig.tight_layout(); fig.savefig(out_dir / "confusion_matrix.png", dpi=130); plt.close(fig)

    # ROC
    if not np.isnan(m["auc"]):
        fpr, tpr, _ = roc_curve(y, p)
        fig, ax = plt.subplots(figsize=(4.6, 4))
        ax.plot(fpr, tpr, lw=2, label=f"AUC = {m['auc']:.3f}")
        ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.set_title(f"ROC curve\n{title}"); ax.legend(loc="lower right"); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(out_dir / "roc_curve.png", dpi=130); plt.close(fig)


def _robustness_plot(rows: dict, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(rows)
    acc = [rows[n]["accuracy"] for n in names]
    auc = [rows[n]["auc"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.2, acc, 0.4, label="accuracy")
    ax.bar(x + 0.2, auc, 0.4, label="ROC-AUC")
    ax.set_xticks(x, names, rotation=20); ax.set_ylim(0, 1.05)
    ax.set_title("Robustness to common image degradations"); ax.legend(); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(out_dir / "robustness.png", dpi=130); plt.close(fig)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description="Evaluate a deepfake detector")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--backend", default="checkpoint", choices=["checkpoint", "pretrained"],
                    help="'pretrained' evaluates the ready-made Smaug detector instead of a checkpoint")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=default_num_workers())
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", default="outputs/eval")
    ap.add_argument("--robustness", action="store_true", help="Also test under perturbations")
    args = ap.parse_args(argv)

    if args.backend == "pretrained":
        from .pretrained import PretrainedPredictor

        pretrained = PretrainedPredictor(device=args.device)
        ckpt = pretrained.ckpt

        def run(pre_transform=None):
            ds_ = make_dataset(args.data_dir, args.split, ckpt["img_size"], limit=args.limit)
            paths = [path for path, _ in ds_.samples]
            return np.array(ds_.labels, dtype=np.float32), pretrained.predict_paths(paths, pre_transform)
    else:
        device = get_device(args.device)
        model, ckpt = load_checkpoint(args.checkpoint, device)

        def run(pre_transform=None):
            ds_ = make_dataset(args.data_dir, args.split, ckpt["img_size"], limit=args.limit,
                               pre_transform=pre_transform)
            return predict_loader(model, make_loader(ds_, args.batch_size, False, args.num_workers), device)

    thr = float(ckpt.get("threshold", 0.5))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    title = f"{ckpt['model_name']} on {Path(args.data_dir).name}/{args.split}"

    y, p = run()
    m = compute_metrics(y, p, thr)
    source = args.checkpoint if args.backend == "checkpoint" else "pretrained"
    m.update({"model": ckpt["model_name"], "checkpoint": str(source), "split": args.split})
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=2))
    _plots(y, p, m, out_dir, title)

    print("\n| Metric | Value |\n|---|---|")
    for k in ("accuracy", "precision", "recall", "f1", "auc"):
        print(f"| {k} | {m[k]:.4f} |")
    print(f"| threshold | {thr:.3f} |\n| images | {m['n']} |\n")

    if args.robustness:
        rows = {"clean": {k: m[k] for k in ("accuracy", "auc", "f1")}}
        for name, fn in PERTURBATIONS.items():
            if fn is None:
                continue
            yp, pp = run(fn)
            mp = compute_metrics(yp, pp, thr)
            rows[name] = {k: mp[k] for k in ("accuracy", "auc", "f1")}
            log.info(f"{name:<12} acc {mp['accuracy']:.4f}  AUC {mp['auc']:.4f}")
        (out_dir / "robustness.json").write_text(json.dumps(rows, indent=2))
        _robustness_plot(rows, out_dir)
        print("| Condition | Accuracy | AUC | F1 |\n|---|---|---|---|")
        for k, r in rows.items():
            print(f"| {k} | {r['accuracy']:.4f} | {r['auc']:.4f} | {r['f1']:.4f} |")
        m["robustness"] = rows

    log.info(f"Saved metrics and figures to {out_dir}")
    return m


if __name__ == "__main__":
    main()
