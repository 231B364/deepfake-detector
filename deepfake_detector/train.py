"""Train a deepfake detector.

Examples
--------
Quick CPU demo (synthetic data, ~1-2 minutes):
    python -m deepfake_detector.train --data-dir data/demo --model simple_cnn --img-size 128 --epochs 5

Real training (CIFAKE / 140k faces, GPU recommended):
    python -m deepfake_detector.train --data-dir data/cifake --model efficientnet_b0 --epochs 10
    python -m deepfake_detector.train --data-dir data/cifake --model freq_fusion --epochs 10
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from . import DEFAULT_CHECKPOINT
from .checkpoint import save_checkpoint
from .data import class_counts, make_dataset, make_loader
from .metrics import best_threshold, compute_metrics
from .models import MODEL_NAMES, build_model, count_parameters
from .utils import default_num_workers, get_device, get_logger, set_seed

log = get_logger()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train a deepfake / AI-image detector")
    p.add_argument("--data-dir", required=True, help="Folder containing train/ val/ (test/)")
    p.add_argument("--model", default="efficientnet_b0", choices=MODEL_NAMES)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=3, help="Early stopping patience (epochs)")
    p.add_argument("--limit-train", type=int, default=None, help="Use at most N training images")
    p.add_argument("--limit-val", type=int, default=None, help="Use at most N validation images")
    p.add_argument("--no-pretrained", action="store_true", help="Do not download ImageNet weights")
    p.add_argument("--num-workers", type=int, default=default_num_workers())
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | mps")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--run-name", default=None, help="Default: <model>_<timestamp>")
    p.add_argument("--export", default=DEFAULT_CHECKPOINT,
                   help="Copy the best checkpoint here (used by the API). Pass '' to skip.")
    return p.parse_args(argv)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, desc=""):
    train = optimizer is not None
    model.train(train)
    losses, probs, labels = [], [], []
    use_amp = scaler is not None
    for x, y in tqdm(loader, desc=desc, leave=False, ncols=90):
        x, y = x.to(device), y.to(device).float()
        with torch.set_grad_enabled(train):
            amp_ctx = torch.autocast(device_type="cuda") if use_amp else contextlib.nullcontext()
            with amp_ctx:
                logits = model(x)
                loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
        losses.append(loss.item() * x.size(0))
        probs.append(torch.sigmoid(logits.detach().float()).cpu().numpy())
        labels.append(y.cpu().numpy())
    probs_np, labels_np = np.concatenate(probs), np.concatenate(labels)
    return float(np.sum(losses) / len(labels_np)), labels_np, probs_np


def plot_history(history: list[dict], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(ep, [h["train_loss"] for h in history], marker="o", label="train")
    axes[0].plot(ep, [h["val_loss"] for h in history], marker="o", label="val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("epoch"); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].plot(ep, [h["train_acc"] for h in history], marker="o", label="train acc")
    axes[1].plot(ep, [h["val_acc"] for h in history], marker="o", label="val acc")
    axes[1].plot(ep, [h["val_auc"] for h in history], marker="s", label="val AUC")
    axes[1].set_title("Accuracy / AUC"); axes[1].set_xlabel("epoch"); axes[1].legend(); axes[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main(argv=None) -> Path:
    args = parse_args(argv)
    set_seed(args.seed)
    device = get_device(args.device)
    run_name = args.run_name or f"{args.model}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = Path(args.runs_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- data ----
    train_ds = make_dataset(args.data_dir, "train", args.img_size, train=True,
                            limit=args.limit_train, seed=args.seed)
    val_ds = make_dataset(args.data_dir, "val", args.img_size, train=False,
                          limit=args.limit_val, seed=args.seed)
    log.info(f"Device: {device} | train {class_counts(train_ds)} | val {class_counts(val_ds)}")
    train_dl = make_loader(train_ds, args.batch_size, True, args.num_workers)
    val_dl = make_loader(val_ds, args.batch_size, False, args.num_workers)

    # ---- model ----
    model = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    log.info(f"Model: {args.model} ({count_parameters(model) / 1e6:.2f}M trainable params)")

    counts = class_counts(train_ds)
    pos_weight = torch.tensor([counts["real"] / max(1, counts["fake"])], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)  # handles class imbalance
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    history, best_score, best_epoch, bad_epochs = [], -1.0, 0, 0
    best_path = run_dir / "best.pt"
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_y, tr_p = run_epoch(model, train_dl, criterion, device, optimizer, scaler,
                                        desc=f"epoch {epoch}/{args.epochs} train")
        va_loss, va_y, va_p = run_epoch(model, val_dl, criterion, device, desc="          val")
        scheduler.step()

        tr_m = compute_metrics(tr_y, tr_p)
        va_m = compute_metrics(va_y, va_p)
        row = {
            "epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
            "train_acc": tr_m["accuracy"], "val_acc": va_m["accuracy"],
            "val_auc": va_m["auc"], "val_f1": va_m["f1"], "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        log.info(f"epoch {epoch:>2} | loss {tr_loss:.4f}/{va_loss:.4f} | "
                 f"acc {tr_m['accuracy']:.3f}/{va_m['accuracy']:.3f} | "
                 f"val AUC {va_m['auc']:.3f} | val F1 {va_m['f1']:.3f}")

        score = va_m["auc"] if not np.isnan(va_m["auc"]) else va_m["accuracy"]
        if score > best_score:
            best_score, best_epoch, bad_epochs = score, epoch, 0
            thr = best_threshold(va_y, va_p)
            final_val = compute_metrics(va_y, va_p, thr)
            save_checkpoint(best_path, model, args.model, args.img_size, thr, final_val, vars(args))
            log.info(f"  -> new best (score {score:.4f}), threshold {thr:.3f}, saved {best_path}")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                log.info(f"Early stopping: no improvement for {args.patience} epochs")
                break

    save_checkpoint(run_dir / "last.pt", model, args.model, args.img_size, 0.5, {}, vars(args))
    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    plot_history(history, run_dir / "training_curves.png")

    summary = {"run_name": run_name, "model": args.model, "best_epoch": best_epoch,
               "best_val_score": best_score, "minutes": round((time.time() - t0) / 60, 2)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    log.info(f"Done in {summary['minutes']} min. Best epoch {best_epoch}. Outputs in {run_dir}")

    if args.export:
        export = Path(args.export)
        export.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(best_path, export)
        log.info(f"Exported best model to {export} (the API and predict.py use this by default)")
    return best_path


if __name__ == "__main__":
    main()
