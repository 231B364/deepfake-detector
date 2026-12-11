"""Saving and loading model checkpoints (weights + everything needed for inference)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import torch

from . import CLASS_NAMES, __version__
from .models import build_model


def save_checkpoint(path: str | Path, model, model_name: str, img_size: int,
                    threshold: float = 0.5, metrics: dict | None = None,
                    train_args: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": model_name,
            "img_size": img_size,
            "threshold": threshold,
            "class_names": CLASS_NAMES,
            "state_dict": model.state_dict(),
            "metrics": metrics or {},
            "train_args": train_args or {},
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "version": __version__,
        },
        path,
    )


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu"):
    """Return (model_in_eval_mode, checkpoint_dict)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Train a model first "
            "(see README: 'Quick start') or pass --checkpoint <path>."
        )
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt
