"""Small shared helpers: device selection, seeding, logging."""

from __future__ import annotations

import logging
import os
import random

import numpy as np
import torch


def get_logger(name: str = "deepfake_detector") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def get_device(preference: str = "auto") -> torch.device:
    """Pick 'cuda' (NVIDIA GPU), 'mps' (Apple Silicon) or 'cpu'."""
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def default_num_workers() -> int:
    """Data-loader workers. Kept low because most student laptops have few cores."""
    cpus = os.cpu_count() or 1
    return max(0, min(4, cpus - 1))
