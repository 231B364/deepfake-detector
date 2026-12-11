"""Classification metrics shared by training and evaluation."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    both_classes = len(np.unique(y_true)) == 2
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_prob)) if both_classes else float("nan"),
        "threshold": float(threshold),
        "n": int(len(y_true)),
    }
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    return out


def best_threshold(y_true, y_prob) -> float:
    """Threshold that maximises Youden's J (TPR - FPR) on validation data."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(np.unique(y_true)) < 2:
        return 0.5
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    pos, neg = y_true == 1, y_true == 0
    j = np.array([(y_prob[pos] >= t).mean() - (y_prob[neg] >= t).mean() for t in grid])
    best = grid[np.isclose(j, j.max())]
    # Several thresholds can tie (e.g. perfectly separated data): prefer the one nearest 0.5.
    return float(best[np.argmin(np.abs(best - 0.5))])
