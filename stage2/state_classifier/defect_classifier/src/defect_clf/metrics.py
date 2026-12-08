"""Metrics and threshold selection. Pure functions over arrays."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising balanced accuracy (ties -> closest to 0.5)."""
    cands = np.unique(np.concatenate([p, [0.5]]))
    scores = np.array([balanced_accuracy_score(y, p >= t) for t in cands])
    best = cands[scores >= scores.max() - 1e-12]
    return float(best[np.argmin(np.abs(best - 0.5))])


def summarize(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {
        "n": int(len(y)), "threshold": float(threshold),
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision_defect": float(precision_score(y, pred, zero_division=0)),
        "recall_defect": float(recall_score(y, pred, zero_division=0)),
        "specificity_normal": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "f1_defect": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if both else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if both else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
