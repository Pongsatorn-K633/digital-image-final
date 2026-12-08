"""Evaluation reports on a table with columns label / prob / (optional) prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import summarize


def evaluate_oof(oof: pd.DataFrame, threshold: float) -> dict:
    y, p = oof["label"].to_numpy(), oof["prob"].to_numpy()
    report = {"model": summarize(y, p, threshold)}
    if "prediction" in oof:  # WinCLIP zero-shot baseline, for reference
        base = (oof["prediction"] == "defect").astype(float).to_numpy()
        report["winclip_baseline"] = summarize(y, base, 0.5)
    if "anomaly_score" in oof:
        report["winclip_score_auc"] = {k: summarize(y, oof[k].to_numpy(), 0.5)["roc_auc"]
                                       for k in ("anomaly_score", "text_score", "visual_ref_score")}
    return report


def per_fold(oof: pd.DataFrame, threshold: float) -> pd.DataFrame:
    rows = [{"fold": k, **summarize(g["label"].to_numpy(), g["prob"].to_numpy(), threshold)}
            for k, g in oof.groupby("fold")]
    return pd.DataFrame(rows)


def format_report(report: dict) -> str:
    keys = ["n", "accuracy", "balanced_accuracy", "recall_defect", "specificity_normal",
            "precision_defect", "f1_defect", "roc_auc", "pr_auc", "tn", "fp", "fn", "tp"]
    lines = []
    for name in ("model", "winclip_baseline"):
        if name in report:
            lines.append(f"[{name}]  " + "  ".join(
                f"{k}={report[name][k]:.3f}" if isinstance(report[name][k], float) else f"{k}={report[name][k]}"
                for k in keys))
    if "winclip_score_auc" in report:
        lines.append("[winclip raw-score ROC-AUC] " + "  ".join(
            f"{k}={v:.3f}" for k, v in report["winclip_score_auc"].items()))
    return "\n".join(lines)
