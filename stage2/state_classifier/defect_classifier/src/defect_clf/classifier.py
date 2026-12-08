"""Classification head (sklearn) and its persistence."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ModelConfig


def build_head(cfg: ModelConfig, seed: int = 0) -> Pipeline:
    return Pipeline([
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(C=cfg.C, class_weight="balanced", max_iter=5000, random_state=seed)),
    ])


def save_model(head: Pipeline, cfg: ModelConfig, threshold: float, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"head": head, "model_cfg": asdict(cfg), "threshold": threshold}, path)


def load_model(path: Path) -> tuple[Pipeline, ModelConfig, float]:
    blob = joblib.load(path)
    return blob["head"], ModelConfig(**blob["model_cfg"]), blob["threshold"]


def predict_proba(head: Pipeline, X: np.ndarray) -> np.ndarray:
    return head.predict_proba(X)[:, 1]
