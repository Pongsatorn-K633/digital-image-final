"""Predict on new crops with a saved model."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .backbone import extract_features
from .classifier import load_model, predict_proba

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    return sorted(p for p in target.rglob("*") if p.suffix.lower() in IMG_EXT)


def predict_paths(paths: list[Path], model_path: Path, scores: pd.DataFrame | None = None,
                  threshold: float | None = None) -> pd.DataFrame:
    head, mcfg, saved_threshold = load_model(model_path)
    threshold = saved_threshold if threshold is None else threshold
    X = extract_features(paths, mcfg)
    if mcfg.use_winclip_scores:
        if scores is None:
            raise ValueError("this model needs WinCLIP scores; not supported for raw inference")
    prob = predict_proba(head, X) if len(paths) else np.array([])
    return pd.DataFrame({"path": [str(p) for p in paths], "prob_defect": prob,
                         "pred": (prob >= threshold).astype(int)})
