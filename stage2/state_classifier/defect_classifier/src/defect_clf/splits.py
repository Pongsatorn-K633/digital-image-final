"""Leakage-free CV splits: all crops of one source image stay in the same fold."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def assign_folds(index: pd.DataFrame, n_folds: int, seed: int) -> np.ndarray:
    """Return a fold id per row, grouped by `source` and stratified by `label`."""
    folds = np.full(len(index), -1, dtype=int)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, val_idx) in enumerate(splitter.split(index, index["label"], index["source"])):
        folds[val_idx] = k
    return folds


def check_no_leakage(index: pd.DataFrame, folds: np.ndarray) -> None:
    n_folds_per_source = pd.Series(folds, index=index.index).groupby(index["source"]).nunique()
    if (n_folds_per_source > 1).any():
        raise AssertionError("a source image appears in more than one fold")
