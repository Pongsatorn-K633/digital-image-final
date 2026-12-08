"""Training: grouped cross-validation (out-of-fold predictions) and final fit."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone

from .balance import balance_training_set
from .classifier import build_head, predict_proba
from .config import Config
from .splits import assign_folds, check_no_leakage


def _fit(X, y, aug, train_sources, cfg: Config, template):
    """Fit one head; with `aug` = (Xaug, aug_index) add augmented normals of the training sources
    and random-oversample normals to balance the classes."""
    if aug is None:
        return template.fit(X, y), None
    Xaug, aidx = aug
    m = aidx["source"].isin(train_sources).to_numpy()
    Xt, yt, info = balance_training_set(X, y, Xaug[m], aidx["label"].to_numpy()[m], cfg.train.oversample, cfg.train.seed)
    return template.fit(Xt, yt), info


def cross_validate(X: np.ndarray, index: pd.DataFrame, cfg: Config, aug=None) -> pd.DataFrame:
    """Out-of-fold probabilities. Returns index + `fold` + `prob`. Validation folds are never augmented."""
    folds = assign_folds(index, cfg.train.n_folds, cfg.train.seed)
    check_no_leakage(index, folds)
    y = index["label"].to_numpy()
    oof = np.zeros(len(index))
    template = build_head(cfg.model, cfg.train.seed)
    for k in range(cfg.train.n_folds):
        tr, va = folds != k, folds == k
        head, info = _fit(X[tr], y[tr], aug, set(index['source'][tr]), cfg, clone(template))
        if info: print(f"fold {k}: train balance {info}")
        oof[va] = predict_proba(head, X[va])
    return index.assign(fold=folds, prob=oof)


def fit_final(X: np.ndarray, y: np.ndarray, cfg: Config, aug=None, index: pd.DataFrame | None = None):
    head, info = _fit(X, y, aug, set(index["source"]) if index is not None else set(), cfg,
                      build_head(cfg.model, cfg.train.seed))
    if info: print(f"final fit: train balance {info}")
    return head
