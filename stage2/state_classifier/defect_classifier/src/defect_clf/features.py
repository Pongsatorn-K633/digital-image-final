"""Feature assembly with an on-disk cache (backbone is frozen, so features are reusable)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .backbone import extract_features
from .config import Config, DataConfig, ModelConfig


def _cache_path(index: pd.DataFrame, cfg: ModelConfig, cache_dir: Path) -> Path:
    key = "|".join(index["path"].astype(str)) + f"|{cfg.backbone}|{cfg.image_size}|{cfg.use_tta_flip}"
    return cache_dir / f"{cfg.backbone}_{hashlib.md5(key.encode()).hexdigest()[:10]}.npy"


def embed(index: pd.DataFrame, cfg: ModelConfig, cache_dir: Path | None = None) -> np.ndarray:
    if cache_dir is None:
        return extract_features(index["path"].tolist(), cfg)
    path = _cache_path(index, cfg, cache_dir)
    if path.exists():
        return np.load(path)
    feats = extract_features(index["path"].tolist(), cfg)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, feats)
    return feats


def build_matrix(index: pd.DataFrame, cfg: Config, use_cache: bool = True) -> np.ndarray:
    """Embeddings, optionally concatenated with the WinCLIP scores."""
    X = embed(index, cfg.model, cfg.train.cache_dir if use_cache else None)
    if cfg.model.use_winclip_scores:
        X = np.hstack([X, index[list(DataConfig.score_columns)].to_numpy(np.float32)])
    return X
