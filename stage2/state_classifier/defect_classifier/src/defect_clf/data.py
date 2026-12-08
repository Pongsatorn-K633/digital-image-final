"""Build and validate the labeled index (one row per crop). No torch here."""
from __future__ import annotations

import warnings

import pandas as pd

from .config import DataConfig

INDEX_COLUMNS = ["source", "filename", "path", "label", "prediction", *DataConfig.score_columns]


def source_from_csv_name(name: str, cfg: DataConfig) -> str:
    return name.removeprefix(cfg.csv_prefix).removesuffix(cfg.csv_suffix)


def build_index(cfg: DataConfig = DataConfig()) -> pd.DataFrame:
    """Join every CSV with its crop folder. Drops unlabeled / unmatched rows with a warning."""
    frames = []
    for csv_path in sorted(cfg.csv_root.glob(cfg.csv_glob)):
        source = source_from_csv_name(csv_path.name, cfg)
        df = pd.read_csv(csv_path)
        if "actual" not in df.columns:
            warnings.warn(f"{csv_path.name}: no 'actual' column, source skipped")
            continue
        df["source"] = source
        df["label"] = pd.to_numeric(df["actual"], errors="coerce")
        df["path"] = df["filename"].map(lambda f, s=source: cfg.image_root / s / f)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no CSVs matched {cfg.csv_root / cfg.csv_glob}")

    index = pd.concat(frames, ignore_index=True)
    bad_label = ~index["label"].isin([0, 1])
    missing_file = ~index["path"].map(lambda p: p.is_file())
    if (bad_label | missing_file).any():
        warnings.warn(f"dropping {int((bad_label | missing_file).sum())} rows "
                      f"({int(bad_label.sum())} bad label, {int(missing_file.sum())} missing image)")
    index = index[~(bad_label | missing_file)].copy()
    if index.duplicated(["source", "filename"]).any():
        raise ValueError("duplicate (source, filename) rows in CSVs")
    index["label"] = index["label"].astype(int)
    return index[INDEX_COLUMNS].reset_index(drop=True)
