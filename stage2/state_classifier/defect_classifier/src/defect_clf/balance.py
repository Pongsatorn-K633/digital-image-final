"""Class balancing for the training folds only: augment the minority (normal) class with
rotations / flips, then random-oversample whatever gap is left. Validation data is never touched."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# the 7 non-identity dihedral transforms (rotate / flip); chosen at random per image
TRANSFORMS = {
    "rot90": lambda im: im.transpose(Image.ROTATE_90),
    "rot180": lambda im: im.transpose(Image.ROTATE_180),
    "rot270": lambda im: im.transpose(Image.ROTATE_270),
    "flip_h": lambda im: im.transpose(Image.FLIP_LEFT_RIGHT),
    "flip_v": lambda im: im.transpose(Image.FLIP_TOP_BOTTOM),
    "flip_h_rot90": lambda im: im.transpose(Image.FLIP_LEFT_RIGHT).transpose(Image.ROTATE_90),
    "flip_h_rot270": lambda im: im.transpose(Image.FLIP_LEFT_RIGHT).transpose(Image.ROTATE_270),
}


def make_augmented_normals(index: pd.DataFrame, out_dir: Path, per_image: int, seed: int) -> pd.DataFrame:
    """Write `per_image` transformed copies of every normal (label 0) crop; return their index rows.
    Each copy keeps its original `source`, so cross-validation keeps it in the same fold (no leakage)."""
    rng = np.random.default_rng(seed)
    names = list(TRANSFORMS)
    rows = []
    for r in index[index["label"] == 0].itertuples():
        for name in rng.choice(names, size=min(per_image, len(names)), replace=False):
            dst = out_dir / r.source / f"{Path(r.filename).stem}__{name}.png"
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(r.path) as im:
                    TRANSFORMS[name](im.convert("RGB")).save(dst)
            rows.append({**r._asdict(), "filename": dst.name, "path": dst})
    cols = [c for c in index.columns]
    return pd.DataFrame(rows)[cols].reset_index(drop=True)


def balance_training_set(X: np.ndarray, y: np.ndarray, Xaug: np.ndarray, yaug: np.ndarray,
                         oversample: bool, seed: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Original train rows + augmented normals, then (optionally) random oversampling of normals
    (with replacement) until both classes have the same size."""
    Xt, yt = np.vstack([X, Xaug]) if len(Xaug) else X, np.concatenate([y, yaug])
    info = {"defect": int((yt == 1).sum()), "normal_orig": int((y == 0).sum()),
            "normal_after_aug": int((yt == 0).sum()), "oversampled": 0}
    gap = int((yt == 1).sum() - (yt == 0).sum())
    if oversample and gap > 0:
        rng = np.random.default_rng(seed)
        pick = rng.choice(np.flatnonzero(yt == 0), size=gap, replace=True)
        Xt, yt = np.vstack([Xt, Xt[pick]]), np.concatenate([yt, yt[pick]])
        info["oversampled"] = gap
    info["normal_final"] = int((yt == 0).sum())
    return Xt, yt, info
