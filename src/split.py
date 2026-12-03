"""The fixed data split (seed 42), shared by all three stages as splits/split_seed42.csv.

Columns
-------
image        file stem, e.g. C2__101 (the BMP is SKU1/<folder>/<image>.bmp)
folder       Cam2 Normal | Cam2 Defect | Cam2 Test
label        normal | defect   (Cam2 Test: all 25 are defective, confirmed by the team; no boxes or types yet)
split        train | val | test   (defects: 17 train / 5 val for Stages 2 & 3)
stage1_role  fit  -> builds the PatchCore memory bank (normal images only)
             tune -> picks the threshold tau (10 normal + all 22 defect images)
             test -> final numbers, touched once (10 held-out normal + 25 Cam2 Test)

Stage 1 reads its images from one folder per step, built from the CSV by make_stage1_folders():

    data/stage1/1_fit/normal                    41
    data/stage1/2_tune/normal                   10
    data/stage1/2_tune/defect                   22
    data/stage1/3_inference/heldout_normal      10
    data/stage1/3_inference/test_defective      25

The files are hard links to SKU1/ (same file, no extra disk space). SKU1/ itself is never changed,
because Stages 2 and 3 use it too.
"""
from __future__ import annotations

import csv
import os
import re
import shutil

import numpy as np

FOLDERS = ("Cam2 Normal", "Cam2 Defect", "Cam2 Test")
FIELDS = ("image", "folder", "label", "split", "stage1_role")
STAGE1_GROUPS = {  # (stage1_role, label) -> sub-folder of data/stage1
    ("fit", "normal"): "1_fit/normal",
    ("tune", "normal"): "2_tune/normal",
    ("tune", "defect"): "2_tune/defect",
    ("test", "normal"): "3_inference/heldout_normal",
    ("test", "defect"): "3_inference/test_defective",
}


def _stems(data_dir: str, folder: str) -> list[str]:
    names = [f[:-4] for f in os.listdir(os.path.join(data_dir, folder)) if f.lower().endswith(".bmp")]
    return sorted(names, key=lambda s: int(re.sub(r"\D", "", s)))


def make_split(data_dir: str, seed: int = 42, n_train: int = 41, n_val: int = 10, n_defect_train: int = 17) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    normals = _stems(data_dir, "Cam2 Normal")
    order = rng.permutation(len(normals))
    for rank, i in enumerate(order):
        split = "train" if rank < n_train else "val" if rank < n_train + n_val else "test"
        role = {"train": "fit", "val": "tune", "test": "test"}[split]
        rows.append(dict(image=normals[i], folder="Cam2 Normal", label="normal", split=split, stage1_role=role))
    defects = _stems(data_dir, "Cam2 Defect")
    order = rng.permutation(len(defects))
    for rank, i in enumerate(order):
        split = "train" if rank < n_defect_train else "val"
        rows.append(dict(image=defects[i], folder="Cam2 Defect", label="defect", split=split, stage1_role="tune"))
    for s in _stems(data_dir, "Cam2 Test"):
        rows.append(dict(image=s, folder="Cam2 Test", label="defect", split="test", stage1_role="test"))
    return rows


def load_split(csv_path: str, data_dir: str | None = None, seed: int = 42) -> list[dict]:
    """Read the split CSV; create it first (from `data_dir`) if it does not exist yet."""
    if not os.path.exists(csv_path):
        if data_dir is None:
            raise FileNotFoundError(csv_path)
        rows = make_split(data_dir, seed)
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def stage1_group(row: dict) -> str:
    """Sub-folder of data/stage1 for this image, e.g. '3_inference/test_defective'."""
    return STAGE1_GROUPS[(row["stage1_role"], row["label"])]


def stage1_path(row: dict, stage1_dir: str) -> str:
    return os.path.join(stage1_dir, *stage1_group(row).split("/"), row["image"] + ".bmp")


def make_stage1_folders(rows: list[dict], data_dir: str, stage1_dir: str, copy: bool = False) -> dict:
    """Put every Stage-1 image in its step folder (hard link to SKU1/, or a copy if linking fails or copy=True).

    Safe to run again: files already in place are kept. Returns counts per folder plus what was done.
    """
    done = {"linked": 0, "copied": 0, "kept": 0}
    for r in rows:
        src = os.path.join(data_dir, r["folder"], r["image"] + ".bmp")
        dst = stage1_path(r, stage1_dir)
        if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src):
            done["kept"] += 1
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst):
            os.remove(dst)  # a stale file from an older split
        try:
            if copy:
                raise OSError("copy requested")
            os.link(src, dst)
            done["linked"] += 1
        except OSError:
            shutil.copy2(src, dst)
            done["copied"] += 1
    counts, extra = {}, []
    for group in STAGE1_GROUPS.values():
        want = {r["image"] + ".bmp" for r in rows if stage1_group(r) == group}
        folder = os.path.join(stage1_dir, *group.split("/"))
        have = {f for f in os.listdir(folder) if f.lower().endswith(".bmp")} if os.path.isdir(folder) else set()
        counts[group] = len(want & have)
        extra += [f"{group}/{f}" for f in sorted(have - want)]  # reported, never deleted
    with open(os.path.join(stage1_dir, "README.txt"), "w", encoding="utf-8") as f:
        f.write("Stage 1 images, one folder per step (built from splits/split_seed42.csv by\n"
                "python scripts/make_stage1_folders.py). The BMPs are hard links to SKU1/: the same files,\n"
                "no extra disk space. Do not edit them here; change the split and rebuild instead.\n\n"
                + "".join(f"{g:<30} {n:>3} images\n" for g, n in counts.items()))
    return {"counts": counts, "extra": extra, **done}
