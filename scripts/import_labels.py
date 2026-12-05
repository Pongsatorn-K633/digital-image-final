"""Bring hand-drawn labels made on the RAW photos (2448 x 2048 BMP) into the aligned carton (2176 x 1488).

    python scripts/import_labels.py groundtruth_label.zip      # or a folder with the same files

The labels were drawn on the raw BMPs (YOLO export: data.yaml + labels/train/<image>.txt, classes 0 scratch, 1 ink),
but every stage works on the aligned carton (src/preprocess.py: rotate by the carton's tilt, crop to the carton
minus 8 px, resize to 2176 x 1488). Each labelled box goes through that same transform:
  4 corners -> the same rotation matrix -> minus the crop origin -> scaled to 2176 x 1488 -> the box around them.
The tilt is 1-2 degrees, so the box grows by a few px at most; it still holds the whole defect.

Writes (tracked in git):
  data/labels/raw_frame/<image>.txt   the labels exactly as drawn (raw-photo coordinates), for reference
  data/labels/tune/<image>.txt        aligned-carton YOLO labels, 22 tune defect images
  data/labels/test/<image>.txt        aligned-carton YOLO labels, 25 test defect images
  data/labels/<set>/obj.names         scratch, ink
"""
from __future__ import annotations

import os
import sys
import zipfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from preprocess import find_carton  # noqa: E402
from split import load_split, stage1_path  # noqa: E402

DATA = os.path.join(ROOT, "SKU1")
STAGE1 = os.path.join(ROOT, "data", "stage1")
LABELS = os.path.join(ROOT, "data", "labels")
OUT = (2176, 1488)
MARGIN = 8  # same as preprocess.align_carton
NAMES = ("scratch", "ink")


def read_source(src: str) -> dict:
    """{image: text of its YOLO file} from the zip or folder."""
    files = {}
    if zipfile.is_zipfile(src):
        z = zipfile.ZipFile(src)
        items = [(n, lambda n=n: z.read(n).decode("utf-8")) for n in z.namelist()]
    else:
        items = [(os.path.join(r, f), lambda p=os.path.join(r, f): open(p, encoding="utf-8").read())
                 for r, _, fs in os.walk(src) for f in fs]
    for name, read in items:
        stem, ext = os.path.splitext(os.path.basename(name))
        if ext == ".txt" and stem.startswith("C2__"):
            files[stem] = read()
    return files


def raw_to_aligned(img_shape, carton, boxes_norm):
    """Raw-photo YOLO boxes (class, cx, cy, w, h normalised) -> aligned-carton pixel boxes."""
    H, W = img_shape[:2]
    (cx, cy), (w, h), tilt = carton
    M = cv2.getRotationMatrix2D((cx, cy), tilt, 1.0)
    x0, y0 = int(round(cx - w / 2 + MARGIN)), int(round(cy - h / 2 + MARGIN))
    x1, y1 = int(round(cx + w / 2 - MARGIN)), int(round(cy + h / 2 - MARGIN))
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(x1, W), min(y1, H)  # the slice align_carton takes
    sx, sy = OUT[0] / (x1 - x0), OUT[1] / (y1 - y0)
    out, dropped = [], []
    for c, bx, by, bw, bh in boxes_norm:
        px = np.array([[(bx - bw / 2) * W, (by - bh / 2) * H], [(bx + bw / 2) * W, (by - bh / 2) * H],
                       [(bx + bw / 2) * W, (by + bh / 2) * H], [(bx - bw / 2) * W, (by + bh / 2) * H]])
        q = (np.c_[px, np.ones(4)] @ M.T - [x0, y0]) * [sx, sy]
        ax0, ay0 = np.clip(q.min(0), 0, OUT)
        ax1, ay1 = np.clip(q.max(0), 0, OUT)
        (out if ax1 - ax0 >= 2 and ay1 - ay0 >= 2 else dropped).append((int(c), ax0, ay0, ax1, ay1))
    return out, dropped


def main(src: str):
    rows = {r["image"]: r for r in load_split(os.path.join(ROOT, "splits", "split_seed42.csv"), DATA)}
    files = read_source(src)
    sets = {"tune": [], "test": []}
    for s in sorted(files):
        r = rows.get(s)
        if r is None or r["label"] != "defect" or r["stage1_role"] not in sets:
            sys.exit(f"{s}: not a tune/test defect image in the split")
        sets[r["stage1_role"]].append(s)
    for k, want in (("tune", 22), ("test", 25)):
        print(f"{k}: {len(sets[k])} label files (expected {want})")
    os.makedirs(os.path.join(LABELS, "raw_frame"), exist_ok=True)
    for k in sets:
        os.makedirs(os.path.join(LABELS, k), exist_ok=True)
        with open(os.path.join(LABELS, k, "obj.names"), "w", encoding="utf-8") as f:
            f.write("\n".join(NAMES) + "\n")
    with open(os.path.join(LABELS, "raw_frame", "obj.names"), "w", encoding="utf-8") as f:
        f.write("\n".join(NAMES) + "\n")
    total = 0
    for k, stems in sets.items():
        for s in stems:
            text = files[s]
            with open(os.path.join(LABELS, "raw_frame", s + ".txt"), "w", encoding="utf-8") as f:
                f.write(text)
            boxes = [tuple(map(float, ln.split()[:5])) for ln in text.splitlines() if len(ln.split()) >= 5]
            img = cv2.imread(stage1_path(rows[s], STAGE1))
            out, dropped = raw_to_aligned(img.shape, find_carton(img), boxes)
            with open(os.path.join(LABELS, k, s + ".txt"), "w", encoding="utf-8") as f:
                for c, ax0, ay0, ax1, ay1 in out:
                    f.write(f"{c} {(ax0 + ax1) / 2 / OUT[0]:.6f} {(ay0 + ay1) / 2 / OUT[1]:.6f} "
                            f"{(ax1 - ax0) / OUT[0]:.6f} {(ay1 - ay0) / OUT[1]:.6f}\n")
            total += len(out)
            if dropped:
                print(f"  {s}: {len(dropped)} box(es) fall outside the aligned carton and were left out")
    print(f"{total} boxes -> {os.path.relpath(LABELS, ROOT)}/tune, test (aligned 2176 x 1488); raw copies in raw_frame/")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "groundtruth_label.zip"))
