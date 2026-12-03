"""Draft ground-truth boxes (scratch / ink) for the 47 defect images, to be checked and corrected by hand.

    python scripts/draft_labels.py                 # all 47 defect images -> data/groundtruth/
    python scripts/draft_labels.py --only C2__1782 # redo one image (keeps the others)

Why a separate method: the drafts must NOT come from PatchCore, otherwise scoring the Stage-1 boxes against
them would be circular (and Stage-1 misses would be missing from the labels too). The drafts come from a
classical golden template instead:
  1. Align + flat-field the 41 fit normals (same preprocessing as every stage) and keep, for every pixel, the
     lowest / highest lightness L and lowest colourfulness C seen in any normal, within +-9 px (print sits a few
     px off on some cartons).
  2. A defect pixel is darker than every normal (ink, scratch lines, tear edges), clearly less colourful than
     every normal (grey peel / scuff, whitish stain) or much brighter than every normal (lit side of a dent / crease).
     A 30-px frame at the carton edge is skipped.
  3. Pieces closer than 15 px are joined. Class: darkest quarter below L 110 and neutral colour (C < 18) = ink,
     anything else = scratch (see docs/labeling_guide.md).
  4. Each ink piece is its own box (one box per dot); scratch pieces closer than ~60 px are joined into one box
     (a long scratch = one box).

Output in data/groundtruth/ (git-ignored drafts; checked labels go to data/labels/<set>/ for scripts/eval_boxes.py):
    tune/, test/          CVAT "YOLO 1.1" layout: obj.names, obj.data, train.txt, obj_train_data/<image>.txt
    review/tune|test/     each image with numbered boxes (orange = scratch, purple = ink) and an A-H x 1-6 grid
    review.csv            one row per box: image, set, box, class, grid cell, x, y, w, h -> fill in "check"
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from preprocess import preprocess  # noqa: E402
from split import load_split, make_stage1_folders, stage1_path  # noqa: E402

DATA = os.path.join(ROOT, "SKU1")
STAGE1 = os.path.join(ROOT, "data", "stage1")
OUT = os.path.join(ROOT, "data", "groundtruth")
ENV = os.path.join(ROOT, "outputs", "golden_envelope.npz")
CLASSES = ("scratch", "ink")
SETS = {"tune": "tune", "test": "test"}
TOL, FRAME, JOIN, MIN_AREA = 7, 30, 15, 50          # px in the 2176 x 1488 aligned carton
SHIFT = 19                                          # print may sit up to +-9 px off (envelope eroded to SHIFT x SHIFT)
MERGE = 61                                          # scratch pieces closer than ~60 px = one box (a long scratch = one box)
T_DARK, T_GREY, T_BRIGHT = 18.0, 10.0, 25.0        # L / chroma units (0..255)
INK_L, INK_C = 110.0, 18.0                          # ink: darkest quarter of the pixels below 110 and neutral colour
GRID = (8, 6)                                       # review grid: columns A..H, rows 1..6
SIZE = (2176, 1488)                                 # aligned carton (w, h), the label coordinates
COL = {"scratch": (0, 140, 255), "ink": (237, 58, 124)}  # BGR: orange, purple


def lab(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = cv2.GaussianBlur(x[..., 0], (0, 0), 1.0)
    C = cv2.GaussianBlur(np.hypot(x[..., 1] - 128, x[..., 2] - 128), (0, 0), 1.0)
    return L, C


def envelope(rows) -> dict:
    """Per-pixel lowest L / C over the fit normals (+-3 px, cached), then widened to +-9 px: printed text sits a few px
    off on some cartons, and its edge must not look 'darker than every normal'. min-then-erode = erode-then-min."""
    env = build_envelope(rows)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (SHIFT - TOL + 1,) * 2)
    return {"lo_L": cv2.erode(env["lo_L"], k), "lo_C": cv2.erode(env["lo_C"], k), "hi_L": cv2.dilate(env["hi_L"], k)}


def build_envelope(rows) -> dict:
    if os.path.exists(ENV):
        return dict(np.load(ENV))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (TOL, TOL))
    env = {}
    fit = [r for r in rows if r["stage1_role"] == "fit"]
    for i, r in enumerate(fit, 1):
        L, C = lab(preprocess(cv2.imread(stage1_path(r, STAGE1))))
        for name, ch in (("L", L), ("C", C)):
            lo, hi = cv2.erode(ch, k), cv2.dilate(ch, k)
            env[f"lo_{name}"] = lo if f"lo_{name}" not in env else np.minimum(env[f"lo_{name}"], lo)
            env[f"hi_{name}"] = hi if f"hi_{name}" not in env else np.maximum(env[f"hi_{name}"], hi)
        print(f"\r  golden template: {i}/{len(fit)} fit normals", end="", flush=True)
    os.makedirs(os.path.dirname(ENV), exist_ok=True)
    np.savez_compressed(ENV, **env)
    print()
    return env


def draft_boxes(img: np.ndarray, env: dict) -> list[dict]:
    L, C = lab(img)
    mask = ((env["lo_L"] - L) > T_DARK) | ((env["lo_C"] - C) > T_GREY) | ((L - env["hi_L"]) > T_BRIGHT)
    mask[:FRAME], mask[-FRAME:], mask[:, :FRAME], mask[:, -FRAME:] = False, False, False, False
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    joined = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (JOIN, JOIN)))
    n, lab_ = cv2.connectedComponents(joined, connectivity=8)
    out, scratch = [], np.zeros_like(mask)
    for k in range(1, n):
        piece = (lab_ == k) & (mask > 0)
        ys, xs = np.nonzero(piece)
        if xs.size < MIN_AREA:
            continue
        if np.percentile(L[ys, xs], 25) < INK_L and np.median(C[ys, xs]) < INK_C:
            out.append(stats(xs, ys, L, C, "ink"))  # each ink dot / stroke keeps its own box
        else:
            scratch[piece] = 1
    # scratch pieces: a long scratch or a scuffed patch breaks into pieces -> join pieces closer than MERGE px
    n, lab_ = cv2.connectedComponents(cv2.dilate(scratch, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MERGE, MERGE))), connectivity=8)
    for k in range(1, n):
        ys, xs = np.nonzero((lab_ == k) & (scratch > 0))
        out.append(stats(xs, ys, L, C, "scratch"))
    out.sort(key=lambda b: (b["y"] // 150, b["x"]))  # reading order (rows of ~150 px), so numbers are easy to find
    return out


def stats(xs: np.ndarray, ys: np.ndarray, L: np.ndarray, C: np.ndarray, cls: str) -> dict:
    return dict(x=int(xs.min()), y=int(ys.min()), w=int(xs.max() - xs.min() + 1), h=int(ys.max() - ys.min() + 1), cls=cls,
                L=float(np.percentile(L[ys, xs], 25)), C=float(np.median(C[ys, xs])), area=int(xs.size))


def cell(b: dict, size) -> str:
    cx, cy = b["x"] + b["w"] / 2, b["y"] + b["h"] / 2
    return "ABCDEFGH"[min(int(cx / size[0] * GRID[0]), GRID[0] - 1)] + str(min(int(cy / size[1] * GRID[1]), GRID[1] - 1) + 1)


def review_image(img: np.ndarray, boxes: list[dict], stem: str) -> np.ndarray:
    h, w = img.shape[:2]
    pad, top = 44, 92  # left margin: row numbers; top: title line + column letters
    can = np.full((h + top, w + pad, 3), 255, np.uint8)
    can[top:, pad:] = img
    for i in range(1, GRID[0]):  # light grid
        x = pad + round(i * w / GRID[0])
        can[top:, x - 1:x + 1] = (can[top:, x - 1:x + 1] * 0.5 + 127).astype(np.uint8)
    for j in range(1, GRID[1]):
        y = top + round(j * h / GRID[1])
        can[y - 1:y + 1, pad:] = (can[y - 1:y + 1, pad:] * 0.5 + 127).astype(np.uint8)
    for i in range(GRID[0]):
        cv2.putText(can, "ABCDEFGH"[i], (pad + round((i + 0.5) * w / GRID[0]) - 10, top - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 60), 2)
    for j in range(GRID[1]):
        cv2.putText(can, str(j + 1), (10, top + round((j + 0.5) * h / GRID[1]) + 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 60), 2)
    cv2.putText(can, f"{stem}   {len(boxes)} boxes", (pad, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 25, 25), 2)
    for name, x in (("scratch", 560), ("ink", 820)):  # legend
        cv2.rectangle(can, (pad + x, 12), (pad + x + 34, 38), COL[name], 4)
        cv2.putText(can, name, (pad + x + 46, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (25, 25, 25), 2)
    for k, b in enumerate(boxes, 1):
        c = COL[b["cls"]]
        x0, y0 = pad + b["x"] - 4, top + b["y"] - 4
        x1, y1 = pad + b["x"] + b["w"] + 4, top + b["y"] + b["h"] + 4
        cv2.rectangle(can, (x0, y0), (x1, y1), (255, 255, 255), 6)
        cv2.rectangle(can, (x0, y0), (x1, y1), c, 3)
        ty = y0 - 8 if y0 - 8 > top + 24 else y1 + 30
        cv2.putText(can, str(k), (x0, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 6)
        cv2.putText(can, str(k), (x0, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.95, c, 2)
    return can


def write_yolo(folder: str, stems: list[str], boxes_by: dict, size=SIZE):
    """train.txt lists every image; label files are (re)written only for images with new boxes."""
    d = os.path.join(folder, "obj_train_data")
    os.makedirs(d, exist_ok=True)
    open(os.path.join(folder, "obj.names"), "w").write("\n".join(CLASSES) + "\n")
    open(os.path.join(folder, "obj.data"), "w").write(
        f"classes = {len(CLASSES)}\ntrain = data/train.txt\nnames = data/obj.names\nbackup = backup/\n")
    open(os.path.join(folder, "train.txt"), "w").write("".join(f"data/obj_train_data/{s}.jpg\n" for s in stems))
    W, H = size
    for s in stems:
        if boxes_by[s] is None:
            continue
        with open(os.path.join(d, f"{s}.txt"), "w") as f:
            for b in boxes_by[s]:
                f.write(f"{CLASSES.index(b['cls'])} {(b['x'] + b['w'] / 2) / W:.6f} {(b['y'] + b['h'] / 2) / H:.6f} "
                        f"{b['w'] / W:.6f} {b['h'] / H:.6f}\n")


def main(a):
    rows = load_split(os.path.join(ROOT, "splits", "split_seed42.csv"), DATA)
    make_stage1_folders(rows, DATA, STAGE1)
    env = envelope(rows)
    table = []
    for role in SETS:
        todo = [r for r in rows if r["stage1_role"] == role and r["label"] == "defect"]
        boxes_by, stems = {}, [r["image"] for r in todo]
        rev = os.path.join(OUT, "review", role)
        os.makedirs(rev, exist_ok=True)
        old = os.path.join(OUT, role, "obj_train_data")
        for r in todo:
            s = r["image"]
            if a.only and s not in a.only and os.path.exists(os.path.join(old, f"{s}.txt")):
                boxes_by[s] = None  # keep the existing file
                continue
            img = preprocess(cv2.imread(stage1_path(r, STAGE1)))
            assert (img.shape[1], img.shape[0]) == SIZE, img.shape
            boxes_by[s] = draft_boxes(img, env)
            cv2.imwrite(os.path.join(rev, f"{s}.jpg"), review_image(img, boxes_by[s], s), [cv2.IMWRITE_JPEG_QUALITY, 90])
            n_ink = sum(b["cls"] == "ink" for b in boxes_by[s])
            print(f"  {role} {s}: {len(boxes_by[s])} boxes ({len(boxes_by[s]) - n_ink} scratch, {n_ink} ink)")
        write_yolo(os.path.join(OUT, role), stems, boxes_by)
        for s in (s for s in stems if boxes_by[s] is not None):
            for k, b in enumerate(boxes_by[s], 1):
                table.append(dict(image=s, set=role, box=k, cls=b["cls"], cell=cell(b, SIZE), x=b["x"], y=b["y"], w=b["w"], h=b["h"],
                                  check=""))
    if not a.only:
        with open(os.path.join(OUT, "review.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    print(f"{len(table)} draft boxes -> {os.path.relpath(OUT, ROOT)}/ (review images in review/, YOLO files in tune/ and test/)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", help="redo only these images")
    main(ap.parse_args())
