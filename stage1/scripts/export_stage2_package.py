"""Package the Stage-1 crops for Stage 2 / 2.2, sorted by the hand labels into simple folders.

    python scripts/export_stage2_package.py      # after stage1_boxes.py and import_labels.py

A crop is REAL if its box holds a labelled defect: at least half of the label inside the box, or IoU >= 0.3
(the same rule as src/box_eval.py). Its type is the class of the labels it holds: ink, scratch, or ink+scratch.
Output: outputs/stage1_crops_for_stage2.zip

    README.txt
    crops.csv                      one row per crop: file, set, real, type, box, scores
    tune/real/<image>_box<k>_<type>.jpg   use tune to set thresholds and prompts
    tune/false/<image>_box<k>.jpg
    test/real/...  test/false/...  final score only
    overview/tune|test/<image>.jpg   the original camera photo with every Stage-1 box drawn and numbered
    overview/tune|test/<image>.txt   the same boxes as YOLO labels on that photo (class 0 real, 1 false)
"""
from __future__ import annotations

import csv
import io
import os
import sys
import zipfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from box_eval import cover, iou, read_yolo_labels  # noqa: E402
from preprocess import find_carton  # noqa: E402
from split import load_split, stage1_path  # noqa: E402

BOXES = os.path.join(ROOT, "outputs", "stage1", "boxes")
LABELS = os.path.join(ROOT, "data", "labels")
OUT_ZIP = os.path.join(ROOT, "outputs", "stage1_crops_for_stage2.zip")
DATA = os.path.join(ROOT, "SKU1")
STAGE1 = os.path.join(ROOT, "data", "stage1")
OUT_SIZE = (2176, 1488)  # box coordinates are in this aligned-carton frame
MARGIN = 8  # same as preprocess.align_carton
REAL, FALSE = (215, 110, 20), (40, 40, 220)  # BGR: blue, red


def aligned_to_raw(img_shape, carton):
    """Function: aligned-carton points (N x 2) -> raw-photo points. The reverse of preprocess.align_carton."""
    H, W = img_shape[:2]
    (cx, cy), (w, h), tilt = carton
    Minv = cv2.invertAffineTransform(cv2.getRotationMatrix2D((cx, cy), tilt, 1.0))
    x0, y0 = max(0, int(round(cx - w / 2 + MARGIN))), max(0, int(round(cy - h / 2 + MARGIN)))
    x1, y1 = min(W, int(round(cx + w / 2 - MARGIN))), min(H, int(round(cy + h / 2 - MARGIN)))
    sx, sy = OUT_SIZE[0] / (x1 - x0), OUT_SIZE[1] / (y1 - y0)
    return lambda pts: np.c_[np.asarray(pts, float) / [sx, sy] + [x0, y0], np.ones(len(pts))] @ Minv.T


def raw_corners(img: np.ndarray, crops: list[dict]) -> None:
    """Add each box's position on the original photo to its row: 4 corners and the upright box around them."""
    H, W = img.shape[:2]
    to_raw = aligned_to_raw(img.shape, find_carton(img))
    for c in crops:
        x, y, w, h = c["x"], c["y"], c["w"], c["h"]
        q = np.round(to_raw([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])).astype(int)
        q = np.clip(q, 0, [W - 1, H - 1])
        x0, y0 = q.min(0)
        x1, y1 = q.max(0)
        c.update(raw_x=int(x0), raw_y=int(y0), raw_w=int(x1 - x0), raw_h=int(y1 - y0),
                 raw_corners=" ".join(f"{a},{b}" for a, b in q))


def yolo_txt(img_shape, crops: list[dict]) -> str:
    """YOLO labels on the original photo: class cx cy w h (0..1); class 0 = real defect, 1 = false box."""
    H, W = img_shape[:2]
    return "".join(f"{0 if c['real'] else 1} {(c['raw_x'] + c['raw_w'] / 2) / W:.6f} {(c['raw_y'] + c['raw_h'] / 2) / H:.6f} "
                   f"{c['raw_w'] / W:.6f} {c['raw_h'] / H:.6f}\n" for c in crops)


def overview(img: np.ndarray, crops: list[dict]) -> bytes:
    """The original camera photo with each box drawn, coloured real/false and numbered like the crop files."""
    img = img.copy()
    for c in crops:
        col = REAL if c["real"] else FALSE
        q = np.array([list(map(int, p.split(","))) for p in c["raw_corners"].split()], np.int32)
        cv2.polylines(img, [q], True, col, 6, cv2.LINE_AA)
        tag = f"box{c['box']}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)
        tx, top = int(q[:, 0].min()), int(q[:, 1].min())
        ty = top - 12 if top - th - 20 > 0 else int(q[:, 1].max()) + th + 12
        cv2.rectangle(img, (tx, ty - th - 10), (tx + tw + 14, ty + 10), col, -1)
        cv2.putText(img, tag, (tx + 7, ty), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3, cv2.LINE_AA)
    n_real = sum(c["real"] for c in crops)
    title = f"{crops[0]['image']} ({crops[0]['set']}): {len(crops)} boxes = {n_real} real (blue) + {len(crops) - n_real} false (red)"
    img = cv2.resize(img, (img.shape[1] * 2 // 3, img.shape[0] * 2 // 3), interpolation=cv2.INTER_AREA)
    img = cv2.copyMakeBorder(img, 56, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))  # title strip
    cv2.putText(img, title, (16, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2, cv2.LINE_AA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def holds(box: dict, gt: dict) -> bool:
    return cover(gt, box) >= 0.5 or iou(gt, box) >= 0.3


def main():
    split = {r["image"]: r for r in load_split(os.path.join(ROOT, "splits", "split_seed42.csv"), DATA)}
    boxes = list(csv.DictReader(open(os.path.join(BOXES, "boxes.csv"), encoding="utf-8")))
    gts = {}
    for s in ("tune", "test"):
        stems = [i for i, r in split.items() if r["stage1_role"] == s and r["label"] == "defect"]
        g, _ = read_yolo_labels(os.path.join(LABELS, s), stems)
        if set(stems) - set(g):
            sys.exit(f"{s}: no labels for {sorted(set(stems) - set(g))}; run scripts/import_labels.py first")
        gts.update(g)
    rows, files = [], {}
    for b in boxes:
        box = {k: int(b[k]) for k in ("x", "y", "w", "h")}
        kinds = {gt["name"] for gt in gts[b["image"]] if holds(box, gt)}
        typ = "+".join(sorted(kinds))  # ink, scratch or ink+scratch
        name = f"{b['set']}/{'real' if kinds else 'false'}/{b['image']}_box{b['box']}{'_' + typ if typ else ''}.jpg"
        files[name] = os.path.join(BOXES, "crops", b["set"], f"{b['image']}__{b['box']}.jpg")
        rows.append(dict(file=name, set=b["set"], image=b["image"], box=b["box"], real=int(bool(kinds)), type=typ,
                         x=box["x"], y=box["y"], w=box["w"], h=box["h"], box_score=b["box_score"]))
    extra = {}  # image -> (overview jpg, yolo txt, set)
    for img in sorted({r["image"] for r in rows}):
        crops = [r for r in rows if r["image"] == img]
        photo = cv2.imread(stage1_path(split[img], STAGE1))
        raw_corners(photo, crops)
        extra[img] = (overview(photo, crops), yolo_txt(photo.shape, crops), crops[0]["set"])
    stats = []
    for s in ("tune", "test"):
        r = [x for x in rows if x["set"] == s]
        n_real = sum(x["real"] for x in r)
        by = {t: sum(x["type"] == t for x in r) for t in ("ink", "scratch", "ink+scratch")}
        stats.append(f"  {s:4s}  {len(r)} crops = {n_real} real ({by['ink']} ink, {by['scratch']} scratch, "
                     f"{by['ink+scratch']} ink+scratch) + {len(r) - n_real} false")
    readme = f"""Crops from Stage 1, sorted by our hand labels

{chr(10).join(stats)}

Folders
  real/   the crop shows a defect -> Stage 2 should KEEP it. The type is in the file name.
  false/  no defect (tape print, glare, carton edge) -> Stage 2 should REJECT it.

  tune/   use these to choose your thresholds and prompts.
  test/   only for the final score, once. Don't tune on it.

  overview/tune|test/<image>.jpg
          the original camera photo with every Stage-1 box drawn: blue = real, red = false.
          The number on a box matches the crop file name (box3 -> <image>_box3_....jpg).
  overview/tune|test/<image>.txt
          the same boxes as YOLO labels on the original photo (classes.txt: 0 real, 1 false),
          one line per box in box-number order: class cx cy w h, all 0..1 of the photo size.

crops.csv: one row per crop
  file, set, image, box        the crop file, tune/test, the photo name, the box number
  real, type                   1 = defect / 0 = false box; ink, scratch or ink+scratch
  x, y, w, h                   the box in the aligned carton (2176 x 1488): the photo rotated straight and cut
                               to the carton. The crop jpg is exactly this rectangle of the aligned carton.
  box_score                    Stage-1 PatchCore score of the box
  raw_x, raw_y, raw_w, raw_h   the box on the ORIGINAL photo (2448 x 2048 px, top-left corner + size)
  raw_corners                  its 4 corners on the photo, "x,y x,y x,y x,y". The carton is tilted 1-2 degrees,
                               so the box is a slightly tilted rectangle there; raw_x..raw_h is the upright box
                               around it.
"""
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.txt", readme)
        f = io.StringIO()
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        z.writestr("crops.csv", f.getvalue())
        for name, path in files.items():
            z.write(path, name)
        z.writestr("overview/classes.txt", "real\nfalse\n")
        for img, (jpg, txt, st) in extra.items():
            z.writestr(f"overview/{st}/{img}.jpg", jpg)
            z.writestr(f"overview/{st}/{img}.txt", txt)
    print(readme)
    print(f"{os.path.relpath(OUT_ZIP, ROOT)}: {len(files) + 3 + 2 * len(extra)} files, {os.path.getsize(OUT_ZIP) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
