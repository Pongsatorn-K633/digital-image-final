"""Box labels (CVAT YOLO export) and box metrics, shared by the Stage-1 boxes and Stage 2.

A box is a dict with x, y, w, h in pixels of the 2176 x 1488 aligned carton (+ "score" for predictions,
+ "cls" / "name" for labels).

Metrics (`evaluate`):
  found          a labelled defect counts as found when at least half of it lies inside one predicted box.
                 This is what the cascade needs: Stage 2 looks at the crop, so the defect must be in it.
  recall@IoU0.3  the usual detection criterion; stricter, since loose or merged boxes have a low IoU.
  false box      a predicted box that neither has IoU >= 0.3 with a label nor holds half of one.
  area sent on   share of the carton covered by boxes: what Stage 2 has to look at (smaller is better).
  mAP@0.5/0.3    class-agnostic average precision (all-point interpolation), with the box score as confidence.
"""
from __future__ import annotations

import os
import re

import numpy as np

OUT_SIZE = (2176, 1488)
DEFAULT_CLASSES = ("scratch", "ink")


def iou(a: dict, b: dict) -> float:
    iw = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
    ih = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
    inter = max(iw, 0) * max(ih, 0)
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / union if union > 0 else 0.0


def cover(gt: dict, pred: dict) -> float:
    """Share of the labelled box `gt` that lies inside `pred`."""
    iw = min(gt["x"] + gt["w"], pred["x"] + pred["w"]) - max(gt["x"], pred["x"])
    ih = min(gt["y"] + gt["h"], pred["y"] + pred["h"]) - max(gt["y"], pred["y"])
    return max(iw, 0) * max(ih, 0) / max(gt["w"] * gt["h"], 1e-9)


# ---- reading labels -----------------------------------------------------------------------------
def read_class_names(folder: str) -> list[str] | None:
    """Class names from a CVAT export: obj.names (YOLO 1.1) or data.yaml (Ultralytics YOLO)."""
    for root, _, files in os.walk(folder):
        if "obj.names" in files:
            return [ln.strip() for ln in open(os.path.join(root, "obj.names"), encoding="utf-8") if ln.strip()]
        if "data.yaml" in files:
            text = open(os.path.join(root, "data.yaml"), encoding="utf-8").read()
            try:
                import yaml
                names = yaml.safe_load(text).get("names")
            except ImportError:  # small fallback: "names: [a, b]" or "  0: a" lines
                m = re.search(r"names:\s*\[(.*?)\]", text, re.S)
                names = [n.strip(" '\"") for n in m.group(1).split(",")] if m else \
                    dict((int(k), v.strip(" '\"")) for k, v in re.findall(r"^\s+(\d+):\s*(.+)$", text, re.M))
            if isinstance(names, dict):
                names = [names[k] for k in sorted(names)]
            return list(names) if names else None
    return None


def read_yolo_labels(folder: str, stems, size=OUT_SIZE) -> tuple[dict, list[str]]:
    """{stem: [box, ...]} for every image in `stems` that has a label file anywhere under `folder`.

    YOLO lines are "class cx cy w h", normalized to 0..1. Other .txt files (train.txt, ...) are ignored.
    """
    names = read_class_names(folder) or list(DEFAULT_CLASSES)
    stems, out = set(stems), {}
    for root, _, files in os.walk(folder):
        for f in files:
            stem, ext = os.path.splitext(f)
            if ext.lower() != ".txt" or stem not in stems:
                continue
            boxes = []
            for ln in open(os.path.join(root, f), encoding="utf-8"):
                p = ln.split()
                if len(p) < 5:
                    continue
                c, cx, cy, w, h = int(float(p[0])), *map(float, p[1:5])
                boxes.append(dict(x=(cx - w / 2) * size[0], y=(cy - h / 2) * size[1], w=w * size[0], h=h * size[1],
                                  cls=c, name=names[c] if 0 <= c < len(names) else f"class{c}"))
            out[stem] = boxes
    return out, names


# ---- metrics ------------------------------------------------------------------------------------
def average_precision(preds: dict, gts: dict, thr: float) -> float | None:
    """Class-agnostic AP at IoU >= thr; each label can be matched once, highest-scoring boxes first."""
    n_gt = sum(len(g) for g in gts.values())
    if n_gt == 0:
        return None
    dets = sorted(((b["score"], s, b) for s, bs in preds.items() for b in bs), key=lambda t: -t[0])
    used = {s: np.zeros(len(g), bool) for s, g in gts.items()}
    tp = np.zeros(len(dets))
    for i, (_, s, b) in enumerate(dets):
        best, j = 0.0, -1
        for k, g in enumerate(gts.get(s, [])):
            v = iou(b, g)
            if not used[s][k] and v > best:
                best, j = v, k
        if best >= thr:
            used[s][j], tp[i] = True, 1
    if not len(dets):
        return 0.0
    ctp = np.cumsum(tp)
    rec, prec = ctp / n_gt, ctp / np.arange(1, len(dets) + 1)
    mrec, mpre = np.r_[0.0, rec, 1.0], np.r_[1.0, prec, 0.0]
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    i = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def area_share(boxes: list[dict], size=OUT_SIZE, step: int = 8) -> float:
    """Share of the carton covered by the union of the boxes (on an 8-px grid)."""
    m = np.zeros((size[1] // step + 1, size[0] // step + 1), bool)
    for b in boxes:
        m[int(b["y"] // step):int(np.ceil((b["y"] + b["h"]) / step)), int(b["x"] // step):int(np.ceil((b["x"] + b["w"]) / step))] = True
    return float(m[: size[1] // step, : size[0] // step].mean())


def evaluate(preds: dict, gts: dict, normals=(), iou_thr: float = 0.3, cover_thr: float = 0.5) -> dict:
    """preds / gts: {stem: [box, ...]} over the same labelled defect cartons; `normals`: stems with no defects."""
    per_class, per_carton, false_d, n_boxes, areas, ious = {}, {}, [], [], [], []
    for s, g in gts.items():
        p = preds.get(s, [])
        found = [any(cover(b, q) >= cover_thr for q in p) for b in g]
        hit = [any(iou(b, q) >= iou_thr for q in p) for b in g]
        for b, f, h in zip(g, found, hit):
            c = per_class.setdefault(b["name"], dict(n=0, found=0, iou30=0))
            c["n"], c["found"], c["iou30"] = c["n"] + 1, c["found"] + f, c["iou30"] + h
        true = [any(iou(q, b) >= iou_thr or cover(b, q) >= cover_thr for b in g) for q in p]
        false_d.append(len(p) - sum(true))
        n_boxes.append(len(p))
        areas.append(area_share(p))
        ious += [max(iou(b, q) for q in p) for b in g if p]
        per_carton[s] = dict(labels=len(g), found=sum(found), iou30=sum(hit), boxes=len(p), false=len(p) - sum(true),
                             area=round(areas[-1], 4))
    n_gt = sum(len(g) for g in gts.values())
    n_found = sum(c["found"] for c in per_class.values())
    n_hit = sum(c["iou30"] for c in per_class.values())
    false_n = [len(preds.get(s, [])) for s in normals]
    n_pred = sum(n_boxes)
    return dict(
        n_defect_cartons=len(gts), n_normal_cartons=len(normals), n_labels=n_gt, n_boxes=n_pred,
        found=n_found / n_gt if n_gt else None, recall_iou30=n_hit / n_gt if n_gt else None,
        cartons_all_found=sum(v["found"] == v["labels"] for v in per_carton.values()),
        precision=(n_pred - sum(false_d)) / n_pred if n_pred else None,
        boxes_per_defect_carton=float(np.median(n_boxes)) if n_boxes else None,
        false_boxes_per_defect_carton=float(np.mean(false_d)) if false_d else None,
        false_boxes_per_normal_carton=float(np.mean(false_n)) if false_n else None,
        area_sent_median=float(np.median(areas)) if areas else None,
        best_iou_median=float(np.median(ious)) if ious else None,
        map50=average_precision(preds, gts, 0.5), map30=average_precision(preds, gts, 0.3),
        per_class=per_class, per_carton=per_carton)
