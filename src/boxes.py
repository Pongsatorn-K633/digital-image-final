"""Stage 1 boxes: where to look on a flagged carton, from the same anomaly map (no training, no box labels).

Part of Stage 1. TUNE sets two kinds of threshold: per carton, tau (normal vs anomaly); per patch, the two box
lines below (`box_settings`). INFERENCE: a carton with score >= tau gets its boxes from the map it was scored
with (`boxes_from_map`). Recall first: extra boxes are removed by Stage 2.

  1. Upsample the patch map (93 x 136) to the model input (1088 x 744) and blur it (sigma 4 px, as in PatchCore).
  2. Two-level threshold = Canny's hysteresis / seeded region growing. Keep the regions of the blurred map above
     `grow` that contain a seed: a patch whose own (unblurred) score is >= `seed`, with its centre inside the region.
     A long scratch whose middle is weak still becomes one region, while isolated weak noise is dropped.
     Why the seed test uses the raw patch scores: `seed` is a percentile of raw patch scores, and the carton score
     compared with tau is the highest raw patch score, so a flagged carton always holds a seed. The blur lowers the
     peak of a thin or one-patch defect (C2__2031, a mark on the carton edge: raw 1.41, blurred 1.36, seed 1.40),
     so a seed test on the blurred map was stricter for small defects than "1 in 10,000". The blurred map still
     gives the region's shape. Changed on 2026-12-04 (218 -> 233 tune boxes).
  3. One box per kept region. (`merge_px` > 0 would also join kept regions closer than that, by dilation. It was
     24 px until 2026-12-04; switched off because on the 22 tune cartons it joined about 6 pairs of separate
     defects (e.g. an ink mark next to a dent) and at most 1 broken line; growing alone keeps long lines whole.)
  4. A flagged carton always gets at least one box, around its highest patch.

Both thresholds come from normal cartons only (no defect labels): `seed` is the 99.99th and `grow` the 99.9th
percentile of all patch scores on the tuning normals. Boxes are returned in the 2176 x 1488 aligned image, the
same coordinates as the hand-drawn labels, with the highest raw patch score inside as confidence (same scale as
tau and the two lines).
"""
from __future__ import annotations

import csv
import json
import os

import cv2
import numpy as np

MAP_SIZE = (1088, 744)      # model input (w, h): the map is upsampled to this size first
OUT_SIZE = (2176, 1488)     # aligned carton (w, h): boxes are returned in these coordinates
PRESETS = {                 # V1 = the rule above; V0 = one threshold at the highest normal patch
    "v1": dict(seed_pct=99.99, grow_pct=99.9, merge_px=0),
    "v0": dict(seed_pct=100.0, grow_pct=100.0, merge_px=0),
}


def load_stage1(out_dir: str) -> tuple[float, dict, dict]:
    """tau, patch maps {image: 93x136} and image scores {image: score} saved by scripts/stage1_patchcore.py."""
    tau = float(json.load(open(os.path.join(out_dir, "metrics.json")))["tau"])
    maps = dict(np.load(os.path.join(out_dir, "maps.npz")))
    scores = {r["image"]: float(r["score"]) for r in csv.DictReader(open(os.path.join(out_dir, "scores.csv")))}
    return tau, maps, scores


def thresholds_from_normals(normal_maps, seed_pct: float = 99.99, grow_pct: float = 99.9) -> dict:
    p = np.concatenate([np.asarray(m, np.float32).ravel() for m in normal_maps])
    return {"seed": float(np.percentile(p, seed_pct)), "grow": float(np.percentile(p, grow_pct)),
            "seed_pct": seed_pct, "grow_pct": grow_pct, "n_normal_maps": len(normal_maps)}


def box_settings(normal_maps, rule: str = "v1", seed_pct=None, grow_pct=None, merge_px=None) -> dict:
    """A preset (v1 / v0) with optional overrides -> {rule, seed, grow, merge_px, ...} for boxes_from_map."""
    p = dict(PRESETS[rule])
    p.update({k: v for k, v in dict(seed_pct=seed_pct, grow_pct=grow_pct, merge_px=merge_px).items() if v is not None})
    return dict(rule=rule, merge_px=int(p["merge_px"]), **thresholds_from_normals(normal_maps, p["seed_pct"], p["grow_pct"]))


def upsample(amap: np.ndarray, size=MAP_SIZE, sigma: float = 4.0) -> np.ndarray:
    up = cv2.resize(np.asarray(amap, np.float32), size, interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(up, (0, 0), sigma) if sigma else up


def patch_centres(shape: tuple[int, int], size=MAP_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """(rows, cols) in `size` pixels of the centre of every patch of a map with `shape` (h, w), shaped like the map."""
    h, w = shape
    ys = np.minimum(((np.arange(h) + 0.5) * size[1] / h).astype(int), size[1] - 1)
    xs = np.minimum(((np.arange(w) + 0.5) * size[0] / w).astype(int), size[0] - 1)
    return np.meshgrid(ys, xs, indexing="ij")


def seed_mask(amap: np.ndarray, seed: float, size=MAP_SIZE) -> np.ndarray:
    """The seed patches (raw score >= seed) as full squares in `size` pixels, for drawing."""
    return cv2.resize((np.asarray(amap) >= seed).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0


def grown_regions(amap: np.ndarray, seed: float, grow: float, min_area: int = 64, size=MAP_SIZE):
    """Steps 1-2: (blurred map u, label image of the regions u >= grow, each region's peak RAW patch score, kept ids).
    A region is kept if a patch with raw score >= seed has its centre inside it, and it covers >= min_area px."""
    amap = np.asarray(amap, np.float32)
    u = upsample(amap, size)
    n, lab, st, _ = cv2.connectedComponentsWithStats((u >= grow).astype(np.uint8), connectivity=8)
    cy, cx = patch_centres(amap.shape, size)
    peak = np.zeros(n, np.float32)  # peak[0] = background, unused
    np.maximum.at(peak, lab[cy, cx].ravel(), amap.ravel())
    return u, lab, peak, [k for k in range(1, n) if peak[k] >= seed and st[k][4] >= min_area]


def boxes_from_map(amap: np.ndarray, seed: float, grow: float, merge_px: int = 0, min_area: int = 64,
                   ensure_one: bool = True, size=MAP_SIZE, out_size=OUT_SIZE) -> list[dict]:
    """Boxes {x, y, w, h, score} in out_size pixels, highest score first. merge_px and min_area are in `size` pixels."""
    u, lab, peak, keep_ids = grown_regions(amap, seed, grow, min_area, size)
    keep = np.isin(lab, keep_ids).astype(np.uint8)
    if merge_px > 1 and keep_ids:
        joined = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (merge_px, merge_px)))
    else:
        joined = keep
    n2, lab2 = cv2.connectedComponents(joined, connectivity=8)
    sx, sy = out_size[0] / size[0], out_size[1] / size[1]
    out = []
    for k in range(1, n2):
        ys, xs = np.nonzero((lab2 == k) & (keep > 0))
        if xs.size:
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            out.append(dict(x=round(x0 * sx), y=round(y0 * sy), w=round((x1 - x0) * sx), h=round((y1 - y0) * sy),
                            score=float(max(peak[i] for i in set(lab[ys, xs].tolist()) if i in keep_ids))))
    if not out and ensure_one:  # flagged carton with no region above the thresholds: box its highest patch
        cy, cx = np.unravel_index(int(np.argmax(amap)), amap.shape)
        cw, ch = out_size[0] / amap.shape[1], out_size[1] / amap.shape[0]
        out.append(dict(x=round(max(cx - 1, 0) * cw), y=round(max(cy - 1, 0) * ch), w=round(3 * cw), h=round(3 * ch),
                        score=float(amap.max())))
    return sorted(out, key=lambda b: -b["score"])


def draw_boxes(img_bgr: np.ndarray, boxes: list[dict], color=(200, 90, 20), out_size=OUT_SIZE, thickness: int = 3) -> np.ndarray:
    """Draw boxes (given in out_size pixels) on an image of any size."""
    h, w = img_bgr.shape[:2]
    sx, sy = w / out_size[0], h / out_size[1]
    img = img_bgr.copy()
    for b in boxes:
        cv2.rectangle(img, (round(b["x"] * sx), round(b["y"] * sy)),
                      (round((b["x"] + b["w"]) * sx), round((b["y"] + b["h"]) * sy)), color, thickness)
    return img
