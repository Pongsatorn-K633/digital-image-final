"""Stage 1 boxes: where to look on every flagged carton, from the saved heat-maps (no refit, no labels).

    python scripts/stage1_patchcore.py        # once, before: saves the patch maps (outputs/stage1/maps.npz)
    python scripts/stage1_boxes.py            # boxes + crops for every carton Stage 1 flags
    python scripts/stage1_boxes.py --rule v0  # the simple rule, for comparison

The per-patch box lines are set in Stage 1's tune step, from the 10 tuning normals only (see src/boxes.py). Outputs in outputs/stage1/boxes/:
    settings.json          thresholds used (and the merge distance, 0 = off)
    boxes.csv              one row per box: image, set, label, stage-1 score, box (x, y, w, h in the
                           2176 x 1488 aligned carton) and box score (highest raw patch score in the box)
    crops/<set>/<image>__<k>.jpg   each box cut from the aligned carton with a margin: the input of Stage 2
and docs/figures/stage1_boxes.png (four example cartons), docs/figures/stage1_boxes_v0_v1.png (V0 vs V1 on the two
hard cartons), docs/figures/stage1_hysteresis.png (seeds -> grown regions -> boxes on one carton),
docs/figures/stage1_profile.png (the score along one line on that carton: where growing starts and stops) + the box thumbnails used in the pipeline diagram
(pipe_test_boxes.jpg, pipe_crop_keep.jpg, pipe_crop_reject.jpg, prep_4_crops.jpg).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from patchcore import heat_overlay  # noqa: E402  (imports Pillow before torchvision)
from boxes import (OUT_SIZE, box_settings, boxes_from_map, draw_boxes, grown_regions, load_stage1, seed_mask,  # noqa: E402
                   upsample)
from preprocess import preprocess  # noqa: E402
from split import load_split, stage1_path  # noqa: E402

DATA = os.path.join(ROOT, "SKU1")
STAGE1 = os.path.join(ROOT, "data", "stage1")
OUT = os.path.join(ROOT, "outputs", "stage1")
FIG = os.path.join(ROOT, "docs", "figures")
EXAMPLES = ("C2__2030", "C2__2054", "C2__1782", "C2__1793")
COMPARE = ("C2__2030", "C2__2054")  # the hard cartons that V1 was designed for: V0 vs V1 side by side
HYST = "C2__2030"  # carton for the hysteresis figure (the box lines work like Canny's two thresholds)
# thumbnails for the pipeline diagram (square crops centred on aligned-carton pixels): a real defect that
# Stage 2 should keep (ink mark) and a false box it should reject (glare at the tape end)
DIAGRAM_CROPS = {"pipe_crop_keep.jpg": ("C2__2030", 921, 1135), "pipe_crop_reject.jpg": ("C2__1785", 2145, 774)}


def crop(img: np.ndarray, b: dict, margin: float = 0.15, min_pad: int = 24) -> np.ndarray:
    pad = max(min_pad, round(margin * max(b["w"], b["h"])))
    h, w = img.shape[:2]
    return img[max(b["y"] - pad, 0):min(b["y"] + b["h"] + pad, h), max(b["x"] - pad, 0):min(b["x"] + b["w"] + pad, w)]


def square(img: np.ndarray, cx: int, cy: int, side: int = 240) -> np.ndarray:
    h, w = img.shape[:2]
    x0, y0 = min(max(cx - side // 2, 0), w - side), min(max(cy - side // 2, 0), h - side)
    return img[y0:y0 + side, x0:x0 + side]


def save_jpg(name: str, img: np.ndarray, width: int):
    small = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(FIG, name), small, [cv2.IMWRITE_JPEG_QUALITY, 90])


def figure(items, path: str, suptitle: str | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6), dpi=150)
    if suptitle:
        fig.suptitle(suptitle, fontsize=12, x=0.01, ha="left", color="#191919")
    for ax, (title, img) in zip(axes.ravel(), items):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=11, loc="left", color="#191919")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


RED, ORANGE, CYAN = (220, 38, 38), (245, 158, 11), (6, 182, 212)  # seed, grown (kept), dropped: both figures
INK, MUTED, GREY = "#191919", "#666666", "#9a9a9a"


def regions(amap: np.ndarray, c: dict, min_area: int = 64):
    """The rule of boxes_from_map (src/boxes.py grown_regions): 8-connected regions of the blurred map above grow,
    kept if a seed patch (raw score >= seed) has its centre inside and they are at least min_area px. Returns the
    blurred map, the label image, each region's peak raw patch score and the kept region ids."""
    return grown_regions(amap, c["seed"], c["grow"], min_area)


def paint(img_small: np.ndarray, layers) -> np.ndarray:
    """The carton in light grey (RGB) with each (mask, rgb colour) layer painted on top, in order."""
    out = cv2.cvtColor(cv2.cvtColor(img_small, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2RGB).astype(np.float32) * 0.6 + 90
    for m, col in layers:
        out[m] = 0.15 * out[m] + 0.85 * np.array(col, np.float32)
    return out.clip(0, 255).astype(np.uint8)


def hysteresis_figure(img_small: np.ndarray, amap: np.ndarray, c: dict, path: str):
    """Three panels on one carton: seed patches (raw score, before the blur) -> regions of the blurred map grown down
    to the grow line (kept only if they hold a seed, as in Canny's hysteresis / seeded region growing) -> boxes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _, lab, peak, kept_ids = regions(amap, c)
    n = len(peak)
    kept = np.isin(lab, kept_ids)
    dropped, seed = (lab > 0) & ~kept, seed_mask(amap, c["seed"])
    boxes = boxes_from_map(amap, c["seed"], c["grow"], c["merge_px"])
    p3 = cv2.cvtColor(paint(img_small, [(kept, RED)]), cv2.COLOR_RGB2BGR)
    p3 = cv2.cvtColor(draw_boxes(p3, boxes, color=(235, 99, 37), thickness=4), cv2.COLOR_BGR2RGB)
    panels = [(f"1  Seed patches ≥ {c['seed']:.2f} (no blur)", paint(img_small, [(seed, RED)])),
              (f"2  Grow to ≥ {c['grow']:.2f}: {len(kept_ids)} kept, {n - 1 - len(kept_ids)} dropped",
               paint(img_small, [(dropped, CYAN), (kept, ORANGE), (seed, RED)])),
              (f"3  One box per kept region → {len(boxes)} boxes" if not c["merge_px"] else
               f"3  Join < {c['merge_px']} px (dilation) → {len(boxes)} boxes", p3)]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.5), dpi=150)
    for ax, (title, im) in zip(axes, panels):
        ax.imshow(im)
        ax.set_title(title, fontsize=16, loc="left", color="#191919")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  hysteresis figure ({HYST}): {n - 1} regions above grow, {len(kept_ids)} kept, "
          f"seed px {int(seed.sum())} -> kept px {int(kept.sum())}")


def profile_figure(img_small: np.ndarray, amap: np.ndarray, c: dict, normal_median: float, path: str, ext: int = 70):
    """Region growing seen from the side: the score along one straight line on the map. The line runs from the peak
    of a kept region to the peak of the highest dropped region (the one closest to becoming a seed), `ext` px past
    both; of the kept regions, the nearest one whose line crosses no third region. Left: the carton in the colours of
    the hysteresis figure, with the line; right: the score along it (scores are never changed by growing)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.transforms import blended_transform_factory
    u, lab, peak, kept_ids = regions(amap, c)
    ur = upsample(amap, sigma=0)  # patch scores before the blur, bilinear between patch centres: the seed test
    h, w = u.shape
    dropped_ids = [k for k in range(1, len(peak)) if k not in kept_ids]
    if not kept_ids or not dropped_ids:
        return

    def top(k):  # (x, y) of the region's highest pixel
        y, x = np.unravel_index(np.argmax(np.where(lab == k, u, -np.inf)), u.shape)
        return np.array([x, y], float)

    d = max(dropped_ids, key=lambda k: peak[k])

    def line(k):  # points 1 px apart from A (past region k) to B (past region d), and whether only k and d are crossed
        p, q = top(k), top(d)
        a, b = p - ext * (q - p) / np.linalg.norm(q - p), q + ext * (q - p) / np.linalg.norm(q - p)
        xy = a + (b - a) * np.linspace(0, 1, int(np.linalg.norm(b - a)) + 1)[:, None]
        inside = bool(((xy >= 0) & (xy <= [w - 1, h - 1])).all())
        xy = np.clip(xy, 0, [w - 1, h - 1])
        ids = set(lab[np.round(xy[:, 1]).astype(int), np.round(xy[:, 0]).astype(int)].tolist()) - {0}
        return xy, inside and ids == {k, d}

    k = min(kept_ids, key=lambda k: (not line(k)[1], float(np.linalg.norm(top(k) - top(d)))))
    xy, _ = line(k)
    vals = cv2.remap(u, xy[None, :, 0].astype(np.float32), xy[None, :, 1].astype(np.float32), cv2.INTER_LINEAR)[0]
    raw = cv2.remap(ur, xy[None, :, 0].astype(np.float32), xy[None, :, 1].astype(np.float32), cv2.INTER_LINEAR)[0]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    region = np.where(vals >= c["grow"], lab[np.round(xy[:, 1]).astype(int), np.round(xy[:, 0]).astype(int)], 0)
    in_kept = np.isin(region, kept_ids)
    cls = np.select([in_kept & (raw >= c["seed"]), in_kept, region > 0], [3, 2, 1], 0)
    colours = {0: GREY, **{i: "#%02x%02x%02x" % rgb for i, rgb in ((1, CYAN), (2, ORANGE), (3, RED))}}

    fig_w, fig_h = 12, 3.9
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=200)
    x0, y0 = np.floor(xy.min(0) - 60).clip(0).astype(int)
    x1, y1 = np.ceil(xy.max(0) + 60).clip(None, [w, h]).astype(int)
    if x1 - x0 < 0.8 * (y1 - y0):  # widen a tall crop a little, for context
        grow_by = int(0.8 * (y1 - y0) - (x1 - x0)) // 2
        x0, x1 = max(x0 - grow_by, 0), min(x1 + grow_by, w)
    img_w = 0.8 * fig_h / fig_w * (x1 - x0) / (y1 - y0)  # image axes width (figure fraction) at 80 % of the height
    ax_img = fig.add_axes([0.0, 0.08, img_w, 0.8])
    ax = fig.add_axes([img_w + 0.06, 0.15, 0.885 - img_w - 0.06, 0.62])

    kept, dropped = np.isin(lab, kept_ids), (lab > 0) & ~np.isin(lab, kept_ids)
    ax_img.imshow(paint(img_small, [(dropped, CYAN), (kept, ORANGE), (seed_mask(amap, c["seed"]), RED)])[y0:y1, x0:x1],
                  extent=(x0, x1, y1, y0))
    ax_img.plot(xy[:, 0], xy[:, 1], color=INK, lw=1.6, ls=(0, (4, 2.5)))
    for (px, py), name in ((xy[0], "A"), (xy[-1], "B")):
        ax_img.plot(px, py, "o", ms=13, mfc="white", mec=INK, mew=1.4)
        ax_img.text(px, py, name, ha="center", va="center", fontsize=10, fontweight="bold", color=INK)
    ax_img.set_title(f"{HYST} (test): the line A → B", fontsize=10.5, loc="left", color=INK)
    ax_img.axis("off")

    seg = np.stack([np.c_[s[:-1], vals[:-1]], np.c_[s[1:], vals[1:]]], axis=1)
    ax.add_collection(LineCollection(seg, colors=[colours[int(v)] for v in np.maximum(cls[:-1], cls[1:])],
                                     linewidths=2.4, capstyle="round"))
    ax.fill_between(s, c["grow"], vals, where=in_kept, interpolate=True, color=colours[2], alpha=0.22, lw=0)
    ax.plot(s, raw, color=INK, lw=1.0, ls=(0, (2, 1.5)), alpha=0.8, zorder=4)  # before the blur
    ax.fill_between(s, c["seed"], raw, where=in_kept & (raw >= c["seed"]), interpolate=True, color=colours[3],
                    alpha=0.35, lw=0)
    ax.fill_between(s, c["grow"], vals, where=cls == 1, interpolate=True, color=colours[1], alpha=0.22, lw=0)
    right = blended_transform_factory(ax.transAxes, ax.transData)
    for yv, col, ls, text in ((c["seed"], INK, (0, (5, 3)), f"seed {c['seed']:.2f}\n99.99th pct of normal patches"),
                              (c["grow"], INK, (0, (5, 3)), f"grow {c['grow']:.2f}: stop below\n99.9th pct"),
                              (normal_median, MUTED, (0, (1, 2)), f"normal patch\n{normal_median:.2f} (median)")):
        ax.axhline(yv, color=col, lw=1.0, ls=ls, zorder=0)
        ax.text(1.012, yv, text, transform=right, ha="left", va="center", fontsize=9.5, color=INK, linespacing=1.15)

    ik, idrop = int(np.argmax(np.where(cls >= 2, raw, -1))), int(np.argmax(np.where(cls == 1, raw, -1)))
    ax.annotate(f"start: seed, patch {raw[ik]:.2f} ≥ {c['seed']:.2f}", (s[ik], raw[ik]), xytext=(10, 3),
                textcoords="offset points", fontsize=10, color=INK, va="bottom")
    ax.annotate(f"patch peak {raw[idrop]:.2f} < {c['seed']:.2f}: no seed → whole region dropped", (s[idrop], raw[idrop]),
                xytext=(s[idrop], c["seed"] + 0.22), fontsize=10, color=INK, ha="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkA=2, shrinkB=3))
    run = np.flatnonzero(in_kept)  # the kept stretch on this line: growing stops at both ends
    for i, dx, ha in ((run[0], 5, "left"), (run[-1], -5, "right")):  # labels inside, under the region
        ax.plot(s[i], c["grow"], "o", ms=6, mfc="white", mec=INK, mew=1.2, zorder=5)
        ax.annotate("stop", (s[i], c["grow"]), xytext=(dx, -7), textcoords="offset points", ha=ha, va="top",
                    fontsize=10, color=INK)
    shoulder = run[(run > ik) & (cls[run] == 2)]  # the grown stretch on the B side of the seed
    if shoulder.size:
        mid = shoulder[np.argmin(np.abs(vals[shoulder] - (c["seed"] + c["grow"]) / 2))]
        ax.annotate("grown: kept, though below the seed line", (s[mid], vals[mid]), xytext=(14, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=10, color=INK)

    ax.set_xlim(0, s[-1])
    ax.set_ylim(min(0.45, float(min(vals.min(), raw.min())) - 0.05), max(float(raw.max()), c["seed"] + 0.3) + 0.12)
    ax.set_xlabel("position along the line from A to B (px of the 1088 × 744 map)", fontsize=10, color=MUTED)
    ax.set_ylabel("patch anomaly score", fontsize=10, color=MUTED)
    ax.tick_params(labelsize=9.5, colors=MUTED, length=0)
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cfcfcf")
    ax.text(0, 1.0, "A", transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK, va="bottom")
    ax.text(1, 1.0, "B", transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK, va="bottom", ha="right")
    handles = [plt.Line2D([], [], color=INK, lw=1.0, ls=(0, (2, 1.5)))] + \
        [plt.Line2D([], [], color=colours[i], lw=2.4) for i in (3, 2, 1, 0)]
    ax.legend(handles, ["before the blur", f"seed: patch ≥ {c['seed']:.2f}", f"grown: ≥ {c['grow']:.2f}, joined to a seed",
                        f"≥ {c['grow']:.2f}, no seed: dropped", f"below {c['grow']:.2f}: no region"],
              loc="lower left", bbox_to_anchor=(0, 1.1), ncol=5, frameon=False, fontsize=9.5, handlelength=1.4,
              columnspacing=1.0, borderaxespad=0)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  profile figure ({HYST}): kept region {k} (peak {peak[k]:.2f}) -> dropped region {d} "
          f"(peak {peak[d]:.2f}), line {s[-1]:.0f} px")


def main(a):
    rows = {r["image"]: r for r in load_split(os.path.join(ROOT, "splits", "split_seed42.csv"), DATA)}
    tau, maps, scores = load_stage1(OUT)
    normals = [maps[s] for s, r in rows.items() if r["stage1_role"] == "tune" and r["label"] == "normal"]
    cfg = box_settings(normals, a.rule, a.seed_pct, a.grow_pct, a.merge)
    rules = {k: box_settings(normals, k) for k in ("v0", "v1")}  # defaults, for the comparison figure
    normal_patches = np.concatenate([m.ravel() for m in normals])
    lo, normal_median = float(np.percentile(normal_patches, 99)), float(np.median(normal_patches))
    out = os.path.join(OUT, "boxes")
    os.makedirs(out, exist_ok=True)
    for root, _, files in os.walk(os.path.join(out, "crops")):  # crops from an earlier run of this script
        for f in files:
            if "__" in f and f.endswith(".jpg"):
                os.remove(os.path.join(root, f))
    json.dump(dict(cfg, tau=tau, coordinates=f"pixels of the {OUT_SIZE[0]} x {OUT_SIZE[1]} aligned carton",
                   thresholds_from="tune normals only"), open(os.path.join(out, "settings.json"), "w"), indent=2)
    print(f"rule {cfg['rule']}: seed {cfg['seed']:.3f} (p{cfg['seed_pct']}), grow {cfg['grow']:.3f} (p{cfg['grow_pct']}), "
          f"merge {cfg['merge_px']} px | tau {tau:.3f}")

    table, shown, compare, per_set = [], {}, [], {}
    for s in sorted(maps, key=lambda s: (rows[s]["stage1_role"], rows[s]["label"], s)):
        r = rows[s]
        flagged = scores[s] >= tau
        bb = boxes_from_map(maps[s], cfg["seed"], cfg["grow"], cfg["merge_px"]) if flagged else []
        st = per_set.setdefault(f"{r['stage1_role']} {r['label']}", dict(cartons=0, flagged=0, boxes=[]))
        st["cartons"] += 1
        st["flagged"] += flagged
        if flagged:
            st["boxes"].append(len(bb))
        if not bb and s not in EXAMPLES:
            continue
        img = preprocess(cv2.imread(stage1_path(r, STAGE1)))  # 2176 x 1488, the box coordinates
        for name, (stem, cx, cy) in DIAGRAM_CROPS.items():
            if stem == s:
                save_jpg(name, square(img, cx, cy), 240)
        if not a.no_crops:
            d = os.path.join(out, "crops", r["stage1_role"])
            os.makedirs(d, exist_ok=True)
            for k, b in enumerate(bb):
                cv2.imwrite(os.path.join(d, f"{s}__{k}.jpg"), crop(img, b), [cv2.IMWRITE_JPEG_QUALITY, 92])
        for k, b in enumerate(bb):
            table.append(dict(image=s, set=r["stage1_role"], label=r["label"], stage1_score=round(scores[s], 4),
                              box=k, x=b["x"], y=b["y"], w=b["w"], h=b["h"], box_score=round(b["score"], 4)))
        if s in EXAMPLES:
            small = cv2.resize(img, (1088, 744), interpolation=cv2.INTER_AREA)
            heat = cv2.cvtColor(heat_overlay(small, maps[s], lo, tau, tau), cv2.COLOR_RGB2BGR)
            shown[s] = (f"{s} ({r['stage1_role']}): {len(bb)} box{'es' if len(bb) != 1 else ''}",
                        draw_boxes(heat, bb, color=(200, 90, 20), thickness=4))
            for k, c in rules.items() if s in COMPARE else ():
                b2 = boxes_from_map(maps[s], c["seed"], c["grow"], c["merge_px"])
                how = (f"V0: one line ({c['seed']:.2f})" if k == "v0" else
                       f"V1: two lines ({c['seed']:.2f} / {c['grow']:.2f}), region growing"
                       + (f" + merge {c['merge_px']} px" if c["merge_px"] else ""))
                compare.append((f"{s} · {how}: {len(b2)} boxes", draw_boxes(heat, b2, color=(200, 90, 20), thickness=4)))
            if s == HYST:
                hysteresis_figure(small, maps[s], rules["v1"], os.path.join(FIG, "stage1_hysteresis.png"))
                profile_figure(small, maps[s], rules["v1"], normal_median, os.path.join(FIG, "stage1_profile.png"))
            if s == "C2__2030":  # pipeline diagram + preprocessing slide
                save_jpg("pipe_test_boxes.jpg", draw_boxes(heat, bb, color=(235, 99, 37), thickness=7), 600)
                save_jpg("prep_4_crops.jpg", draw_boxes(img, bb, color=(28, 28, 185), thickness=10), 900)

    with open(os.path.join(out, "boxes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]) if table else ["image"])
        w.writeheader()
        w.writerows(table)
    figure([shown[s] for s in EXAMPLES if s in shown], os.path.join(FIG, "stage1_boxes.png"))
    if len(compare) == 4:
        figure(compare, os.path.join(FIG, "stage1_boxes_v0_v1.png"),
               "Same heat-map, two box rules: left V0 (baseline), right V1 (used in the pipeline)")
    for name, st in per_set.items():
        n = st["boxes"]
        print(f"  {name:12s} {st['flagged']:2d}/{st['cartons']:2d} flagged"
              + (f" | boxes per flagged carton: median {np.median(n):.0f} (min {min(n)}, max {max(n)})" if n else ""))
    print(f"{len(table)} boxes -> outputs/stage1/boxes/ (boxes.csv, crops/), figures docs/figures/stage1_boxes.png, "
          "stage1_boxes_v0_v1.png, stage1_hysteresis.png, stage1_profile.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rule", choices=("v1", "v0"), default="v1", help="v1 = two-level threshold / region growing (default)")
    ap.add_argument("--seed-pct", type=float, help="override: seed threshold percentile of tuning-normal patches")
    ap.add_argument("--grow-pct", type=float, help="override: grow threshold percentile")
    ap.add_argument("--merge", type=int, help="override: also join kept regions closer than this many pixels "
                                              "(model-input scale; default 0 = off)")
    ap.add_argument("--no-crops", action="store_true", help="skip writing the crop images")
    main(ap.parse_args())
