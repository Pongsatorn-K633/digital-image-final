"""Review sheet for the box lines on the 35 inference cartons (25 test defects + 10 test normals): check by eye that the
seed line (1 in 10,000) lands on real defects and the grow line (1 in 1,000) covers each defect's full extent.

    python scripts/stage1_review.py     # after stage1_patchcore.py (uses the saved maps, no refit, no labels)

Outputs in outputs/stage1/review/ (git-ignored):
    NN_<image>.jpg   left: the carton with numbered boxes · right: red = seed patches (raw score >= seed line, before
                     the blur), orange = grown and kept
                     (>= grow line, touches a seed), cyan = above the grow line but no seed (dropped), blue = box
    _overview.jpg    all 35 right panels on one sheet
    review.csv       per carton: score, flagged, seed px, regions above grow, kept / dropped, boxes, growth (kept / seed px)
and docs/figures/stage1_merge_tradeoff.png (growing joins seed blobs, a trade-off: one long line joined right, two
close defects joined into one box) for the box-lines pros & cons slide.

Same rule, thresholds and colours as scripts/stage1_boxes.py and the slides; only for looking -- do not change the
box lines because of what the test cartons show (that would be tuning on test).
"""
from __future__ import annotations

import csv
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from stage1_boxes import CYAN, DATA, ORANGE, OUT, RED, STAGE1, paint, regions  # noqa: E402  (imports Pillow first)
from boxes import box_settings, boxes_from_map, draw_boxes, load_stage1, seed_mask  # noqa: E402
from preprocess import preprocess  # noqa: E402
from split import load_split, stage1_path  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

REVIEW = os.path.join(OUT, "review")
FIG = os.path.join(ROOT, "docs", "figures")
SMALL = (1088, 744)
BOX_BGR = (235, 99, 37)  # the deck's Stage-1 blue (#2563EB)
HEAD, GAP = 64, 12
# growing joins seed blobs, which is a trade-off: (carton, a point inside the box in aligned-carton px, caption)
# for docs/figures/stage1_merge_tradeoff.png
TRADEOFF = (("C2__2045", (1096, 1286), "Joined, right: one long ink line,\nseed in pieces → one box (C2__2045)"),
            ("C2__2032", (1577, 1145), "Joined, wrong: a dent and an ink mark,\ntwo defects → one box (C2__2032)"))


def tradeoff_figure(panels: dict, path: str, pad: int = 36):
    """Same rule, two outcomes: growing joins one line broken into seed blobs (good) and two close defects (bad)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), dpi=170, gridspec_kw=dict(height_ratios=(0.55, 1)))
    for row, (s, (px, py), caption) in zip(axes, TRADEOFF):
        small, layers, bb = panels[s]
        b = next(b for b in bb if b["x"] <= px <= b["x"] + b["w"] and b["y"] <= py <= b["y"] + b["h"])
        x0, y0 = max(b["x"] // 2 - pad, 0), max(b["y"] // 2 - pad, 0)
        x1, y1 = min((b["x"] + b["w"]) // 2 + pad, SMALL[0]), min((b["y"] + b["h"]) // 2 + pad, SMALL[1])
        for ax, im, title in ((row[0], small, caption), (row[1], layers, "red seed · orange grown · blue box")):
            ax.imshow(cv2.cvtColor(draw_boxes(im, [b], color=BOX_BGR, thickness=2)[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
            ax.set_title(title, fontsize=10.5, loc="left", color="#191919")
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def font(size: int):
    for f in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def numbered(img_bgr: np.ndarray, boxes: list[dict], thickness: int) -> np.ndarray:
    out = draw_boxes(img_bgr, boxes, color=BOX_BGR, thickness=thickness)
    for k, b in enumerate(boxes, 1):  # boxes come highest score first: 1 = strongest
        x, y = round(b["x"] / 2), round(b["y"] / 2)
        ty = y - 6 if y > 26 else y + round(b["h"] / 2) + 22
        cv2.putText(out, str(k), (x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 5)
        cv2.putText(out, str(k), (x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.75, BOX_BGR, 2)
    return out


def header(width: int, line1: str, c: dict) -> np.ndarray:
    im = Image.new("RGB", (width, HEAD), "white")
    d = ImageDraw.Draw(im)
    d.text((8, 4), line1, fill=(25, 25, 25), font=font(24))
    x = 8
    for col, txt in ((RED, f"seed patch ≥ {c['seed']:.2f}"), (ORANGE, f"grown ≥ {c['grow']:.2f}, kept"),
                     (CYAN, f"≥ {c['grow']:.2f} but no seed: dropped"), (BOX_BGR[::-1], "box (numbered by score)")):
        d.rectangle((x, 40, x + 18, 58), fill=col)
        d.text((x + 24, 37), txt, fill=(60, 60, 60), font=font(18))
        x += 30 + int(d.textlength(txt, font=font(18))) + 26
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def main():
    rows = {r["image"]: r for r in load_split(os.path.join(ROOT, "splits", "split_seed42.csv"), DATA)}
    tau, maps, scores = load_stage1(OUT)
    c = box_settings([maps[s] for s, r in rows.items() if r["stage1_role"] == "tune" and r["label"] == "normal"], "v1")
    test = sorted((s for s, r in rows.items() if r["stage1_role"] == "test"), key=lambda s: (rows[s]["label"] != "defect", s))
    os.makedirs(REVIEW, exist_ok=True)
    for f in os.listdir(REVIEW):  # an earlier run
        if f.endswith(".jpg"):
            os.remove(os.path.join(REVIEW, f))
    table, thumbs, examples = [], [], {}
    for i, s in enumerate(test, 1):
        r = rows[s]
        small = cv2.resize(preprocess(cv2.imread(stage1_path(r, STAGE1))), SMALL, interpolation=cv2.INTER_AREA)
        _, lab, peak, kept_ids = regions(maps[s], c)
        kept = np.isin(lab, kept_ids)
        dropped, seed = (lab > 0) & ~kept, seed_mask(maps[s], c["seed"])
        flagged = scores[s] >= tau
        bb = boxes_from_map(maps[s], c["seed"], c["grow"], c["merge_px"]) if flagged else []
        layers = cv2.cvtColor(paint(small, [(dropped, CYAN), (kept, ORANGE), (seed, RED)]), cv2.COLOR_RGB2BGR)
        if s in dict((t[0], t) for t in TRADEOFF):
            examples[s] = (small, layers, bb)
        left = numbered(small, bb, 3)
        right = numbered(layers, bb, 2)
        verdict = (f"score {scores[s]:.2f} ≥ τ {tau:.2f} → flagged, {len(bb)} box{'es' if len(bb) != 1 else ''}" if flagged else
                   f"score {scores[s]:.2f} < τ {tau:.2f} → not flagged: no boxes (regions shown for reference)")
        body = np.full((SMALL[1], 2 * SMALL[0] + GAP, 3), 255, np.uint8)
        body[:, :SMALL[0]], body[:, SMALL[0] + GAP:] = left, right
        sheet = np.vstack([header(body.shape[1], f"{i:02d}  {s}   test {r['label']}   ·   {verdict}", c), body])
        cv2.imwrite(os.path.join(REVIEW, f"{i:02d}_{s}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        seed_px, kept_px = int(seed.sum()), int(kept.sum())
        table.append(dict(n=i, image=s, label=r["label"], score=round(scores[s], 3), flagged=int(flagged), seed_px=seed_px,
                          regions_above_grow=len(peak) - 1, kept=len(kept_ids), dropped=len(peak) - 1 - len(kept_ids),
                          boxes=len(bb), kept_px=kept_px, growth=round(kept_px / seed_px, 2) if seed_px else ""))
        th = cv2.resize(right, (432, 296), interpolation=cv2.INTER_AREA)
        cap = np.full((30, 432, 3), 255, np.uint8)
        cv2.putText(cap, f"{i:02d} {s} {r['label'][0].upper()} {scores[s]:.2f} {len(bb)}b", (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (25, 25, 25) if flagged else (120, 120, 120), 1, cv2.LINE_AA)
        thumbs.append(np.vstack([th, cap]))
        print(f"  {i:02d} {s} {r['label']:6s} score {scores[s]:.2f} {'FLAG' if flagged else '    '} "
              f"seed px {seed_px:6d} regions {len(peak) - 1:3d} kept {len(kept_ids):2d} boxes {len(bb):2d}")
    cols = 5
    blank = np.full_like(thumbs[0], 255)
    grid = [thumbs[k:k + cols] + [blank] * (cols - len(thumbs[k:k + cols])) for k in range(0, len(thumbs), cols)]
    sheet = np.vstack([np.hstack([np.pad(t, ((4, 4), (4, 4), (0, 0)), constant_values=255) for t in row]) for row in grid])
    top = header(sheet.shape[1], f"35 inference cartons · seed {c['seed']:.2f} (1 in 10,000) · grow {c['grow']:.2f} (1 in 1,000) · "
                                 f"label: D = defect, N = normal · Nb = boxes", c)
    cv2.imwrite(os.path.join(REVIEW, "_overview.jpg"), np.vstack([top, sheet]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    with open(os.path.join(REVIEW, "review.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    tradeoff_figure(examples, os.path.join(FIG, "stage1_merge_tradeoff.png"))
    print(f"{len(test)} cartons -> {os.path.relpath(REVIEW, ROOT)}/ (NN_<image>.jpg, _overview.jpg, review.csv), "
          "figure docs/figures/stage1_merge_tradeoff.png")


if __name__ == "__main__":
    main()
