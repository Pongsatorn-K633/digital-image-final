"""Package the Stage-1 crops for Stage 2 / 2.2, matched to the hand labels.

    python scripts/export_stage2_package.py      # after stage1_boxes.py and import_labels.py

A crop is REAL if its box holds a labelled defect: at least half of the label inside the box, or IoU >= 0.3
(the same rule as src/box_eval.py). Its `types` are the classes of the labels it holds ("ink", "scratch" or both).
Output: outputs/stage1_crops_for_stage2.zip with
  crops/<set>/<image>__<k>.jpg      the Stage-1 crops (box + 15 % margin), as Stage 2 receives them
  boxes.csv                         one row per crop + real / types / n_defects / gt_ids
  gt_crops/<set>/<image>__g<k>_<class>.jpg   one crop per labelled defect (same margin), for few-shot examples
                                    and the Stage-2.2 baseline
  gt.csv                            one row per labelled defect + which Stage-1 box holds it
  labels/<set>/*.txt, obj.names     the labels in aligned-carton coordinates (YOLO)
  settings.json, README.txt
"""
from __future__ import annotations

import csv
import io
import os
import sys
import zipfile

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from stage1_boxes import STAGE1, crop  # noqa: E402
from box_eval import cover, iou, read_yolo_labels  # noqa: E402
from preprocess import preprocess  # noqa: E402
from split import load_split, stage1_path  # noqa: E402

BOXES = os.path.join(ROOT, "outputs", "stage1", "boxes")
LABELS = os.path.join(ROOT, "data", "labels")
OUT_ZIP = os.path.join(ROOT, "outputs", "stage1_crops_for_stage2.zip")
DATA = os.path.join(ROOT, "SKU1")


def holds(box: dict, gt: dict) -> bool:
    return cover(gt, box) >= 0.5 or iou(gt, box) >= 0.3


def csv_text(rows: list[dict]) -> str:
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue()


def main():
    split = {r["image"]: r for r in load_split(os.path.join(ROOT, "splits", "split_seed42.csv"), DATA)}
    boxes = list(csv.DictReader(open(os.path.join(BOXES, "boxes.csv"), encoding="utf-8")))
    for b in boxes:
        b.update({k: int(b[k]) for k in ("x", "y", "w", "h")})
    gts = {}
    for s in ("tune", "test"):
        stems = [i for i, r in split.items() if r["stage1_role"] == s and r["label"] == "defect"]
        g, names = read_yolo_labels(os.path.join(LABELS, s), stems)
        missing = set(stems) - set(g)
        if missing:
            sys.exit(f"{s}: no labels for {sorted(missing)}; run scripts/import_labels.py first")
        gts.update(g)
    for b in boxes:  # boxes.csv integers vs labels' floats: same pixel frame
        g = gts.get(b["image"], [])
        ids = [k for k, gt in enumerate(g) if holds(b, gt)]
        b["crop"] = f"crops/{b['set']}/{b['image']}__{b['box']}.jpg"
        b["real"] = int(bool(ids))
        b["types"] = ";".join(sorted({g[k]["name"] for k in ids}))
        b["n_defects"] = len(ids)
        b["gt_ids"] = ";".join(map(str, ids))
    gt_rows, gt_imgs = [], {}
    for s, g in sorted(gts.items()):
        r = split[s]
        img = preprocess(cv2.imread(stage1_path(r, STAGE1)))
        mine = [b for b in boxes if b["image"] == s]
        for k, gt in enumerate(g):
            px = {key: int(round(gt[key])) for key in ("x", "y", "w", "h")}
            holders = [b for b in mine if holds(b, gt)]
            name = f"gt_crops/{r['stage1_role']}/{s}__g{k}_{gt['name']}.jpg"
            ok, enc = cv2.imencode(".jpg", crop(img, px), [cv2.IMWRITE_JPEG_QUALITY, 92])
            gt_imgs[name] = enc.tobytes()
            gt_rows.append(dict(image=s, set=r["stage1_role"], gt_id=k, cls=gt["name"], **px,
                                found=int(any(cover(gt, b) >= 0.5 for b in mine)),
                                in_boxes=";".join(str(b["box"]) for b in holders),
                                best_iou=round(max([iou(gt, b) for b in mine], default=0.0), 3), gt_crop=name))
    cols = ["image", "set", "label", "stage1_score", "box", "x", "y", "w", "h", "box_score", "crop", "real", "types",
            "n_defects", "gt_ids"]
    boxes = [{c: b[c] for c in cols} for b in boxes]

    def count(rows, **kw):
        return sum(all(str(r[k]) == str(v) for k, v in kw.items()) for r in rows)

    lines = []
    for s in ("tune", "test"):
        nb, nr = count(boxes, set=s), count(boxes, set=s, real=1)
        ng, nf = count(gt_rows, set=s), count(gt_rows, set=s, found=1)
        two = sum(1 for b in boxes if b["set"] == s and ";" in b["types"])
        lines.append(f"  {s:4s}  {nb} crops: {nr} real, {nb - nr} false ({two} real crops hold both types) · "
                     f"{ng} labelled defects, {nf} inside a box ({100 * nf / ng:.0f} %)")
    readme = f"""Stage 1 crops for Stage 2 / 2.2, matched to the hand labels (carton project, rule V1)

{chr(10).join(lines)}

tune = tune your thresholds / prompts / examples here. test = final numbers only, touch once.

crops/<set>/<image>__<box>.jpg  the Stage-1 crops as Stage 2 receives them (box + 15 % margin; box 0 = highest score)
boxes.csv   one row per crop:
  x, y, w, h    the box in the 2176 x 1488 aligned carton
  box_score     highest PatchCore patch score in the box (tau 1.77, seed line 1.40); stage1_score = the carton's score
  real          1 = the box holds a labelled defect (half of the label inside, or IoU >= 0.3), 0 = false box
  types         classes of the defects it holds: ink, scratch, or ink;scratch (two close defects in one box)
  gt_ids        which labels (gt.csv gt_id of that image) it holds
gt_crops/<set>/<image>__g<k>_<class>.jpg   one crop per labelled defect (same margin): few-shot examples, a
                                           Stage-2.2 baseline, or a check of the classifier without Stage-1 errors
gt.csv      one row per labelled defect: class, box, found (half inside one Stage-1 box), in_boxes, best_iou
labels/     the labels as YOLO files in aligned-carton coordinates (classes in obj.names: 0 scratch, 1 ink)

Labels were drawn on the raw photos and moved into the aligned carton with the same rotation and crop as
preprocessing (scripts/import_labels.py). No normal carton is flagged by Stage 1, so all crops are from defect cartons.
settings.json = the thresholds that made the boxes.
"""
    with zipfile.ZipFile(OUT_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.txt", readme)
        z.writestr("boxes.csv", csv_text(boxes))
        z.writestr("gt.csv", csv_text(gt_rows))
        z.write(os.path.join(BOXES, "settings.json"), "settings.json")
        for b in boxes:
            z.write(os.path.join(BOXES, *b["crop"].split("/")), b["crop"])
        for name, data in gt_imgs.items():
            z.writestr(name, data)
        for s in ("tune", "test"):
            for f in sorted(os.listdir(os.path.join(LABELS, s))):
                z.write(os.path.join(LABELS, s, f), f"labels/{s}/{f}")
        n = len(z.namelist())
    print("\n".join(lines))
    print(f"{os.path.relpath(OUT_ZIP, ROOT)}: {n} files, {os.path.getsize(OUT_ZIP) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
