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
"""
from __future__ import annotations

import csv
import io
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from box_eval import cover, iou, read_yolo_labels  # noqa: E402
from split import load_split  # noqa: E402

BOXES = os.path.join(ROOT, "outputs", "stage1", "boxes")
LABELS = os.path.join(ROOT, "data", "labels")
OUT_ZIP = os.path.join(ROOT, "outputs", "stage1_crops_for_stage2.zip")
DATA = os.path.join(ROOT, "SKU1")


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

crops.csv has the same information as one table (file, real, type, box position, Stage-1 score).
The box position is in pixels of the aligned carton (2176 x 1488).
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
    print(readme)
    print(f"{os.path.relpath(OUT_ZIP, ROOT)}: {len(files) + 2} files, {os.path.getsize(OUT_ZIP) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
