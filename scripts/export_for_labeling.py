"""Export the 47 defect images, aligned exactly as the models see them, for labelling in CVAT.

    python scripts/export_for_labeling.py

    data/labeling/1_tune_defect/      22 Cam2 Defect images  (label first: used to tune the stages)
    data/labeling/2_test_defective/   25 Cam2 Test images    (final test, scored once)
    data/labeling/labels.txt          class names in CVAT order: 0 scratch, 1 ink

Each image is the aligned + flat-field carton, 2176 x 1488 px, JPEG quality 95. Box coordinates drawn on these
images are the coordinates every stage uses (Stage-1 boxes are made at half size and scaled x2).
The 20 normal cartons are not exported: they have no defects, so their label is "no boxes".
See docs/labeling_guide.md for the rules.
"""
from __future__ import annotations

import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from preprocess import preprocess  # noqa: E402
from split import load_split, make_stage1_folders, stage1_path  # noqa: E402

DATA = os.path.join(ROOT, "SKU1")
STAGE1 = os.path.join(ROOT, "data", "stage1")
OUT = os.path.join(ROOT, "data", "labeling")
CLASSES = ("scratch", "ink")  # keep this order in CVAT: YOLO class 0 = scratch, 1 = ink
SETS = {("tune", "defect"): "1_tune_defect", ("test", "defect"): "2_test_defective"}

if __name__ == "__main__":
    rows = load_split(os.path.join(ROOT, "splits", "split_seed42.csv"), DATA)
    make_stage1_folders(rows, DATA, STAGE1)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "labels.txt"), "w") as f:
        f.write("\n".join(CLASSES) + "\n")
    for (role, label), sub in SETS.items():
        todo = [r for r in rows if r["stage1_role"] == role and r["label"] == label]
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
        for r in todo:
            dst = os.path.join(OUT, sub, r["image"] + ".jpg")
            if not os.path.exists(dst):
                cv2.imwrite(dst, preprocess(cv2.imread(stage1_path(r, STAGE1))), [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"data/labeling/{sub}/  {len(todo)} images")
    print("classes (CVAT order):", ", ".join(f"{i} {c}" for i, c in enumerate(CLASSES)))
