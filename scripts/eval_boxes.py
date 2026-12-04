"""Score the Stage-1 boxes against the hand-drawn labels (CVAT export, see docs/labeling_guide.md).

    python scripts/eval_boxes.py --set tune                 # V1 boxes vs data/labels/tune/
    python scripts/eval_boxes.py --set tune --rule v0       # the simple rule, for comparison
    python scripts/eval_boxes.py --set tune --merge 24      # try a setting (tune set only; 24 = the old merge)
    python scripts/eval_boxes.py --set tune --draw          # also save label-vs-box images to check by eye
    python scripts/eval_boxes.py --set test                 # once, at the end, with the settings chosen on tune

Cartons: the set's defect cartons that have labels, plus its 10 normal cartons (no defects, no label file needed).
The pipeline is followed: a carton Stage 1 does not flag gets no boxes. Metrics are explained in src/box_eval.py.
Results: outputs/stage1/boxes/eval_<set>_<rule>.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from boxes import box_settings, boxes_from_map, draw_boxes, load_stage1  # noqa: E402
from box_eval import evaluate, read_yolo_labels  # noqa: E402
from split import load_split  # noqa: E402

DATA = os.path.join(ROOT, "SKU1")
OUT = os.path.join(ROOT, "outputs", "stage1")
LABELING = {"tune": "1_tune_defect", "test": "2_test_defective"}
pct = lambda v: "-" if v is None else f"{100 * v:.0f} %"  # noqa: E731
num = lambda v, d=1: "-" if v is None else f"{v:.{d}f}"  # noqa: E731


def main(a):
    rows = load_split(os.path.join(ROOT, "splits", "split_seed42.csv"), DATA)
    in_set = [r for r in rows if r["stage1_role"] == a.set]
    defects = [r["image"] for r in in_set if r["label"] == "defect"]
    normals = [r["image"] for r in in_set if r["label"] == "normal"]
    folder = a.labels or os.path.join(ROOT, "data", "labels", a.set)
    if not os.path.isdir(folder):
        sys.exit(f"No labels at {folder}. Export the CVAT task as YOLO 1.1 and unzip it there (docs/labeling_guide.md).")
    gts, names = read_yolo_labels(folder, defects)
    empty = sorted(s for s, g in gts.items() if not g)
    gts = {s: g for s, g in gts.items() if g}  # a defect carton with no box has not been labelled yet
    missing = sorted(set(defects) - set(gts))
    if not gts:
        sys.exit(f"None of the {len(defects)} {a.set} defect images has a box in {folder}.")
    if missing:
        print(f"note: {len(missing)} of {len(defects)} defect images have no boxes yet and are skipped: "
              + ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else ""))
    if a.set == "test":
        print("note: test set. Report these numbers; don't change any setting because of them.")

    tau, maps, scores = load_stage1(OUT)
    tune_normals = [maps[r["image"]] for r in rows if r["stage1_role"] == "tune" and r["label"] == "normal"]
    cfg = box_settings(tune_normals, a.rule, a.seed_pct, a.grow_pct, a.merge)
    preds = {s: (boxes_from_map(maps[s], cfg["seed"], cfg["grow"], cfg["merge_px"]) if scores[s] >= tau else [])
             for s in list(gts) + normals}
    m = evaluate(preds, gts, normals)

    print(f"\n{a.set} set, rule {cfg['rule']} (seed {cfg['seed']:.2f} = p{cfg['seed_pct']}, grow {cfg['grow']:.2f} = "
          f"p{cfg['grow_pct']}, merge {cfg['merge_px']} px): {m['n_labels']} labelled defects on {m['n_defect_cartons']} "
          f"cartons + {m['n_normal_cartons']} normal cartons, classes {names}")
    print(f"  found (half of the defect inside a box)  {pct(m['found'])}   all defects found on "
          f"{m['cartons_all_found']}/{m['n_defect_cartons']} cartons")
    print(f"  recall at IoU >= 0.3                     {pct(m['recall_iou30'])}   (median best IoU {num(m['best_iou_median'], 2)})")
    for c, v in m["per_class"].items():
        print(f"    {c:10s} {v['n']:3d} labels   found {pct(v['found'] / v['n'])}   IoU>=0.3 {pct(v['iou30'] / v['n'])}")
    print(f"  boxes per defect carton (median)         {num(m['boxes_per_defect_carton'], 0)}   "
          f"precision {pct(m['precision'])}   false boxes per defect carton {num(m['false_boxes_per_defect_carton'])}")
    print(f"  false boxes per normal carton            {num(m['false_boxes_per_normal_carton'])}")
    print(f"  share of the carton sent to Stage 2      {pct(m['area_sent_median'])} (median)")
    print(f"  mAP@0.5 {num(m['map50'], 3)}   mAP@0.3 {num(m['map30'], 3)}   (class-agnostic)")

    os.makedirs(os.path.join(OUT, "boxes"), exist_ok=True)
    path = os.path.join(OUT, "boxes", f"eval_{a.set}_{cfg['rule']}.json")
    json.dump(dict(settings=cfg, tau=tau, labels=os.path.relpath(folder, ROOT), skipped_unlabelled=missing,
                   empty_label_files=empty, **m), open(path, "w"), indent=2)
    print(f"\nsaved {os.path.relpath(path, ROOT)}")

    if a.draw:  # green = label, blue = Stage-1 box
        d = os.path.join(OUT, "boxes", f"eval_{a.set}_{cfg['rule']}")
        os.makedirs(d, exist_ok=True)
        for s, g in gts.items():
            img = cv2.imread(os.path.join(ROOT, "data", "labeling", LABELING[a.set], s + ".jpg"))
            if img is None:
                continue
            img = draw_boxes(draw_boxes(img, g, color=(60, 170, 40), thickness=5), preds[s], color=(200, 90, 20), thickness=4)
            v = m["per_carton"][s]
            cv2.putText(img, f"{s}: found {v['found']}/{v['labels']}, {v['boxes']} boxes, {v['false']} false",
                        (24, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 8)
            cv2.putText(img, f"{s}: found {v['found']}/{v['labels']}, {v['boxes']} boxes, {v['false']} false",
                        (24, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (20, 20, 20), 3)
            cv2.imwrite(os.path.join(d, s + ".jpg"), cv2.resize(img, (1088, 744), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"label-vs-box images: {os.path.relpath(d, ROOT)} (green = label, blue = box)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=("tune", "test"), required=True)
    ap.add_argument("--labels", help="label folder (default data/labels/<set>)")
    ap.add_argument("--rule", choices=("v1", "v0"), default="v1")
    ap.add_argument("--seed-pct", type=float)
    ap.add_argument("--grow-pct", type=float)
    ap.add_argument("--merge", type=int)
    ap.add_argument("--draw", action="store_true", help="save label-vs-box images")
    main(ap.parse_args())
