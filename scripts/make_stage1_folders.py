"""Put the Stage-1 images into one folder per step (from splits/split_seed42.csv).

    python scripts/make_stage1_folders.py          # hard links: no extra disk space
    python scripts/make_stage1_folders.py --copy   # real copies instead (~1.6 GB)

    data/stage1/1_fit/normal                    41   step 1: build the memory bank
    data/stage1/2_tune/normal                   10   step 2: pick tau
    data/stage1/2_tune/defect                   22
    data/stage1/3_inference/heldout_normal      10   step 3: final test, used once
    data/stage1/3_inference/test_defective      25

SKU1/ is not changed. The demo app and scripts/stage1_patchcore.py read from data/stage1/ and
build it themselves if it is missing, so running this script by hand is optional.
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from split import load_split, make_stage1_folders  # noqa: E402

DATA = os.path.join(ROOT, "SKU1")
STAGE1 = os.path.join(ROOT, "data", "stage1")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--copy", action="store_true", help="copy the BMPs instead of hard-linking them")
    a = ap.parse_args()
    rows = load_split(os.path.join(ROOT, "splits", "split_seed42.csv"), DATA)
    res = make_stage1_folders(rows, DATA, STAGE1, copy=a.copy)
    print(f"{os.path.relpath(STAGE1, ROOT).replace(os.sep, '/')}/  (linked {res['linked']}, copied {res['copied']}, already there {res['kept']})")
    for group, n in res["counts"].items():
        print(f"  {group:<30} {n:>3} images")
    if res["extra"]:
        print(f"Note: {len(res['extra'])} file(s) in these folders are not in the split and are ignored:")
        for f in res["extra"]:
            print("  ", f)
