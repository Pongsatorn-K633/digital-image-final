"""Stage 2 test table (the "Baseline + 2 Adjustments" slide) from the saved predictions.

Test set: 214 crops = 176 real + 18 false boxes from the Stage-1 test cartons (stage2/test_crops/) + 20 normal crops.
A crop is "kept" when the method calls it a defect. Negatives = false + normal crops.

    python stage2/score_test.py                 # WinCLIP+ at the slide's threshold
    python stage2/score_test.py --winclip-thr 0.5

Reads (all in state_classifier/defect_classifier/outputs/):
  test_real.csv, test_false.csv   State Classifier on test_crops/real and test_crops/false (python -m defect_clf predict)
  preds_normal_crop.csv           State Classifier on the 20 normal crops
  preds_winclip.csv               WinCLIP+ anomaly scores for all 214 crops
"""
import argparse
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "state_classifier" / "defect_classifier" / "outputs"


def name(p: str) -> str:
    return str(p).replace("\\", "/").split("/")[-1]


def row(method: str, keep_real: int, n_real: int, removed: int, n_neg: int) -> str:
    kept_neg = n_neg - removed
    precision = keep_real / max(keep_real + kept_neg, 1)
    recall = keep_real / n_real
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return (f"{method:<34} {keep_real:>3} / {n_real} ({100 * recall:5.1f} %)   {removed:>2} / {n_neg} ({100 * removed / n_neg:3.0f} %)"
            f"   {precision:.2f}   {f1:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--winclip-thr", type=float, default=0.918,
                    help="WinCLIP+ threshold; 0.918 is the oracle value picked on the test labels (shown as 0.919 on the slide)")
    a = ap.parse_args()

    real = pd.read_csv(OUT / "test_real.csv")
    false = pd.read_csv(OUT / "test_false.csv")
    normal = pd.read_csv(OUT / "preds_normal_crop.csv")
    wc = pd.read_csv(OUT / "preds_winclip.csv")
    wc["group"] = wc["filename"].str.split("/").str[0].replace({"normal_crop": "normal"})
    wc["keep"] = wc["anomaly_score"] >= a.winclip_thr

    n_real, n_neg = len(real), len(false) + len(normal)
    assert (n_real, len(false), len(normal)) == (176, 18, 20), "expected 176 real + 18 false + 20 normal crops"
    assert set(real["path"].map(name)) == set(wc.loc[wc.group == "real", "filename"].map(name)), "real sets differ"

    print(f"Test crops: {n_real} real + {n_neg} negatives ({len(false)} false + {len(normal)} normal)\n")
    print(f"{'Method':<34} {'Real kept (recall)':<20} {'Negatives removed':<18} Prec.  F1")
    print(row("Keep every box (baseline)", n_real, n_real, 0, n_neg))
    w_real = int(wc.loc[wc.group == "real", "keep"].sum())
    w_removed = int((~wc.loc[wc.group != "real", "keep"]).sum())
    print(row(f"WinCLIP+ (thr {a.winclip_thr:g}, oracle)", w_real, n_real, w_removed, n_neg))
    s_real = int(real["pred"].sum())
    s_removed = int((false["pred"] == 0).sum() + (normal["pred"] == 0).sum())
    print(row("State Classifier (ConvNeXt-T)", s_real, n_real, s_removed, n_neg))
    print(f"\nflagged as defect:  false {int(false['pred'].sum())} / {len(false)}, normal {int(normal['pred'].sum())} / "
          f"{len(normal)} (State)  vs  false {int(wc.loc[wc.group == 'false', 'keep'].sum())}, "
          f"normal {int(wc.loc[wc.group == 'normal', 'keep'].sum())} (WinCLIP+)")


if __name__ == "__main__":
    main()
