"""Visualize how WinCLIP text_score / visual_ref_score relate to the ground-truth `actual` label.

Reads every *.csv in csv_raw/ (rows with empty `actual` are skipped; headers are forced to the 6 expected columns), writes to ./plots/:
  scores_overview.png  (scatter, box+strip per score, histograms, ROC curves)
  scores_clean.csv     (merged data used)
Needs only pandas, numpy, matplotlib.  actual: 1 = defect, 0 = normal.
"""
import glob
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "plots"
COLS = ["filename", "anomaly_score", "text_score", "visual_ref_score", "prediction", "actual"]
SCORES = ["text_score", "visual_ref_score"]
COLORS = {0: "#2ca02c", 1: "#d62728"}
NAMES = {0: "normal (0)", 1: "defect (1)"}


def load() -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(str(HERE / "csv_raw" / "*.csv"))):
        # force the 6-column layout: some files (e.g. C2__1782) have a header missing `actual`
        df = pd.read_csv(f, header=0, names=COLS)
        df["source"] = Path(f).stem.replace("pipeline_summary_", "").replace(".winclip", "")
        frames.append(df)
    d = pd.concat(frames, ignore_index=True)
    n = len(d)
    d = d.dropna(subset=["actual"] + SCORES).astype({"actual": int})
    print(f"{len(d)}/{n} labelled rows  (defect={int((d.actual == 1).sum())}, normal={int((d.actual == 0).sum())})")
    return d


def roc(score: np.ndarray, y: np.ndarray):
    order = np.argsort(-score)
    y = y[order]
    tpr = np.concatenate([[0], np.cumsum(y) / y.sum()])
    fpr = np.concatenate([[0], np.cumsum(1 - y) / (1 - y).sum()])
    return fpr, tpr, np.trapezoid(tpr, fpr)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    d = load()
    d.to_csv(OUT / "scores_clean.csv", index=False)
    y = d.actual.to_numpy()
    rng = np.random.default_rng(0)

    fig, ax = plt.subplots(2, 3, figsize=(17, 10))

    # scatter text vs visual
    a = ax[0, 0]
    for k in (0, 1):
        s = d[d.actual == k]
        a.scatter(s.text_score, s.visual_ref_score, c=COLORS[k], label=f"{NAMES[k]} n={len(s)}", alpha=.7, edgecolor="k", lw=.3)
    a.set(xlabel="text_score", ylabel="visual_ref_score", title="text vs visual score")
    a.legend()
    a.grid(alpha=.3)

    # box + strip per score
    for a, c in zip((ax[0, 1], ax[0, 2]), SCORES):
        data = [d.loc[d.actual == k, c] for k in (0, 1)]
        a.boxplot(data, tick_labels=[NAMES[0], NAMES[1]], showfliers=False)
        for i, k in enumerate((0, 1), 1):
            a.scatter(i + rng.uniform(-.15, .15, len(data[i - 1])), data[i - 1], c=COLORS[k], alpha=.6, s=18)
        rho = d[c].rank().corr(d.actual.rank())
        a.set(ylabel=c, title=f"{c} by actual (Spearman ρ={rho:.2f})")
        a.grid(alpha=.3)

    # histograms
    for a, c in zip((ax[1, 0], ax[1, 1]), SCORES):
        bins = np.linspace(d[c].min(), 1, 25)
        for k in (0, 1):
            a.hist(d.loc[d.actual == k, c], bins=bins, color=COLORS[k], alpha=.55, label=NAMES[k], density=True)
        a.set(xlabel=c, ylabel="density", title=f"{c} distribution")
        a.legend()

    # ROC
    a = ax[1, 2]
    for c in SCORES + ["anomaly_score"]:
        if c in d:
            fpr, tpr, auc = roc(d[c].to_numpy(), y)
            a.plot(fpr, tpr, label=f"{c} (AUC={auc:.3f})")
    a.plot([0, 1], [0, 1], "k--", lw=.8)
    a.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC: score -> actual defect")
    a.legend(loc="lower right")
    a.grid(alpha=.3)

    fig.suptitle("WinCLIP scores vs actual label", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "scores_overview.png", dpi=150)
    print(f"saved {OUT / 'scores_overview.png'}")
    print(d.groupby("actual")[SCORES].agg(["mean", "median", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
