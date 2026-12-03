"""Stage 1 demo: PatchCore anomaly classification (is this carton normal or abnormal?).

    python scripts/stage1_patchcore.py                                   # fit -> tune tau -> test -> figures
    python scripts/stage1_patchcore.py --image data/stage1/3_inference/test_defective/C2__2030.bmp   # score one carton

Data: one folder per step under data/stage1/ (built from splits/split_seed42.csv on the first run):
    1_fit/normal                                 41 normal images  -> memory bank (no defect images, no labels)
    2_tune/normal + 2_tune/defect                10 + 22 images    -> threshold tau
    3_inference/heldout_normal + test_defective  10 + 25 images    -> final numbers (all 25 Cam2 Test images are defective)

Outputs: outputs/stage1/ (stage1.pt, scores.csv, metrics.json, maps.npz) and docs/figures/stage1_*.png
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from patchcore import PatchCore, heat_overlay  # noqa: E402
from preprocess import preprocess  # noqa: E402
from split import load_split, make_stage1_folders, stage1_path  # noqa: E402

DATA = os.path.join(ROOT, "SKU1")
STAGE1 = os.path.join(ROOT, "data", "stage1")  # one folder per step, see src/split.py
SPLIT_CSV = os.path.join(ROOT, "splits", "split_seed42.csv")
OUT = os.path.join(ROOT, "outputs", "stage1")
FIG = os.path.join(ROOT, "docs", "figures")

# chart palette (normal / defect = categorical slots 1 / 2; heat-map = one hue, red)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
C_NORMAL, C_DEFECT = "#257de0", "#f47230"


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def bmp_path(row: dict) -> str:
    return stage1_path(row, STAGE1)


def is_defect(row: dict) -> int:
    return 0 if row["label"] == "normal" else 1


def pick_threshold(scores: np.ndarray, y: np.ndarray) -> float:
    """Lowest false-alarm rate while catching every tuning defect (recall = 100%)."""
    lowest_defect, highest_normal = scores[y == 1].min(), scores[y == 0].max()
    if lowest_defect > highest_normal:  # perfectly separated: put tau in the middle of the gap
        return float((lowest_defect + highest_normal) / 2)
    return float(lowest_defect)


def summarize(scores: np.ndarray, y: np.ndarray, tau: float) -> dict:
    from sklearn.metrics import roc_auc_score
    pred = (scores >= tau).astype(int)
    tp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 1)).sum())
    fp, tn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    return dict(n=int(len(y)), n_normal=int((y == 0).sum()), n_defect=int((y == 1).sum()),
                auroc=float(roc_auc_score(y, scores)), recall=rec, specificity=tn / (tn + fp) if tn + fp else float("nan"),
                precision=prec, f1=2 * prec * rec / (prec + rec) if prec + rec else float("nan"),
                tp=tp, fp=fp, tn=tn, fn=fn)


# ---- figures ------------------------------------------------------------------------------
def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                         "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    return plt



def plot_scores(res: list[dict], tau: float, m_tune: dict, m_test: dict, path: str):
    plt = _style()
    groups = [("Tune: normal", "tune", 0), ("Tune: defect", "tune", 1),
              ("Test: held-out normal", "test", 0), ("Test: Cam2 Test\n(all defective)", "test", 1)]
    fig, ax = plt.subplots(figsize=(9, 4.0), dpi=200)
    rng = np.random.default_rng(0)
    allx = np.array([r["score"] for r in res])
    for k, (name, role, y) in enumerate(groups):
        s = np.array([r["score"] for r in res if r["stage1_role"] == role and r["y"] == y])
        yy = len(groups) - 1 - k + rng.uniform(-0.16, 0.16, len(s))
        ax.scatter(s, yy, s=46, color=C_DEFECT if y else C_NORMAL, edgecolors="white", linewidths=1.2, zorder=3)
    ax.axvline(tau, color=INK, lw=1.4, ls=(0, (4, 3)), zorder=2)
    ax.text(tau, 3.62, f"  τ = {tau:.2f}  →  flagged as anomaly", color=INK, va="center", ha="left", fontsize=9.5)
    ax.text(tau, 3.62, "normal  ←  ", color=INK2, va="center", ha="right", fontsize=9.5)
    ax.set_yticks(range(len(groups)))
    counts = [sum(1 for r in res if r["stage1_role"] == g[1] and r["y"] == g[2]) for g in groups]
    ax.set_yticklabels([f"{g[0]}  ({c})" for g, c in zip(groups[::-1], counts[::-1])], color=INK)
    ax.set_ylim(-0.6, 3.95)
    pad = (allx.max() - allx.min()) * 0.06
    ax.set_xlim(allx.min() - pad, allx.max() + pad)
    ax.set_xlabel("image anomaly score  (distance of the most unusual patch to its nearest normal patch)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=C_NORMAL, mec="white", ms=8, label="normal carton"),
                       Line2D([], [], marker="o", ls="", color=C_DEFECT, mec="white", ms=8, label="defective carton")],
              loc="upper left", ncol=2, frameon=False, fontsize=9, handletextpad=0.2, columnspacing=1.2)
    fig.suptitle("Stage 1 (PatchCore): one score per carton", x=0.01, y=0.98, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.885, f"Tune AUROC {m_tune['auroc']:.3f} · Test AUROC {m_test['auroc']:.3f} · "
             f"test at τ: {m_test['tp']}/{m_test['n_defect']} defects caught, "
             f"{m_test['fp']}/{m_test['n_normal']} false alarms", fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_heatmaps(panels: list[tuple[str, dict]], imgs: dict, maps: dict, tau: float, lo: float, path: str):
    plt = _style()
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), dpi=170)
    for ax, (caption, r) in zip(axes.ravel(), panels):
        ax.imshow(heat_overlay(imgs[r["image"]], maps[r["image"]], lo, tau, tau))
        verdict = "ANOMALY" if r["score"] >= tau else "normal"
        ax.set_title(f"{caption}\n{r['image']} · score {r['score']:.2f} → {verdict}", fontsize=9.5, loc="left", color=INK)
        ax.axis("off")
    fig.suptitle("Where Stage 1 looks: red = patch far from every normal patch, dark outline = patch score ≥ τ "
                 f"(τ = {tau:.2f})", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.text(0.01, 0.005, "The map is for explanation only. Stage 1 outputs a single normal / anomaly decision per carton.",
             fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97), h_pad=2.5)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def save_jpg(path: str, img_bgr: np.ndarray, width: int):
    h, w = img_bgr.shape[:2]
    cv2.imwrite(path, cv2.resize(img_bgr, (width, round(h * width / w)), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 90])


# ---- main ---------------------------------------------------------------------------------
def run(args):
    rows = load_split(SPLIT_CSV, DATA)
    make_stage1_folders(rows, DATA, STAGE1)  # no-op when data/stage1/ is already complete
    size = tuple(args.size)
    os.makedirs(OUT, exist_ok=True)

    print(f"[1/5] preprocessing {len(rows)} images (align + flat-field) ...")
    imgs, t_pre = {}, []
    for r in rows:
        t0 = time.perf_counter()
        a = preprocess(cv2.imread(bmp_path(r)))
        t_pre.append(time.perf_counter() - t0)
        imgs[r["image"]] = cv2.resize(a, size, interpolation=cv2.INTER_AREA)

    fit_rows = [r for r in rows if r["stage1_role"] == "fit"]
    print(f"[2/5] fitting PatchCore on {len(fit_rows)} normal images ...")
    model = PatchCore(input_size=size, coreset_ratio=args.coreset)
    sync(); t0 = time.perf_counter()
    model.fit(imgs[r["image"]] for r in fit_rows)
    sync(); t_fit = time.perf_counter() - t0
    print(f"      {model.n_fit_vectors:,} patch vectors -> memory bank {tuple(model.memory_bank.shape)} in {t_fit:.1f} s")

    print("[3/5] scoring tune + test images ...")
    res, maps, t_score = [], {}, []
    model.predict(imgs[fit_rows[0]["image"]])  # warm-up (CUDA kernels)
    for r in rows:
        if r["stage1_role"] == "fit":
            continue
        sync(); t0 = time.perf_counter()
        s, m = model.predict(imgs[r["image"]])
        sync(); t_score.append(time.perf_counter() - t0)
        maps[r["image"]] = m
        res.append(dict(r, y=is_defect(r), score=s))

    tune = [r for r in res if r["stage1_role"] == "tune"]
    test = [r for r in res if r["stage1_role"] == "test"]
    arr = lambda rs, k: np.array([r[k] for r in rs])  # noqa: E731
    tau = pick_threshold(arr(tune, "score"), arr(tune, "y"))
    m_tune = summarize(arr(tune, "score"), arr(tune, "y"), tau)
    m_test = summarize(arr(test, "score"), arr(test, "y"), tau)
    for r in res:
        r["prediction"] = "anomaly" if r["score"] >= tau else "normal"
    # heat-map colour scale (display only): red starts where a normal carton's top-1% patches end
    normal_patches = np.concatenate([maps[r["image"]].ravel() for r in tune if r["y"] == 0])
    lo = float(np.percentile(normal_patches, 99))

    print("[4/5] saving outputs ...")
    model.save(os.path.join(OUT, "stage1.pt"), tau=tau, heat_lo=lo)
    with open(os.path.join(OUT, "scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "folder", "label", "stage1_role", "score", "prediction"], extrasaction="ignore")
        w.writeheader()
        w.writerows(res)
    np.savez_compressed(os.path.join(OUT, "maps.npz"), **maps)
    metrics = dict(
        model="PatchCore, WideResNet-50-2 (ImageNet, frozen), layers 2+3",
        input_size=list(size), coreset_ratio=args.coreset, patch_grid=list(next(iter(maps.values())).shape),
        n_fit_images=len(fit_rows), n_fit_vectors=model.n_fit_vectors, memory_bank=list(model.memory_bank.shape),
        memory_bank_mb=round(model.memory_bank.numel() * 4 / 1e6, 1), tau=tau, tune=m_tune, test=m_test,
        seconds=dict(preprocess_per_image=float(np.mean(t_pre)), fit_total=t_fit, score_per_image=float(np.mean(t_score))),
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        note="All 25 Cam2 Test images are defective (confirmed by the team); no box or type labels yet.")
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("[5/5] figures ...")
    plot_scores(res, tau, m_tune, m_test, os.path.join(FIG, "stage1_scores.png"))
    by = lambda rs: sorted(rs, key=lambda r: r["score"])  # noqa: E731
    tn_, td_ = by([r for r in tune if r["y"] == 0]), by([r for r in tune if r["y"] == 1])
    named = {r["image"]: r for r in test}
    panels = [("Typical normal (tune)", tn_[len(tn_) // 2]), ("Most unusual normal (tune)", tn_[-1]),
              ("Hardest defect (tune, lowest score)", td_[0]), ("Clearest defect (tune)", td_[-1]),
              ("Test carton C2__2030", named.get("C2__2030", test[-1])),
              ("Test carton C2__2054 (whitish stain)", named.get("C2__2054", test[0]))]
    plot_heatmaps(panels, imgs, maps, tau, lo, os.path.join(FIG, "stage1_heatmaps.png"))

    # thumbnails for the Stage-1 diagram (all real data)
    for i, r in enumerate(fit_rows[:3]):
        save_jpg(os.path.join(FIG, f"stage1_diag_fit_{i}.jpg"), imgs[r["image"]], 400)
    save_jpg(os.path.join(FIG, "stage1_diag_tune_defect.jpg"), imgs[td_[-1]["image"]], 400)
    test_r = named.get("C2__2030", test[-1])
    save_jpg(os.path.join(FIG, "stage1_diag_test.jpg"), imgs[test_r["image"]], 500)
    heat = heat_overlay(imgs[test_r["image"]], maps[test_r["image"]], lo, tau, tau)
    save_jpg(os.path.join(FIG, "stage1_diag_heat.jpg"), cv2.cvtColor(heat, cv2.COLOR_RGB2BGR), 500)

    print(json.dumps({k: metrics[k] for k in ("tau", "tune", "test", "seconds", "memory_bank", "memory_bank_mb")}, indent=2))


def score_one(args):
    model = PatchCore()
    ckpt = model.load(os.path.join(OUT, "stage1.pt"))
    tau = ckpt["tau"]
    t0 = time.perf_counter()
    img = cv2.resize(preprocess(cv2.imread(args.image)), model.input_size, interpolation=cv2.INTER_AREA)
    s, m = model.predict(img)
    dt = time.perf_counter() - t0
    verdict = "ANOMALY" if s >= tau else "normal"
    out = os.path.join(OUT, os.path.splitext(os.path.basename(args.image))[0] + "_heatmap.jpg")
    lo = ckpt["heat_lo"]
    cv2.imwrite(out, cv2.cvtColor(heat_overlay(img, m, lo, tau, tau), cv2.COLOR_RGB2BGR))
    print(f"{os.path.basename(args.image)}: score {s:.3f} vs tau {tau:.3f} -> {verdict}   ({dt:.2f} s)  heat-map: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coreset", type=float, default=0.1, help="fraction of patch vectors kept in the memory bank")
    ap.add_argument("--size", type=int, nargs=2, default=(1088, 744), metavar=("W", "H"), help="CNN input size")
    ap.add_argument("--image", help="score one BMP with the saved model (outputs/stage1/stage1.pt) and exit")
    a = ap.parse_args()
    score_one(a) if a.image else run(a)
