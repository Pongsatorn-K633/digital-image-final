"""Stage 1 experiment: classical golden template vs PatchCore (DL #1) vs AnomalyDINO (DL #2), same data, same rules.

    python scripts/stage1_compare.py            # after stage1_patchcore.py and import_labels.py (~3 min on the GPU)
    python scripts/stage1_compare.py --figures  # only redraw the figures from the saved results

All three methods:
  FIT   on the 41 fit normals only (aligned 1088 x 744 cartons, the same preprocessing).
  TUNE  tau on the 32 tune cartons (lowest false-alarm rate with every tune defect caught), and the two box lines
        (p99.99 / p99.9 of the tune normals' map values, the same box rule as Stage 1).
  TEST  once, on the 35 test cartons (25 defect + 10 held-out normals): carton AUROC + confusion matrix at tau, and
        the boxes against the hand labels (defects found, false boxes).

Methods
  Golden template (classical, no learning): per-pixel mean and std of the 41 normals (CIE Lab, Gaussian-blurred
      sigma 2 px to remove noise); z = |x - mean| / std, the largest of the 3 channels; averaged over 8 x 8-px cells
      -> a 93 x 136 map (the same grid as PatchCore). Carton score = highest cell.
  PatchCore (DL #1): the Stage-1 model; its saved scores and maps are reused (outputs/stage1/, no refit).
  AnomalyDINO (DL #2, Damm et al., WACV 2025): frozen DINOv2 ViT-S/14 (local weights, loaded with timm);
      980 x 672 input -> 48 x 70 patch tokens (384-d, last layer). Memory bank = every patch of the 41 normals (no
      coreset); patch score = cosine distance to its nearest normal patch; carton score = mean of the top 1 % of
      patches (as in the paper).

Outputs: outputs/stage1/compare/ (results.json, scores.csv, maps_golden.npz, maps_dino.npz) and docs/figures/
stage1_compare_*.png.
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
from PIL import Image  # noqa: F401  load Pillow before torch / torchvision (Windows DLL clash)
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from box_eval import evaluate, read_yolo_labels  # noqa: E402
from boxes import box_settings, boxes_from_map, load_stage1  # noqa: E402
from preprocess import preprocess  # noqa: E402
from split import load_split, stage1_path  # noqa: E402
from stage1_patchcore import pick_threshold, summarize  # noqa: E402

DATA = os.path.join(ROOT, "SKU1")
STAGE1 = os.path.join(ROOT, "data", "stage1")
OUT1 = os.path.join(ROOT, "outputs", "stage1")
OUT = os.path.join(OUT1, "compare")
FIG = os.path.join(ROOT, "docs", "figures")
LABELS = os.path.join(ROOT, "data", "labels")
SIZE = (1088, 744)  # model input (w, h)
CELL = 8            # golden template: 8 x 8-px cells -> 93 x 136, like PatchCore's patches
DINO_IN = (980, 672)  # multiples of 14 -> 70 x 48 tokens
DINO_W = os.path.expanduser("~/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth")
METHODS = ("golden", "patchcore", "dino")
NAMES = {"golden": "Golden template (classical)", "patchcore": "PatchCore (DL #1)", "dino": "AnomalyDINO (DL #2)"}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# ---- golden template ------------------------------------------------------------------------------------------
def lab(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32), (0, 0), 2.0)


def golden_fit(fit_imgs: list) -> dict:
    x = np.stack([lab(i) for i in fit_imgs])
    mean, std = x.mean(0), x.std(0)
    floor = np.median(std, axis=(0, 1))  # per channel: a pixel whose normals barely vary must not explode
    return dict(mean=mean, std=np.maximum(std, floor))


def golden_map(model: dict, img: np.ndarray) -> np.ndarray:
    z = (np.abs(lab(img) - model["mean"]) / model["std"]).max(2)
    h, w = z.shape
    return z.reshape(h // CELL, CELL, w // CELL, CELL).mean((1, 3))


# ---- AnomalyDINO --------------------------------------------------------------------------------------------------
class AnomalyDINO:
    def __init__(self, device: str = "cuda"):
        import timm
        from timm.models.vision_transformer import checkpoint_filter_fn
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        m = timm.create_model("vit_small_patch14_dinov2", pretrained=False, img_size=DINO_IN[::-1], num_classes=0)
        sd = torch.load(DINO_W, map_location="cpu", weights_only=True)
        m.load_state_dict(checkpoint_filter_fn(sd, m))
        self.model = m.eval().to(self.device)
        self.grid = (DINO_IN[1] // 14, DINO_IN[0] // 14)
        self.mean = torch.tensor((0.485, 0.456, 0.406), device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor((0.229, 0.224, 0.225), device=self.device).view(1, 3, 1, 1)
        self.bank = None

    @torch.no_grad()
    def features(self, img_bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(cv2.resize(img_bgr, DINO_IN, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1)[None].float() / 255
        f = self.model.forward_features((x - self.mean) / self.std)[0, self.model.num_prefix_tokens:]
        return torch.nn.functional.normalize(f, dim=1)

    def fit(self, imgs: list):
        self.bank = torch.cat([self.features(i) for i in imgs]).half()

    @torch.no_grad()
    def score_map(self, img_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        f = self.features(img_bgr).half()
        best = torch.cat([(f[i:i + 1024] @ self.bank.T).max(1).values for i in range(0, len(f), 1024)])
        d = (1 - best.float()).clamp_min(0)
        k = max(1, int(0.01 * len(d)))
        return d.view(self.grid).cpu().numpy(), float(d.topk(k).values.mean())


# ---- run -----------------------------------------------------------------------------------------------------------
def run():
    rows = load_split(os.path.join(ROOT, "splits", "split_seed42.csv"), DATA)
    fit = [r for r in rows if r["stage1_role"] == "fit"]
    ev = [r for r in rows if r["stage1_role"] in ("tune", "test")]
    print(f"preprocessing {len(fit) + len(ev)} cartons ...")
    imgs = {r["image"]: cv2.resize(preprocess(cv2.imread(stage1_path(r, STAGE1))), SIZE, interpolation=cv2.INTER_AREA)
            for r in fit + ev}
    maps = {m: {} for m in METHODS}
    scores = {m: {} for m in METHODS}
    secs = {}

    t = time.time()
    gt = golden_fit([imgs[r["image"]] for r in fit])
    secs["golden_fit"] = time.time() - t
    t = time.time()
    for r in ev:
        maps["golden"][r["image"]] = golden_map(gt, imgs[r["image"]])
        scores["golden"][r["image"]] = float(maps["golden"][r["image"]].max())
    secs["golden_per_image"] = (time.time() - t) / len(ev)

    tau_pc, maps["patchcore"], scores["patchcore"] = load_stage1(OUT1)
    pc_metrics = json.load(open(os.path.join(OUT1, "metrics.json")))
    secs["patchcore_fit"] = pc_metrics["seconds"]["fit_total"]
    secs["patchcore_per_image"] = pc_metrics["seconds"]["score_per_image"]

    dino = AnomalyDINO()
    sync(); t = time.time()
    dino.fit([imgs[r["image"]] for r in fit])
    sync(); secs["dino_fit"] = time.time() - t
    dino.score_map(imgs[ev[0]["image"]])  # warm-up
    sync(); t = time.time()
    for r in ev:
        maps["dino"][r["image"]], scores["dino"][r["image"]] = dino.score_map(imgs[r["image"]])
    sync(); secs["dino_per_image"] = (time.time() - t) / len(ev)
    secs["dino_bank"] = list(dino.bank.shape)

    labels = {}
    for s in ("tune", "test"):
        stems = [r["image"] for r in rows if r["stage1_role"] == s and r["label"] == "defect"]
        labels.update(read_yolo_labels(os.path.join(LABELS, s), stems)[0])

    res = dict(seconds=secs, methods={})
    for m in METHODS:
        y = {s: np.array([int(r["label"] == "defect") for r in ev if r["stage1_role"] == s]) for s in ("tune", "test")}
        sc = {s: np.array([scores[m][r["image"]] for r in ev if r["stage1_role"] == s]) for s in ("tune", "test")}
        tau = pick_threshold(sc["tune"], y["tune"])
        cfg = box_settings([maps[m][r["image"]] for r in ev if r["stage1_role"] == "tune" and r["label"] == "normal"], "v1")
        out = dict(tau=tau, box_settings=cfg, grid=list(next(iter(maps[m].values())).shape))
        for s in ("tune", "test"):
            out[s] = summarize(sc[s], y[s], tau)
            d = [r["image"] for r in ev if r["stage1_role"] == s and r["label"] == "defect"]
            n = [r["image"] for r in ev if r["stage1_role"] == s and r["label"] == "normal"]
            preds = {i: (boxes_from_map(maps[m][i], cfg["seed"], cfg["grow"], cfg["merge_px"]) if scores[m][i] >= tau else [])
                     for i in d + n}
            out[s]["boxes"] = evaluate(preds, {i: labels[i] for i in d}, n)
        res["methods"][m] = out
        print(f"{NAMES[m]:30s} tau {tau:.3f}  test AUROC {out['test']['auroc']:.3f}  "
              f"TP {out['test']['tp']} FN {out['test']['fn']} FP {out['test']['fp']} TN {out['test']['tn']}  "
              f"found {100 * out['test']['boxes']['found']:.0f} %  precision {100 * (out['test']['boxes']['precision'] or 0):.0f} %")

    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), indent=2)
    np.savez_compressed(os.path.join(OUT, "maps_golden.npz"), **maps["golden"])
    np.savez_compressed(os.path.join(OUT, "maps_dino.npz"), **maps["dino"])
    with open(os.path.join(OUT, "scores.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "set", "label"] + list(METHODS))
        for r in ev:
            w.writerow([r["image"], r["stage1_role"], r["label"]] + [round(scores[m][r["image"]], 4) for m in METHODS])
    print(f"saved {os.path.relpath(OUT, ROOT)}/  ({json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in secs.items()})})")


# ---- figures -------------------------------------------------------------------------------------------------------
INK, INK2, GRIDC = "#191919", "#666666", "#e7e7e7"
C_NORMAL, C_DEFECT = "#257de0", "#f47230"  # same as docs/figures/stage1_scores.png
SHORT = {"golden": "Golden template", "patchcore": "PatchCore", "dino": "AnomalyDINO"}
# examples for the analysis slides, chosen from the per-carton test results (outputs/stage1/compare/results.json)
PROS = (("C2__2048", "light scratches and scuffs"), ("C2__2031", "thin ink marks, one on the carton edge"),
        ("C2__2052", "scratches next to printed text"))
CONS = (("C2__2054", "large whitish stain + tape print"), ("C2__2034", "faint scuffs, glare on the tape"),
        ("C2__2047", "a large defect over the print"))


def _style(plt):
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "axes.edgecolor": "#c2c2c2",
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def scores_figure(res: dict, rows: list, path: str):
    """One axis for all three methods: score / tau (1 = the threshold chosen on tune). Test cartons only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    fig, ax = plt.subplots(figsize=(7.6, 3.0), dpi=200)
    rng = np.random.default_rng(0)
    for k, m in enumerate(METHODS):
        tau = res["methods"][m]["tau"]
        for lab, col in (("normal", C_NORMAL), ("defect", C_DEFECT)):
            v = np.array([float(r[m]) / tau for r in rows if r["set"] == "test" and r["label"] == lab])
            ax.scatter(v, k + rng.uniform(-0.17, 0.17, len(v)), s=26, color=col, edgecolor="white", linewidth=0.8,
                       zorder=3, label=f"test {lab} ({len(v)})" if k == 0 else None)
        t = res["methods"][m]["test"]
        ax.text(1.02, k, f"AUROC {t['auroc']:.2f} · recall {t['recall']:.0%} · false alarms {t['fp']}",
                transform=ax.get_yaxis_transform(), fontsize=8.6, color=INK2, va="center")
    ax.axvline(1, color=INK, lw=1.3, ls=(0, (4, 3)), zorder=2)
    ax.text(1, -0.75, " τ (set on tune)", color=INK, fontsize=9, va="center")
    ax.set_xscale("log")
    ax.set_xticks([0.2, 0.5, 1, 2, 5])
    ax.set_xticklabels(["0.2", "0.5", "1", "2", "5"])
    ax.set_yticks(range(3))
    ax.set_yticklabels([NAMES[m] for m in METHODS], fontsize=10, color=INK)
    ax.set_ylim(2.6, -0.95)
    ax.set_xlabel("carton score ÷ τ   (log scale; ≥ 1 → flagged as anomaly)")
    ax.grid(axis="x", color=GRIDC, lw=0.8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9, handletextpad=0.2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def confusion_figure(res: dict, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), dpi=200)
    for ax, m in zip(axes, METHODS):
        t = res["methods"][m]["test"]
        cm = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
        ax.imshow(np.array([[1, 0], [0, 1]]), cmap=matplotlib.colors.ListedColormap(["#fbe3d6", "#dbe6fb"]), vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=15, fontweight="bold", color=INK)
        ax.set_xticks([0, 1], ["normal", "anomaly"])
        ax.set_yticks([0, 1], ["normal", "defect"])
        ax.set_xlabel("predicted", fontsize=9)
        ax.set_ylabel("true", fontsize=9)
        ax.set_title(SHORT[m], fontsize=10.5, color=INK)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _panel(img, amap, cfg, preds, gts, title_bgr=None):
    """Aligned carton (1088 x 744) + red wash above the grow line + blue boxes; missed labels in magenta."""
    from boxes import upsample
    u = upsample(amap)
    a = np.clip((u - cfg["grow"]) / (cfg["seed"] - cfg["grow"]), 0, 1)[..., None] * 0.75
    grey = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR).astype(np.float32)
    out = (grey * (1 - a) + np.array((40, 40, 220), np.float32) * a).astype(np.uint8)
    for b in preds:
        cv2.rectangle(out, (b["x"] // 2, b["y"] // 2), ((b["x"] + b["w"]) // 2, (b["y"] + b["h"]) // 2), (235, 99, 37), 4)
    from box_eval import cover
    for g in gts:
        if not any(cover(g, b) >= 0.5 for b in preds):
            x, y, w, h = (int(round(g[k] / 2)) for k in ("x", "y", "w", "h"))
            cv2.rectangle(out, (x - 6, y - 6), (x + w + 6, y + h + 6), (200, 0, 200), 5)
    return out


def examples_figure(res: dict, rows: list, examples, path: str, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    split = {r["image"]: r for r in load_split(os.path.join(ROOT, "splits", "split_seed42.csv"), DATA)}
    _, pc_maps, _ = load_stage1(OUT1)
    maps = {"golden": dict(np.load(os.path.join(OUT, "maps_golden.npz"))), "patchcore": pc_maps,
            "dino": dict(np.load(os.path.join(OUT, "maps_dino.npz")))}
    fig, axes = plt.subplots(len(examples), 4, figsize=(12.4, 2.62 * len(examples)), dpi=170)
    for row, (s, what) in zip(axes, examples):
        img = cv2.resize(preprocess(cv2.imread(stage1_path(split[s], STAGE1))), SIZE, interpolation=cv2.INTER_AREA)
        gts = read_yolo_labels(os.path.join(LABELS, split[s]["stage1_role"]), [s])[0][s]
        lab = img.copy()
        for g in gts:
            x, y, w, h = (int(round(g[k] / 2)) for k in ("x", "y", "w", "h"))
            cv2.rectangle(lab, (x, y), (x + w, y + h), (60, 170, 40), 4)
        panels = [(lab, f"{s}: {len(gts)} labelled defects\n{what}")]
        for m in METHODS:
            v = res["methods"][m]
            cfg = v["box_settings"]
            preds = boxes_from_map(maps[m][s], cfg["seed"], cfg["grow"], cfg["merge_px"])
            pc = v["test"]["boxes"]["per_carton"][s]
            panels.append((_panel(img, maps[m][s], cfg, preds, gts),
                           f"{SHORT[m]}: found {pc['found']}/{pc['labels']}\n{pc['boxes']} boxes, {pc['false']} false"))
        for ax, (im, t) in zip(row, panels):
            ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            ax.set_title(t, fontsize=10.5, loc="left", color=INK, linespacing=1.15)
            ax.axis("off")
    fig.suptitle(title, x=0.005, ha="left", fontsize=10.5, color=INK2, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def boxes_figure(res: dict, path: str):
    """Test boxes vs the hand labels: 4 variants x 3 measures. PatchCore V0 = one threshold (eval_boxes.py --rule v0)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    v0 = json.load(open(os.path.join(OUT1, "boxes", "eval_test_v0.json")))
    rows = [("Golden template", res["methods"]["golden"]["test"]["boxes"], "#9aa3ad"),
            ("PatchCore, one line (V0)", v0, "#9aa3ad"),
            ("PatchCore, two lines (V1)", res["methods"]["patchcore"]["test"]["boxes"], "#2563EB"),
            ("AnomalyDINO", res["methods"]["dino"]["test"]["boxes"], "#9aa3ad")]
    cols = (("Labelled defects inside a box", lambda b: 100 * b["found"], "{:.0f} %", 100),
            ("False boxes per defect carton", lambda b: b["false_boxes_per_defect_carton"], "{:.1f}", 4.4),
            ("Share of the carton sent on", lambda b: 100 * b["area_sent_median"], "{:.0f} %", 16))
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.3), dpi=200, sharey=True)
    for ax, (title, f, fmt, xmax) in zip(axes, cols):
        for k, (name, b, col) in enumerate(rows):
            v = f(b)
            ax.barh(k, v, color=col, height=0.62)
            ax.text(v + xmax * 0.02, k, fmt.format(v), va="center", fontsize=9.5, color=INK)
        ax.set_xlim(0, xmax * 1.18)
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        ax.set_xticks([])
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=10, color=INK)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def figures():
    res = json.load(open(os.path.join(OUT, "results.json")))
    rows = list(csv.DictReader(open(os.path.join(OUT, "scores.csv"))))
    scores_figure(res, rows, os.path.join(FIG, "stage1_compare_scores.png"))
    confusion_figure(res, os.path.join(FIG, "stage1_compare_confusion.png"))
    boxes_figure(res, os.path.join(FIG, "stage1_compare_boxes.png"))
    key = "green = hand label · red = heat-map above the grow line · blue = box · magenta = labelled defect with no box"
    examples_figure(res, rows, PROS, os.path.join(FIG, "stage1_compare_pros.png"), key)
    examples_figure(res, rows, CONS, os.path.join(FIG, "stage1_compare_cons.png"), key)
    print("figures: docs/figures/stage1_compare_{scores,confusion,pros,cons}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figures", action="store_true")
    a = ap.parse_args()
    if not a.figures:
        run()
    figures()
