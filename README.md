# Carton Defect Inspection

Final project for 2110651 Digital Image Processing: a pipeline that separates defective cartons from normal ones,
finds where each defect is, and tells what kind of defect it is (SKU1 cartons, top camera).

- **Slides:** [slides/Carton_Defect_Inspection_10min_v3.pptx](slides/Carton_Defect_Inspection_10min_v3.pptx) (10-minute talk + appendix)
- **Full write-up:** [project.md](project.md) (data findings, models, metrics, experiments, literature)
- **This repository holds Stage 1** (code, labels, demo app) and the crop package it hands to Stages 2 and 2.2.

## Pipeline

| Stage | Question | Method | Output |
|---|---|---|---|
| 1 | Is this carton normal? If not, where should we look? | PatchCore (fitted on normal cartons only) + heat-map → boxes (two thresholds, as in Canny, with region growing) | **normal**, or **anomaly** + boxes and crops |
| 2 | Is this box a real defect? | see the slides (Stage 2 section) | keep or drop each box |
| 2.2 | What kind of defect is it? | see the slides (Stage 2.2 section) | **ink**, **scratch** or **both** per kept box |

Stage 1 has three steps: **fit** (memory bank from 41 normal cartons), **tune** (τ per carton, two box lines per
patch) and **inference** (score vs τ, then boxes for a flagged carton). It is built for recall: a false box costs a
Stage-2 check, but a missed defect is lost.

### Stage 1 results (test set, used once)

| | Golden template | **PatchCore (ours)** | AnomalyDINO |
|---|---|---|---|
| Carton AUROC | 1.00 | **1.00** | 1.00 |
| Normal cartons flagged | 0 / 10 | **0 / 10** | 0 / 10 |
| Defects found (≥ half of a label inside one box) | 77 % | **97 %** (179 / 185) | 99 % |
| False boxes per defective carton | 2.1 | **0.84** | 3.6 |

The perfect carton scores come with a caveat: all normal photos come from one capture session and all defect photos
from another, so part of the gap may be session, not defect.

## Setup

**Requirements:** [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or Anaconda, and Git. An NVIDIA GPU is recommended (we used an RTX 4070 Laptop GPU). Without one, PyTorch falls back to the
CPU, which is much slower. Tested on Windows 11.

```bash
git clone https://github.com/Pongsatorn-K633/digital-image-final.git
cd digital-image-final
conda env create -f environment.yml      # creates the "defect-detection" environment (PyTorch 2.6, CUDA 12.4 build)
conda activate defect-detection
```

To pick up later changes to `environment.yml`: `conda env update -f environment.yml --prune`.

### Data (private, not in the repository)

The carton photos are private and are not committed. Ask the team for the `SKU1` folder and put it in the repository
root, with these three sub-folders (2448 × 2048 BMP, about 1.6 GB):

```
SKU1/
├── Cam2 Normal/   61 normal cartons     (41 fit, 10 tune, 10 test)
├── Cam2 Defect/   22 defective cartons  (tune)
└── Cam2 Test/     25 defective cartons  (test)
```

The split is fixed in [splits/split_seed42.csv](splits/split_seed42.csv). The first run puts each image into
`data/stage1/<step>/` as a hard link to `SKU1/` (no extra disk space; it falls back to a copy if linking fails).
`SKU1/` itself is never changed.

### Model weights

- **WideResNet-50-2** (PatchCore): downloaded automatically by torchvision on the first run (~130 MB).
- **DINOv2 ViT-S/14** (only for the AnomalyDINO comparison): download it once into the torch hub cache:

  ```bash
  mkdir -p ~/.cache/torch/hub/checkpoints
  curl -L -o ~/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
  ```

## Replicate the results

Run from the repository root with the environment active. Each step reads what the one before it saved in `outputs/`.

```bash
python scripts/stage1_patchcore.py          # 1. fit on 41 normals, pick tau on tune, test once   (a few minutes)
python scripts/stage1_boxes.py              # 2. boxes + crops for every flagged carton            (seconds)
python scripts/eval_boxes.py --set test     # 3. boxes vs the hand labels in data/labels/test/     (seconds)
python scripts/stage1_compare.py            # 4. golden template vs PatchCore vs AnomalyDINO      (~3 min on GPU)
python scripts/export_stage2_package.py     # 5. crops sorted for Stages 2 / 2.2 -> outputs/stage1_crops_for_stage2.zip
```

What you should see:

| Step | Result | Saved in |
|---|---|---|
| 1 | τ = 1.77; tune and test AUROC 1.00; fit ≈ 81 s on an RTX 4070 Laptop GPU | `outputs/stage1/metrics.json`, `scores.csv`, `stage1.pt`, `maps.npz` |
| 2 | seed line 1.40, grow line 1.14 (from the 10 tune normals); 194 boxes on the 25 test cartons | `outputs/stage1/boxes/` |
| 3 | 179 / 185 defects found (97 %), precision 89 %, 0.84 false boxes per defective carton, 0 on normal cartons | `outputs/stage1/boxes/eval_test_v1.json` |
| 4 | the comparison table above | `outputs/stage1/compare/`, `docs/figures/stage1_compare_*.png` |
| 5 | test package: 173 real + 21 false crops | `outputs/stage1_crops_for_stage2.zip` |

The coreset uses a fixed seed, so step 1 gives the same memory bank each time on the same hardware. GPU kernels can
change the last digits of a score.

## Demo web app

An interactive page that walks through the three Stage-1 steps on our data.

```bash
python scripts/stage1_patchcore.py   # once, if outputs/stage1/stage1.pt does not exist yet (step 1 above)
python app/server.py                 # then open http://127.0.0.1:9000 in a browser
```

Stop it with `Ctrl+C`. Use `--port 9001` if port 9000 is busy. The server runs on this computer only (`127.0.0.1`).

What the page shows:

1. **Fit**: the 41 normal cartons and the memory bank. The *Rebuild* button refits it live (~1.5 min on the GPU).
2. **Tune**: every tune carton's score. Drag τ and watch defects caught vs false alarms. Below it are the per-patch
   box lines and the final test results, for cartons and for boxes.
3. **Inspect**: pick a test carton (or upload a top-view photo) → original → aligned + flat-field → heat-map → score
   vs τ → verdict. For a flagged carton, **Where to look: boxes** shows the boxes and the crop each one sends to Stage 2.
   For a hand-labelled carton it also draws the labels (green = found, magenta = missed) and marks false boxes (dashed
   orange), as on the analysis slide.

Thumbnails are cached in `outputs/app_cache/`. The first page load after a start takes a few seconds while the cache fills.

## Project structure

```
.
├── project.md                       # project write-up: data, pipeline, models, metrics, literature
├── src/preprocess.py                # find + align the carton, flat-field correction
├── src/split.py                     # the fixed seed-42 split shared by all stages
├── src/patchcore.py                 # Stage 1 model (PatchCore)
├── src/boxes.py                     # heat-map -> boxes (two thresholds + region growing)
├── src/box_eval.py                  # box metrics vs the hand labels
├── splits/split_seed42.csv          # which image is fit / tune / test
├── scripts/stage1_patchcore.py      # Stage 1: fit, tune tau, test, figures
├── scripts/stage1_boxes.py          # boxes + crops for every flagged carton
├── scripts/eval_boxes.py            # score the boxes against the labels
├── scripts/stage1_compare.py        # experiment: golden template vs PatchCore vs AnomalyDINO
├── scripts/stage1_review.py         # review sheets: seed / grown / dropped regions, 35 inference cartons
├── scripts/export_stage2_package.py # crops sorted real / false (+ type) -> zip for Stages 2 / 2.2
├── scripts/export_for_labeling.py   # aligned defect images for CVAT -> data/labeling/
├── scripts/import_labels.py         # labels drawn on the raw photos -> aligned-carton labels
├── scripts/make_stage1_folders.py   # builds data/stage1/ by hand (the scripts and app also do it on first run)
├── scripts/make_figures.py          # dataset / preprocessing figures in docs/figures/
├── app/                             # demo web app (FastAPI server + one static page)
├── data/labels/                     # hand-drawn boxes (scratch, ink), YOLO format, tracked in git
├── data/stage1/                     # Stage-1 images by step (links to SKU1/, git-ignored)
├── docs/labeling_guide.md           # how the labels were drawn
├── docs/figures/                    # figures used in project.md and the slides
├── slides/                          # the talk deck
└── environment.yml                  # conda environment
```

`SKU1/` and `outputs/` are git-ignored.

## More detail on each script

### Stage 1: PatchCore

```bash
python scripts/stage1_patchcore.py
python scripts/stage1_patchcore.py --image data/stage1/3_inference/test_defective/C2__2030.bmp   # score one carton
```

Builds the memory bank (WideResNet-50-2, ImageNet, frozen, blocks 2 + 3; 1088 × 744 input; 10 % greedy coreset),
places τ in the middle of the gap between the tune normals and tune defects, and tests once. Figures:
`docs/figures/stage1_scores.png`, `stage1_heatmaps.png`.

### Stage 1 boxes

```bash
python scripts/stage1_boxes.py              # V1 rule (default)
python scripts/stage1_boxes.py --rule v0    # the simple one-threshold rule, for comparison
```

Reads the saved maps in `outputs/stage1/maps.npz` (nothing is refitted). The two box lines come from the 10 tune
normals only. Regions of the smoothed map grow down to p99.9 of their patch scores (the grow line). A region is kept
if it holds a patch whose own (unblurred) score reaches p99.99 (the seed line). Each kept region becomes one box. This
works like the two thresholds of the Canny edge detector (hysteresis), or seeded region growing. Box coordinates are
pixels of the 2176 × 1488 aligned carton. It takes about 31 ms per carton. `python scripts/stage1_review.py` draws
the seed / grown / dropped regions for the 35 inference cartons in `outputs/stage1/review/`.

### Labels and box evaluation

The hand labels are already in `data/labels/tune/` and `data/labels/test/` (2 classes: scratch, ink), so steps 3–5
above need no labelling. To redo them:

```bash
python scripts/export_for_labeling.py       # 47 aligned defect images -> data/labeling/
# draw boxes in CVAT, export YOLO 1.1 -> data/labels/<set>/   (rules: docs/labeling_guide.md)
python scripts/import_labels.py data/labels/raw_frame   # our labels were drawn on the raw photos: move them into the aligned carton
python scripts/eval_boxes.py --set tune --draw          # check by eye
```

`eval_boxes.py` reports defects found (≥ 50 % of a label inside one box), recall at IoU 0.3, false boxes per carton
(a box that neither overlaps a label at IoU ≥ 0.3 nor holds half of one), the share of the carton sent to Stage 2, and
class-agnostic mAP.

### Stage 1 comparison

```bash
python scripts/stage1_compare.py            # all three methods
python scripts/stage1_compare.py --figures  # redraw docs/figures/stage1_compare_*.png only
```

All three methods use the same split and rules: fit on the 41 normals, τ and box lines from tune, test once, boxes vs
the hand labels. AnomalyDINO loads the local DINOv2 weights with `timm` (no hub code is run).
