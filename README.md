# Defect Detection

Digital image processing final project (2110651): finding and typing surface defects on cartons (SKU1, top camera).

## Setup

This project uses a conda environment named `defect-detection`.

```bash
# Create the environment
conda env create -f environment.yml

# Activate it
conda activate defect-detection
```

To pick up changes to `environment.yml` later:

```bash
conda env update -f environment.yml --prune
```

To use the environment in Jupyter / VS Code notebooks, select the `defect-detection` kernel.

## Pipeline (v2)

Every carton goes through three stages; only Stage 1 is fitted, the others work on its output:

| Stage | Question | Method | Output |
|---|---|---|---|
| 1 | Is this carton normal? If not, where should we look? | PatchCore (normal images only), high recall; boxes from its heat-map | **normal** (OK), or **anomaly** + a few boxes and crops |
| 2 | Is this box a real defect? | WinCLIP few-shot (strict), frontier-model API for unsure boxes | keep or reject each box; all rejected → OK |
| 2.2 | What type is it? | vision-language model, 2 classes | **scratch** or **ink** per kept box |

Stage 1 has three steps: **fit** (memory bank from normal cartons), **tune** (two kinds of threshold: per carton,
τ for normal vs anomaly; per patch, the two box lines) and **inference** (score vs τ, then boxes for a flagged carton).
It is built for recall: a false box costs a Stage-2 check, a missed defect is lost. Stage 2 is the strict filter. See [project.md](project.md) for the full plan (models, training, metrics, experiments, literature).

## Project Structure

```
.
├── project.md              # project overview: data findings, pipeline, models, metrics, literature
├── src/preprocess.py       # carton alignment, flat-field correction, CLAHE, tiling
├── src/split.py            # the fixed seed-42 split shared by all stages
├── src/patchcore.py        # Stage 1 model (PatchCore)
├── src/boxes.py            # Stage 1 boxes: heat-map -> boxes (two-level threshold = region growing)
├── src/box_eval.py         # box metrics vs hand labels (defects found, false boxes, mAP)
├── splits/split_seed42.csv # which image is fit / tune / test
├── scripts/make_figures.py # regenerates docs/figures/
├── scripts/make_stage1_folders.py # puts the Stage-1 images into data/stage1/ (one folder per step)
├── scripts/stage1_patchcore.py    # Stage 1: fit, tune tau, test, figures
├── scripts/stage1_boxes.py        # Stage 1 boxes: boxes + crops for every flagged carton
├── scripts/stage1_review.py       # review sheet: seed / grown / dropped regions + boxes, 35 inference cartons
├── scripts/stage1_compare.py      # Stage 1 experiment: golden template vs PatchCore vs AnomalyDINO
├── scripts/export_for_labeling.py # aligned defect images for CVAT -> data/labeling/
├── scripts/eval_boxes.py          # score the Stage-1 boxes against the labels
├── scripts/import_labels.py       # labels drawn on the raw photos -> aligned-carton labels
├── scripts/export_stage2_package.py # crops sorted into real / false (+ type) -> zip for Stages 2 / 2.2
├── app/                    # demo web app (FastAPI server + one static page): Stage 1 with boxes
├── data/stage1/            # Stage-1 images by step (hard links to SKU1/, git-ignored)
├── data/labeling/          # images to label (generated, git-ignored)
├── data/labels/            # hand-drawn boxes, CVAT YOLO export (tracked in git)
├── docs/labeling_guide.md  # how to draw the boxes (2 classes: scratch, ink)
├── docs/figures/           # figures used in project.md and the slides
├── slides/                 # presentation (course template) + editable diagrams
├── environment.yml         # Conda environment definition
├── README.md
└── .gitignore
```

## Data

The raw data lives in `SKU1/` (`Cam2 Normal`, `Cam2 Defect`, `Cam2 Test`; 2448×2048 BMP, ~1.6 GB). It is not committed to the repository (see `.gitignore`).

```bash
python scripts/make_figures.py   # rebuild the dataset / preprocessing figures
```

Stage 1 reads its images from one folder per step, built from `splits/split_seed42.csv`:

```
data/stage1/
├── 1_fit/normal/                    41   step 1: build the memory bank (normal only)
├── 2_tune/normal/                   10   step 2: pick the threshold τ
├── 2_tune/defect/                   22
├── 3_inference/heldout_normal/      10   step 3: final test, used once
└── 3_inference/test_defective/      25   (all of Cam2 Test)
```

The files are hard links to `SKU1/`: the same images, with no extra disk space, and `SKU1/` is left unchanged for the
later stages. The Stage-1 script and the demo app create the folders on their first run; to build them by hand, run
`python scripts/make_stage1_folders.py` (add `--copy` for real copies, about 1.6 GB). To change which image belongs to
which step, edit the split, not the folders.

The pipeline diagrams (`docs/figures/pipeline_inference.png`, `pipeline_training.png`) are exported from
`slides/pipeline_diagrams.pptx`, and the Stage-1 diagram (`docs/figures/stage1_pipeline.png`) from
`slides/stage1_diagram.pptx`. Edit them there, then export each slide as PNG.

## Usage

### Stage 1 — anomaly classification (PatchCore)

```bash
conda activate defect-detection
python scripts/stage1_patchcore.py                                      # fit on 41 normals -> pick tau -> test -> figures
python scripts/stage1_patchcore.py --image data/stage1/3_inference/test_defective/C2__2030.bmp   # score one carton
```

The first run writes the shared split `splits/split_seed42.csv` and downloads the ImageNet WideResNet-50-2 weights (~130 MB).
Results go to `outputs/stage1/` (memory bank `stage1.pt`, `scores.csv`, `metrics.json`) and the figures to
`docs/figures/stage1_scores.png` and `docs/figures/stage1_heatmaps.png`. A diagram of the whole Stage-1 flow is
`docs/figures/stage1_pipeline.png`.

### Stage 1 boxes — where to look

```bash
python scripts/stage1_boxes.py              # V1 rule (default): boxes + crops for every carton Stage 1 flags
python scripts/stage1_boxes.py --rule v0    # the simple one-threshold rule, for comparison
```

Run it after `stage1_patchcore.py` (it reads the saved maps in `outputs/stage1/maps.npz`; nothing is refitted). The
per-patch box lines belong to Stage 1's tune step and come from the 10 tune normals only: regions of the smoothed map
grow from p99.9 of their patch scores, a region is kept if it holds a patch whose own (unblurred) score reaches p99.99,
and each kept region becomes one box. (The seed is checked before the blur because the percentile and τ are measured
on raw patch scores; the blur used to hide small ink dots. An extra 24 px merge step was switched off: on the tune
cartons it mostly joined separate defects.)
Outputs go to `outputs/stage1/boxes/` (`settings.json`, `boxes.csv` with box coordinates in the 2176 × 1488 aligned
carton, and `crops/<set>/` — the Stage-2 input), plus the figures `docs/figures/stage1_boxes.png` and
`docs/figures/stage1_boxes_v0_v1.png` (V0 vs V1 on two hard cartons) and `docs/figures/stage1_hysteresis.png` (seeds →
grown regions → boxes). The two box lines work like the two thresholds of the Canny edge detector (hysteresis), or
seeded region growing. About 31 ms per carton.

To look at the result by eye, `python scripts/stage1_review.py` draws the seed, grown and dropped regions and the
boxes for the 35 inference cartons in `outputs/stage1/review/`. It also writes `docs/figures/stage1_merge_tradeoff.png`.

### Stage 1 comparison — classical vs two deep-learning methods

```bash
python scripts/stage1_compare.py            # golden template, PatchCore (saved run), AnomalyDINO; ~3 min on the GPU
python scripts/stage1_compare.py --figures  # redraw docs/figures/stage1_compare_*.png only
```

Same split and rules for all three (fit on the 41 normals, τ and box lines from tune, test once, boxes vs the hand
labels). AnomalyDINO uses the DINOv2 ViT-S/14 weights in the torch hub cache, loaded with `timm` (no hub code is run).
On test all three reach carton AUROC 1.00; boxes: golden template 77 % of defects found, PatchCore + two lines 97 %,
AnomalyDINO 99 % but 3.6 false boxes per carton. Results in `outputs/stage1/compare/` and project.md.

### Labels and box evaluation

```bash
python scripts/export_for_labeling.py       # 47 aligned defect images -> data/labeling/ (22 tune, 25 test)
# draw the boxes in CVAT (2 labels: scratch, ink), export YOLO 1.1 -> data/labels/tune/ and data/labels/test/
python scripts/eval_boxes.py --set tune     # Stage-1 boxes vs the labels; add --draw to check by eye
python scripts/eval_boxes.py --set test     # once, at the end, with the settings chosen on tune
python scripts/export_stage2_package.py     # crops in tune|test / real|false folders -> outputs/stage1_crops_for_stage2.zip
```

Our labels were drawn on the raw photos, so they are first moved into the aligned carton:
`python scripts/import_labels.py groundtruth_label.zip` (the raw-photo copies stay in `data/labels/raw_frame/`; after
editing one of those, rerun it with `data/labels/raw_frame` as the source). Result on the 25 test cartons: 179 of 185
labelled defects (97 %) lie inside a Stage-1 box; 173 of the 194 crops are real; normal cartons get no boxes.

The rules for drawing boxes are in [docs/labeling_guide.md](docs/labeling_guide.md). The 20 normal cartons need no
labels (they count as "no boxes"). `eval_boxes.py` reports defects found (≥ 50 % of a label inside one box), recall
at IoU 0.3, false boxes per carton, the share of the carton sent to Stage 2, and class-agnostic mAP; results are saved
to `outputs/stage1/boxes/eval_<set>_<rule>.json`.

### Demo web app

```bash
python app/server.py          # after the first stage1_patchcore.py run; then open http://127.0.0.1:9000
```

The page walks through the same steps as the diagram: **1 Fit** (the memory bank built from the 41 normal cartons;
a button rebuilds it live in about 1.5 minutes), **2 Tune** (move τ along the tune scores and watch defects caught
versus false alarms), **3 Inspect** (pick a test carton or upload a top-view photo → original, aligned, heat-map, score
versus τ, verdict). Step 2 also lists the per-patch box lines. For a flagged carton, a **Where to look: boxes** panel shows the boxes on the aligned carton
and the crop that each box sends to Stage 2. It runs only on this computer (`127.0.0.1`); thumbnails are cached in
`outputs/app_cache/`. If the server was started before the box code was added, restart it to see the boxes.
