# Carton Defect Inspection

Final project for **2110651 Digital Image Processing** (2026/1). A three-stage pipeline that separates defective
cartons from normal ones, finds where each defect is, and tells what kind of defect it is (SKU1 cartons, top camera).
The slides are handed in separately on MyCourseVille.

## Pipeline

```
carton photo
   │
   ▼
Stage 1   stage1/     Is this carton normal? If not, where should we look?
   │                  normal → done (OK)      anomaly → boxes + one crop per box
   ▼
Stage 2   stage2/     Is each box a real defect?
   │                  false box → dropped     real → kept
   ▼
Stage 2.2 stage2_2/   What kind of defect is it?   → ink, scratch or both
```

| Stage | Folder | Question | Methods compared (**chosen**) | Owner |
|---|---|---|---|---|
| 1 | [stage1/](stage1/) | Is the carton normal? Where to look? | golden template, **PatchCore**, AnomalyDINO; boxes from the heat-map with two thresholds (as in Canny) and region growing | Pongsatorn Kanjanasantisak |
| 2 | [stage2/](stage2/) | Is the box a real defect? | WinCLIP+, **State Classifier** (frozen ConvNeXt-T + logistic regression) | Kukkong Kaewkorakot |
| 2.2 | [stage2_2/](stage2_2/) | What kind of defect? | SigLIP 2 Giant, **Gemini 3.5 Flash-Lite** (both zero-shot) | Sitthipat Tuvarujichai |

## Results

All test numbers come from the same 35 test cartons (10 normal + 25 defective), held out from the start and used once.

| Stage | Data | Result |
|---|---|---|
| 1 | 35 test cartons | carton AUROC **1.00** (0 / 10 normal cartons flagged); **179 / 185** labelled defects inside a box (97 %); 0.84 false boxes per defective carton |
| 2 | 214 test crops: 176 real + 18 false from the Stage-1 test cartons + 20 random normal (defect-free) crops | State Classifier: **176 / 176** real kept (recall 100 %), 13 / 38 negatives removed, F1 **0.93**. WinCLIP+ (oracle threshold): 153 / 176 kept, 33 / 38 removed, F1 0.92 |
| 2.2 | 173 real test crops (100 ink, 68 scratch, 5 both) | Gemini **87.9 %** (152 / 173); SigLIP 2: 59.0 % |

Caveat for Stage 1: all normal photos come from one capture session and all defect photos from another, so part of
the perfect carton score may come from the session, not the defect.

## How the stages connect

Stage 1 cuts one crop per box and packs them for the later stages as `stage1/outputs/stage1_crops_for_stage2.zip`
(made by `stage1/scripts/export_stage2_package.py`). Inside, the crops are split into `tune/` and `test/` (the same
carton split as Stage 1), then into `real/` or `false/` by the hand labels. The defect type is the end of the file
name, e.g. `C2__2030_box0_ink.jpg`.

- **Stage 2** learns real vs false from its own 187 labelled crops of the tune cartons (included in `stage2/`). It is
  tested on the Stage-1 test crops: `stage2/test_crops/` keeps the package as it was when Stage 2 was tested (176 real
  + 18 false; the current package has 173 + 21 after 3 crops were relabelled).
  Cross-validation on the tune crops: accuracy 94.7 %, F1 0.966.
- **Stage 2.2** types the package's `test/real` crops (zipped as `real.zip`).

## How to use and reproduce

### 0. Get the code and the data

```bash
git clone https://github.com/Pongsatorn-K633/digital-image-final.git
cd digital-image-final
```

The carton photos are private and are not in this repository. Ask the team for the `SKU1/` folder (~1.6 GB) and put
it at `stage1/SKU1/`. Everything else is in the repository: the hand labels (`stage1/data/labels/`) and Stage 2's
labelled crops (`stage2/state_classifier/`).

### 1. Stage 1: anomaly + boxes (local, NVIDIA GPU recommended)

Full details: [stage1/README.md](stage1/README.md).

```bash
conda env create -f stage1/environment.yml      # once: the "defect-detection" environment
conda activate defect-detection
cd stage1
python scripts/stage1_patchcore.py              # fit on 41 normals, pick tau on tune, test once
python scripts/stage1_boxes.py                  # boxes + crops for every flagged carton
python scripts/eval_boxes.py --set test         # boxes vs the hand labels -> 179 / 185 found
python scripts/stage1_compare.py                # golden template vs PatchCore vs AnomalyDINO (needs the DINOv2 weights)
python scripts/export_stage2_package.py         # -> outputs/stage1_crops_for_stage2.zip, the input of Stages 2 and 2.2
cd ..
```

**Demo web app:** `cd stage1`, then `python app/server.py`, then open http://127.0.0.1:9000. It walks through fit →
tune → inspect, and draws the boxes, the hand labels and the crops sent to Stage 2.

### 2. Stage 2: real or false box (local, same environment)

Full details: [stage2/README.md](stage2/README.md).

```bash
cd stage2/state_classifier/defect_classifier/src
python -m defect_clf eval                       # 5-fold cross-validation on the 187 tune crops -> 94.7 %
python -m defect_clf train                      # refit + save ../outputs/model.joblib
python -m defect_clf predict ../../../test_crops/real  --model ../outputs/model.joblib --out ../outputs/test_real.csv
python -m defect_clf predict ../../../test_crops/false --model ../outputs/model.joblib --out ../outputs/test_false.csv
cd ../../../..
python stage2/score_test.py                     # the test table: 176 / 176 real kept, F1 0.93
```

### 3. Stage 2.2: defect type (Google Colab)

Full details: [stage2_2/README.md](stage2_2/README.md).

1. Make `real.zip` from the package's `test/real` folder (a one-line command in the Stage 2.2 README).
2. Open a notebook in Colab: `Gemini_Crop_Folder_Classification.ipynb` (set the Colab Secret `GEMINI_API_KEY`), or
   `SigLIP2_Giant_Real_Classification.ipynb` (T4 GPU).
3. Upload `real.zip`, then *Run all*. The last cell downloads `classification_evaluation.xlsx`.

You can skip a stage and only read its results: each folder holds its saved outputs (Stage 1 in `docs/figures/`,
Stage 2 in `defect_classifier/outputs/`, Stage 2.2 in `results/`).

## Repository layout

```
.
├── README.md        this file: the whole pipeline
├── stage1/          Stage 1: PatchCore + boxes, hand labels, demo web app, write-up (project.md)
├── stage2/          Stage 2: WinCLIP+ and the State Classifier, labelled crops, saved model + results
└── stage2_2/        Stage 2.2: Gemini and SigLIP 2 notebooks + their results
```

No raw photos, pretrained weights or API keys are committed: the backbones download themselves on the first run,
and the Gemini notebook reads its key from Colab Secrets. Only Stage 2's small trained head (`model.joblib`, 23 KB) is
included.
