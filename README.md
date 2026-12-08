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

| Stage | Folder | Question | Method | Owner |
|---|---|---|---|---|
| 1 | [stage1/](stage1/) | Is the carton normal? Where to look? | PatchCore + heat-map → boxes (two thresholds, as in Canny, with region growing) | Pongsatorn Kanjanasantisak |
| 2 | [stage2/](stage2/) | Is the box a real defect? | WinCLIP+ vs State Classifier | Member 2 |
| 2.2 | [stage2_2/](stage2_2/) | What kind of defect? | SigLIP 2 vs Gemini | Sitthipat Tuvarujichai |

### How the stages connect

Stage 1 writes one crop per box and sorts them into a package for the later stages:
`stage1/outputs/stage1_crops_for_stage2.zip` (made by `stage1/scripts/export_stage2_package.py`). Inside, the crops
are split into `tune/` and `test/` (the same split as Stage 1), then into `real/` or `false/` by the hand labels. The
defect type is in the file name. Stage 2 learns real vs false from the tune crops and is scored on the test crops.
Stage 2.2 types the real crops.

## Results (test set)

| Stage | Result |
|---|---|
| 1 | carton AUROC 1.00 (0 / 10 normal cartons flagged); 179 / 185 labelled defects found inside a box (97 %); 0.84 false boxes per defective carton |
| 2 | *to be added with the Stage 2 code* |
| 2.2 | *to be added with the Stage 2.2 code* |

Each folder's README has the details and the commands to reproduce its numbers.

## Run it

Each stage is a separate project with its own README and environment. Open the folder and follow its README:

- **Stage 1:** [stage1/README.md](stage1/README.md): conda environment, data layout, the five commands that
  reproduce the results, and a demo web app (`python app/server.py` → http://127.0.0.1:9000).
- **Stage 2:** [stage2/README.md](stage2/README.md)
- **Stage 2.2:** [stage2_2/README.md](stage2_2/README.md)

## Data

The carton photos are private and are not in this repository. Ask the team for them:

- **Stage 1** needs the raw photos (`SKU1/`, ~1.6 GB). See [stage1/README.md](stage1/README.md).
- **Stages 2 and 2.2** need only the crop package from Stage 1. Run Stage 1 to make it, or ask the team for the zip.

The hand-drawn defect labels (scratch, ink) are in the repository: `stage1/data/labels/`.

## Repository layout

```
.
├── README.md        this file: the whole pipeline
├── stage1/          Stage 1: PatchCore + boxes, labels, demo app
├── stage2/          Stage 2: real or false box
└── stage2_2/        Stage 2.2: defect type
```

No data, outputs, model weights or API keys are committed. A stage that calls an online model reads its key from an
environment variable.
