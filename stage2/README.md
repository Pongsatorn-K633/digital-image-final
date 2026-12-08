# Stage 2: Is this box a real defect?

Owner: Kukkong Kaewkorakot. Part of the carton defect inspection pipeline. For the whole pipeline, see the
[top-level README](../README.md).

Stage 1 boxes everything that looks unusual, so some boxes hold no defect (false boxes). Stage 2 looks at each crop
and keeps it (**real defect**, label 1) or drops it (**false box**, label 0).

## Two methods

| Folder | Method | How it decides |
|---|---|---|
| [winclip/](winclip/) | **WinCLIP+** (baseline, no training) | CLIP compares the crop with "normal / damaged carton" text prompts (zero-shot) and with windows cut from 2–3 normal photos (few-shot). Score = 0.4 · text + 0.6 · visual. |
| [state_classifier/](state_classifier/) | **State Classifier** (ours) | A frozen ImageNet **ConvNeXt-T** turns each crop into a feature vector. A logistic-regression head, trained on our labelled crops, says real or false. |

## Results

**Test set (used once): 214 crops.** These are 176 real + 18 false boxes from the Stage-1 test cartons
([test_crops/](test_crops/)) and 20 normal crops: random crops of defect-free carton areas, a check that
Stage 2 does not flag plain cardboard. A crop is *kept* when the method calls it a real defect.

| Method | Real kept (recall) | Negatives removed | Precision | F1 |
|---|---|---|---|---|
| Keep every box (baseline) | 176 / 176 (100 %) | 0 / 38 (0 %) | 0.82 | 0.90 |
| WinCLIP+ (threshold 0.919, oracle) | 153 / 176 (86.9 %) | 33 / 38 (87 %) | 0.97 | 0.92 |
| **State Classifier** (ConvNeXt-T) | **176 / 176 (100 %)** | 13 / 38 (34 %) | 0.88 | **0.93** |

We rank by recall first: a real defect that is wrongly dropped is a missed defect. The State Classifier loses none,
so it is our choice. WinCLIP+ removes more negatives, but its threshold was picked with the test labels (oracle), so
its row is optimistic. (The exact oracle value is 0.918; at 0.919 it keeps 152 real crops.) Where they differ: the
State Classifier calls 17 of the 20 normal crops and 8 of the 18 false boxes defects; WinCLIP+ does so for 1 and 4.

`test_crops/` is the Stage-1 test package as it was when Stage 2 was tested. Stage 1 later rebuilt its package
(`stage1/outputs/stage1_crops_for_stage2.zip`), and 3 crops moved from real to false (`C2__2042_box9`,
`C2__2045_box5`, `C2__2047_box7`), so the package now holds 173 real + 21 false. The State Classifier calls all 3
defects either way. On the current package it keeps 173 / 173 real and drops 10 / 21 false
(`outputs/preds_real.csv`, `preds_false.csv`).

**Cross-validation on the tune crops.** There are 187 crops (152 real, 35 false) from the 22 tune cartons. We used
5 folds, split by carton, so crops from the same carton never fall on both sides.

| | Accuracy | Balanced accuracy | F1 (real) | Real kept | False dropped |
|---|---|---|---|---|---|
| WinCLIP+ | 85.0 % | 87.5 % | 0.901 | 127 / 152 | 32 / 35 |
| **State Classifier** (ConvNeXt-T + logistic regression) | **94.7 %** | **94.5 %** | **0.966** | 144 / 152 | 33 / 35 |

## Setup

Stage 2 runs in the Stage 1 conda environment (`defect-detection`, see [../stage1/README.md](../stage1/README.md)),
which already has torch, timm, scikit-learn, pandas and joblib. On a fresh machine you can also run
`pip install -r state_classifier/defect_classifier/requirements.txt`. The WinCLIP+ script also needs
`pip install open_clip_torch`.

The first run downloads the ConvNeXt-T weights (Hugging Face, through timm). The image features are then cached in
`defect_classifier/outputs/feature_cache/` (git-ignored), so later runs take seconds.

## Reproduce

### State Classifier

The labelled crops are in the repository: `state_classifier/crop_image/<carton>/defect_NNN.png`. Their labels are in
`state_classifier/csv_raw/pipeline_summary_<carton>.winclip.csv` (column `actual`: 1 = real defect, 0 = false; the
other columns are the WinCLIP+ scores).

```bash
conda activate defect-detection
cd stage2/state_classifier/defect_classifier/src
python -m defect_clf eval                    # 5-fold cross-validation report (the table above); writes nothing
python -m defect_clf train                   # cross-validation + final fit -> ../outputs/model.joblib, cv_report.json
python -m defect_clf train --balance --out-dir ../outputs_balanced   # variant: rotate/flip extra false crops
```

**The test table.** Score the test crops with the saved model, then print the table (from the repository root):

```bash
cd stage2/state_classifier/defect_classifier/src
python -m defect_clf predict ../../../test_crops/real  --model ../outputs/model.joblib --out ../outputs/test_real.csv
python -m defect_clf predict ../../../test_crops/false --model ../outputs/model.joblib --out ../outputs/test_false.csv
cd ../../../..
python stage2/score_test.py       # the table above, from the saved predictions
```

The saved predictions are already in `outputs/`, so `score_test.py` also runs on its own. The 20 normal crops are only
random crops of defect-free areas, so their images are not in the repository. Their State Classifier predictions are saved in `outputs/preds_normal_crop.csv`, and their WinCLIP+
scores, with those of all 214 crops, in `outputs/preds_winclip.csv`.

A newer scikit-learn may warn that the model was saved with version 1.9.1. The predictions are the same.

`python state_classifier/visualize_scores.py` redraws `state_classifier/plots/scores_overview.png`: the WinCLIP+
scores against the labels. The written analysis is in `state_classifier/summary_report.html`.

### WinCLIP+ baseline

```bash
cd stage2/winclip
python winclip_crop_screener.py --ref-dir <folder with 2-3 normal carton BMPs from SKU1> \
    --crop-dir ../state_classifier/crop_image --output-csv screen.csv --object-name "cardboard carton"
```

Its scores are already saved in `state_classifier/csv_raw/` (with the hand label `actual` added), and the State
Classifier reports this baseline next to its own results. `winclip/winclip_crop_screener_summary.html` explains the
method and every option.

## Files

```
stage2/
├── score_test.py                          prints the test table from the saved predictions
├── test_crops/                            the test set: real/ (176) and false/ (18) crops from the Stage-1 test cartons
├── winclip/
│   ├── winclip_crop_screener.py          WinCLIP+ crop screener (baseline)
│   └── winclip_crop_screener_summary.html
└── state_classifier/
    ├── crop_image/                        187 labelled crops from the 22 tune cartons
    ├── csv_raw/                           labels (actual) + WinCLIP+ scores, one CSV per carton
    ├── defect_classifier/
    │   ├── src/defect_clf/                the classifier (python -m defect_clf train | eval | predict)
    │   ├── outputs/                       saved model, cross-validation report, test predictions (test_*.csv, preds_*.csv)
    │   ├── outputs_balanced/              the same with --balance
    │   └── requirements.txt
    ├── plots/                             WinCLIP+ score plots
    ├── summary_report.html                analysis of the WinCLIP+ scores
    └── visualize_scores.py
```

`defect_classifier/src/defect_clf/README.html` is the full guide to the classifier code (modules, every option,
how leakage is avoided).
