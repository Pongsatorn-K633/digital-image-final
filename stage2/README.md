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

**Cross-validation on the tune crops.** There are 187 crops (152 real, 35 false) from the 22 tune cartons. We used
5 folds, split by carton, so crops from the same carton never fall on both sides.

| | Accuracy | Balanced accuracy | F1 (real) | Real kept | False dropped |
|---|---|---|---|---|---|
| WinCLIP+ | 85.0 % | 87.5 % | 0.901 | 127 / 152 | 32 / 35 |
| **State Classifier** (ConvNeXt-T + logistic regression) | **94.7 %** | **94.5 %** | **0.966** | 144 / 152 | 33 / 35 |

**The final model on the Stage-1 test crops** (from 25 test cartons, used once): **173 / 173 real crops kept** and
**10 / 21 false boxes dropped**.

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

Score the Stage-1 test crops with the saved model. First unzip `stage1/outputs/stage1_crops_for_stage2.zip` (made by
Stage 1), then:

```bash
python -m defect_clf predict <unzipped>/test/real  --model ../outputs/model.joblib --out preds_real.csv
python -m defect_clf predict <unzipped>/test/false --model ../outputs/model.joblib --out preds_false.csv
```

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
├── winclip/
│   ├── winclip_crop_screener.py          WinCLIP+ crop screener (baseline)
│   └── winclip_crop_screener_summary.html
└── state_classifier/
    ├── crop_image/                        187 labelled crops from the 22 tune cartons
    ├── csv_raw/                           labels (actual) + WinCLIP+ scores, one CSV per carton
    ├── defect_classifier/
    │   ├── src/defect_clf/                the classifier (python -m defect_clf train | eval | predict)
    │   ├── outputs/                       saved model, cross-validation report, test predictions
    │   ├── outputs_balanced/              the same with --balance
    │   └── requirements.txt
    ├── plots/                             WinCLIP+ score plots
    ├── summary_report.html                analysis of the WinCLIP+ scores
    └── visualize_scores.py
```

`defect_classifier/src/defect_clf/README.html` is the full guide to the classifier code (modules, every option,
how leakage is avoided).
