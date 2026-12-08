# Stage 2.2: What kind of defect is it?

Owner: Sitthipat Tuvarujichai. Part of the carton defect inspection pipeline. For the whole pipeline, see the
[top-level README](../README.md).

Every crop that holds a real defect gets one of three labels: **ink**, **scratch** or **both** (ink and scratch in
the same crop). There is no "normal" class: Stage 2 has already removed the false boxes. Neither model is trained.
Both are used zero-shot, with class descriptions written from the tune crops.

## Results (test set)

There are 173 real defect crops from the 25 test cartons (100 ink, 68 scratch, 5 both). "Both" counts as an exact
third class.

| Model | How it is used | Accuracy | Predicted counts (ink / scratch / both) |
|---|---|---|---|
| SigLIP 2 Giant (`google/siglip2-giant-opt-patch16-384`) | image–text similarity to 3 short descriptions per class | 59.0 % (102 / 173) | 166 / 2 / 5 |
| **Gemini 3.5 Flash-Lite** | one image + a fixed prompt per request, answer as JSON | **87.9 %** (152 / 173) | 79 / 87 / 7 |

SigLIP 2 calls almost every crop "ink" (macro-F1 0.27), so we chose **Gemini**. Per-image results are in
`results/<model>/results.csv`, with the wrong ones in `incorrect.csv`. The full report, including the confusion
matrix and per-class scores, is `classification_evaluation.xlsx`.

## Reproduce

Both notebooks run in **Google Colab**.

**1. Make the input `real.zip`** from the Stage-1 crop package (the test crops that hold a real defect). Run this from
the repository root after Stage 1:

```bash
python -c "import zipfile; z = zipfile.ZipFile('stage1/outputs/stage1_crops_for_stage2.zip'); o = zipfile.ZipFile('real.zip', 'w'); [o.writestr(n[len('test/'):], z.read(n)) for n in z.namelist() if n.startswith('test/real/') and not n.endswith('/')]; o.close()"
```

The true type is the end of each file name: `C2__2030_box0_ink.jpg`, `..._scratch.jpg`, `..._ink+scratch.jpg`. It is
used only to score the answers and is never sent to the model.

**2. Run a notebook in Colab.**

| Notebook | Runtime | Before *Run all* |
|---|---|---|
| [Gemini_Crop_Folder_Classification.ipynb](Gemini_Crop_Folder_Classification.ipynb) | CPU is enough | Add your key as the Colab Secret **`GEMINI_API_KEY`** and turn on *Notebook access*. The key is never written to the outputs. |
| [SigLIP2_Giant_Real_Classification.ipynb](SigLIP2_Giant_Real_Classification.ipynb) | **T4 GPU** | Nothing. The first run downloads the model (several GB). |

Upload `real.zip` to `/content/` in the Colab file panel, check `INPUT_PATH` in Cell 2, then *Run all*. The last cell
downloads a zip of the results, including `classification_evaluation.xlsx`.

Gemini sends one request every 15 s (`REQUEST_INTERVAL_SECONDS`), so the 173 crops take about 45 minutes. If you hit
the API quota (HTTP 429), wait, then rerun Cells 4–5: finished crops are not sent again. SigLIP 2 needs about 20 s of
inference on a T4 once the model has loaded.

The model, prompt, package versions and an input checksum are recorded in `results/<model>/config.json` and
`environment.json`. Gemini's answers can vary slightly from run to run.

## Files

```
stage2_2/
├── Gemini_Crop_Folder_Classification.ipynb
├── SigLIP2_Giant_Real_Classification.ipynb
└── results/
    ├── gemini/          summary.json, results.csv, incorrect.csv, classification_evaluation.xlsx,
    │                    records/ + raw_responses/ (one JSON per crop: the answer and Gemini's reason), config.json
    └── siglip2_giant/   the same for SigLIP 2 (records/ holds the three class scores per crop)
```

The results folders hold only the reports. The notebooks also copy each crop into an `ink/`, `scratch/` or `both/`
folder by prediction. Those copies are left out here because they are the same images as the Stage-1 package.
