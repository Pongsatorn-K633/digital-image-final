# Carton Defect Inspection — Project Overview

**Course:** 2110651 Digital Image Processing — Final Project (group of 3)
**Status (pipeline v2, agreed by the team on 2026-12-03):**
- Stage 1 (PatchCore, including the boxes from its heat-map) runs end to end, with a local web app (`python app/server.py`).
- The ground-truth labels (boxes + 2 classes) are being drawn in CVAT.
- Stage 2 (strict box check) and Stage 2.2 (defect type) are still to come.

---

## 1. The project in one paragraph

A camera above a conveyor photographs each carton from the top (2448 × 2048 px). The system answers four questions about every carton:

1. **Is something wrong?** → *Stage 1: anomaly classification* (normal vs. abnormal, one score per carton)
2. **Where should we look?** → *also Stage 1: boxes from the same heat-map* (recall first: extra boxes are fine)
3. **Is each box a real defect?** → *Stage 2: strict box check* (removes the extra boxes)
4. **What is it?** → *Stage 2.2: defect type* of each kept box (**scratch** or **ink**)

The output is a **report** per carton: OK / defective, with each defect's box and type.

The stages form a **cascade**. A cheap model looks at every carton; the more expensive models run only on suspicious cartons, and only on the suspicious regions inside them. That mirrors a real factory line, where most cartons are fine.

No stage trains a detector. The boxes come from the Stage-1 heat-map, so we never need hundreds of box labels for training. The 47 labelled images are used only to **tune and test**.

| Normal (C2__101) | Defect (C2__1780) | Test (C2__2030) |
|---|---|---|
| ![](docs/figures/sample_normal.jpg) | ![](docs/figures/sample_defect.jpg) | ![](docs/figures/sample_test.jpg) |

---

## 2. The data (`SKU1/`)

| Folder | Images | Label we have | Used for |
|---|---|---|---|
| `Cam2 Normal` | 61 | normal | Stage 1 memory bank (41) + tuning (10) + test (10) |
| `Cam2 Defect` | 22 | defective; boxes + types drawn by us | tuning every stage (τ, box rule, box check, type prompt) |
| `Cam2 Test` | 25 | defective (confirmed); boxes + types drawn by us | final test, scored once |

**Source:** a private dataset (SKU1), not public, so there is no dataset reference to cite. Criterion 1 only asks us to state where the data comes from (and cite it if public).

All images are 24-bit BMP, 2448 × 2048 px, about 15 MB each (1.6 GB in total). `SKU1/` is git-ignored.

### What we found by looking at the data

| # | Finding | Evidence | What we do about it |
|---|---|---|---|
| 1 | **All 25 test images are defective** (confirmed by the team). | Visual check of every test image (each has ink marks, tears or dents), then confirmed. | With no normal images, false alarms and AUROC can't be measured. We add **10 held-out normal images** to the test set. |
| 2 | **"Normal" ≠ "perfect".** | Normal boxes have tape wrinkles, a brown smudge on the tape, and slightly different tape positions. | Stage 1 must learn this variation, so we train only on real normal images and never "clean" them. |
| 3 | **Capture-session bias.** | Normal boxes tilt **+0.9°** on average; Defect and Test boxes tilt **−0.9°**. Defect-folder boxes also sit about 65 px lower in the frame. | A model could learn "tilt/position = defect". **Alignment removes this shortcut.** |
| 4 | **Uneven lighting.** | Brightness drops about 40% from the centre to the edges (min/max ratio 0.60). | **Flat-field correction** brings the ratio up to 0.86 (brightness std 23 → 5.3). |
| 5 | **Defects are small.** | A scratch is about 5–10 px wide in a 2448 px image. | Resizing to 256 × 256 (a common default) shrinks it below 1 px. We work at high resolution (1088 × 744 for the model, 2176 × 1488 for boxes and crops). |
| 6 | **No location or type labels were given.** | Only folder names are given. | We draw them ourselves on the 47 defect images (CVAT, 2 classes, `docs/labeling_guide.md`). They are used to tune and test, not to train a detector. |

### Label classes (2)

Five kinds of damage appear in the data. They look alike at the box level, so we group them into **two classes**:

| | **scratch** (class 0): any damage to the cardboard | | | | **ink** (class 1) | *Not a defect* |
|---|---|---|---|---|---|---|
| | Scratch (thin line) | Peel / scuff | Tear / slit | Dent / crush (+ stains) | Ink / marker mark | Normal tape variation |
| | ![](docs/figures/type_scratch.jpg) | ![](docs/figures/type_peel_scuff.jpg) | ![](docs/figures/type_tear_slit.jpg) | ![](docs/figures/type_dent_crush.jpg) | ![](docs/figures/type_ink_mark.jpg) | ![](docs/figures/normal_tape_variation.jpg) |
| | thin dark line | top paper torn off, grey layer showing | cut/slit with frayed fibres | creased or crushed board; dark or whitish stains | black marker lines, dots, smudges | wrinkles + brown smudge on tape |

Tie-breaker: a solid black marker/pen mark is **ink**; anything else is **scratch**. Each ink dot gets its own box (e.g. the dots on C2__1782).

### File format

- Keep the original BMPs untouched. The preprocessing step writes **PNG** (lossless, about 6.4 MB per image instead of 15 MB).
- Use **JPG q95** (about 1.2 MB) only for the labelling tool (`data/labeling/`), the crops and API uploads.
- JPEG artefacts could look like "anomalies" to Stage 1, so we never fit Stage 1 on JPG.

---

## 3. The pipeline (v2)

![Inference pipeline](docs/figures/pipeline_inference.png)

*All images in the diagram are real data. The editable source is `slides/pipeline_diagrams.pptx`.*

**How v2 differs from the original diagram, and why:**

1. **A preprocessing block was added.** It is shared by all stages and is also a grading criterion (≥ 2 preprocessing methods).
2. **Stage 1 is tuned for high recall.** A carton that Stage 1 misses never reaches the later stages, so τ catches 100% of the tuning defects.
3. **No trained detector (YOLO dropped).** Stage 1 turns the heat-map it already computes into boxes. A detector would need hundreds of labelled boxes for training. We have 47 images, and we need them for tuning and testing.
4. **The boxes are part of Stage 1, not a stage of their own.** They use no extra model: Stage 1's tune step sets two kinds of threshold, per carton (τ: normal or anomaly) and per patch (the two box lines), and its inference step uses both.
5. **Recall first, then strict.** Stage 1 boxes everything unusual, so it also boxes some normal regions (print edges, tape seams). Stage 2 is the strict filter that removes them.
6. **Stage 2 can clear a carton.** If Stage 2 rejects every box, the carton counts as **OK** (Negative).
7. **Stage 2.2 runs per box, not per image.** Each image can have 10 or more defects of both classes.
8. **The Positive count comes after Stage 2.** Stage 2.2 only adds the type; it doesn't change the count.

---

## 4. Models for each stage (and their size)

| Stage | Job | Main model | Size | Comparison models (for the experiments) |
|---|---|---|---|---|
| **1 — Anomaly classification** (Small) | normal vs. abnormal, on every carton | **PatchCore** with a frozen ImageNet WideResNet-50-2 backbone | 68.9 M backbone params, **0 trained params**; memory bank 51,856 × 1024 vectors | Classical: *golden-template z-score* · DL #2: **AnomalyDINO** (frozen DINOv2 ViT-S/14, 21 M, training-free) |
| ↳ **1 — Boxes** (part of Stage 1, no extra model) | where to look, on flagged cartons | **Heat-map → two-level threshold (region growing)** (rule V1, `src/boxes.py`) | 0 params; 31 ms per carton | V0: one threshold at the highest normal patch · V1 + full-resolution golden-template tightening |
| **2 — Strict box check** (Medium) | is each box crop a real defect? | **WinCLIP** (frozen CLIP, zero-/few-shot); crops it is unsure about go to a **frontier VLM API** (fallback) | CLIP ViT-B/16+, 0 trained params / API | Accept all boxes (no check) · WinCLIP alone · WinCLIP + API fallback |
| **2.2 — Defect type** (Large) | scratch or ink, per kept box | **Vision-language model, zero-/few-shot**: open-weight **Qwen3-VL-8B** (4-bit fits our 8 GB RTX 4070) or an API model | ~8 B (local) / API | **CLIP** zero-shot · **ResNet-18** trained on the tune crops (11.7 M) |

**Why these choices**

- **PatchCore (Stage 1).** It needs only normal images, and we have 61. It needs no gradient training: it stores features of normal patches and flags any patch that is far from all of them. It is one of the strongest methods on the standard MVTec AD benchmark. It also produces an **anomaly heat-map**, which Stage 1 turns into boxes for free.
- **AnomalyDINO (Stage 1 comparison, WACV 2025).** It runs the same nearest-neighbour idea as PatchCore, but on DINOv2 features (a 2023 self-supervised foundation model) instead of an ImageNet CNN. The experiment asks a clean question: *do newer foundation-model features beat CNN features on cartons?* It needs no training, and its backbone is 3× smaller (21 M).
- **Golden template (Stage 1 classical baseline).** After alignment every carton sits in the same place, so we average the 41 fit normals into a mean image and a standard-deviation image. Any pixel far from the mean (high z-score) counts as suspicious. It is simple and explainable.
- **Heat-map boxes (inside Stage 1).** No labels and no training. Both box lines come from the tune normals, in the same tune step that sets τ (§4, "Stage 1 boxes" below). The rule is tuned for recall, because a defect without a box is lost for good, while an extra box only costs Stage 2 one more check.
- **WinCLIP (Stage 2).** It compares each crop with text prompts ("flawless cardboard" vs. "scratched / marked cardboard") and, in its few-shot mode, with normal reference images. Because every carton is aligned, the references can be **crops from the same position on the 41 fit normals**, so print and tape at that spot look normal to it. It needs no training. Only the crops it is unsure about go to the API, which keeps the cost low. 2025 successors (AdaptCLIP, AA-CLIP, UniVAD) can replace it if time allows (§8).
- **VLM (Stage 2.2).** With 2 classes and a few hundred boxes, a pretrained vision-language model can name the type from a short text definition plus one example image per class. Comparing it with CLIP and a small CNN trained on the tune crops gives the "Deep Learning vs. Zero-shot" comparison the rubric asks for.
- **API cost (if we use one).** One crop is roughly 1 k input tokens plus about 100 output tokens. At Claude Opus 5.5 prices ($4 / $20 per million tokens) that is under $0.01 per crop. All 391 Stage-1 boxes on the 47 defect cartons would cost about $2–4.

### Stage 1 (PatchCore) — what happens inside

```
aligned image 1088×744 (half resolution of the 2176×1488 aligned carton)
  → WideResNet-50-2 (frozen, ImageNet)
      block 2: 512 ch × 136×93   (stride 8; torchvision calls it layer2)
      block 3: 1024 ch × 68×47   (stride 16; layer3) → upsample to 136×93
  → 3×3 average pooling (adds local context) → concat 1536 ch → project to 1024 ch
  → 12,648 patch vectors per image
TRAIN:  41 normal images → ~0.5 M vectors → greedy coreset (keep 10%) = memory bank
TEST:   each patch → distance to nearest memory-bank vector = patch anomaly score
        anomaly map (136×93, upsampled) → image score = max over the map
        image score > τ  → "abnormal" → boxes from the same map (see "Stage 1 boxes" below)
```

Design choices to tune: backbone (WRN-50-2 vs ResNet-18), feature layers (2+3), coreset ratio (1–10%), input resolution (256 vs 1088 × 744), and the threshold τ.

### Stage 1 demo: first results (PatchCore, default settings)

![Stage 1 pipeline](docs/figures/stage1_pipeline.png)

*Editable source: `slides/stage1_diagram.pptx`. Run the demo with `python scripts/stage1_patchcore.py` (see README).*

| Step | Data | Folder (`data/stage1/`) | Amount |
|---|---|---|---|
| ① Fit (unsupervised) | `Cam2 Normal`, fit split | `1_fit/normal` | 41 normal images → 518,568 patch vectors → memory bank of 51,856 × 1024 (212 MB) |
| ② Tune τ + box lines | tune normals + all of `Cam2 Defect` | `2_tune/normal`, `2_tune/defect` | τ: 10 normal + 22 defect · box lines: the 10 normals' patches |
| Test (once) | held-out normals + `Cam2 Test` | `3_inference/heldout_normal`, `3_inference/test_defective` | 10 normal + 25 defective (all 25 confirmed defective) |

The step folders hold hard links to `SKU1/` (no extra disk space), built from the split CSV by `python scripts/make_stage1_folders.py` or automatically on the first run.

| Set | AUROC | Defects caught | False alarms |
|---|---|---|---|
| Tune (10 N + 22 D) | 1.000 | 22 / 22 | 0 / 10 |
| Test (10 N + 25 T) | 1.000 | 25 / 25 | 0 / 10 |

τ = 1.77, the middle of the gap between the highest normal score (1.60) and the lowest defect score (1.94). Fitting takes 81 s on the RTX 4070 laptop GPU. Inference takes 0.28 s per carton for the model, plus 0.11 s of preprocessing (alignment + flat-field).

**Demo web app.** Run `python app/server.py`, then open http://127.0.0.1:9000. One page walks through the same three steps:
1. the memory bank: load the saved one or rebuild it live;
2. a slider that moves τ over the tuning scores and counts defects caught and false alarms, with the per-patch box lines listed below it;
3. inspect a test carton or an uploaded photo: original → aligned → heat-map → score vs. τ → verdict, then the **boxes and crops** for a flagged carton.

It runs only on this computer.

![Stage 1 scores](docs/figures/stage1_scores.png)

![Stage 1 heat-maps](docs/figures/stage1_heatmaps.png)

**How to read these results**

- **The score comes from the defects.** The red spots sit on real defects (ink marks, scratches, the stain on C2__2054), and normal cartons stay grey.
- **Session bias is small but not fully ruled out.**
  - All normal images come from one capture session; all defect and test images come from the other.
  - A typical patch on a second-session carton scores about 0.09 higher (0.70 vs. 0.61).
  - That is small next to the gap the decision uses (normals ≤ 1.60, defects ≥ 1.94).
  - Separating the two effects completely would need a few normal cartons from the second session.
- **A perfect score means this data is easy for PatchCore. It doesn't mean the model is perfect.** There are only 35 test images, and most defective cartons here have several clear defects. The classical baseline, AnomalyDINO and the robustness tests (noise, blur, JPEG) will show how much margin there is.
- **The test set has now been used once,** with default settings (no tuning). From now on, change settings only based on the tune set.
- **Not done yet:** augmentation (§5.1) and the robustness tests.

### Stage 1 comparison: golden template vs PatchCore vs AnomalyDINO (2026-12-05)

`python scripts/stage1_compare.py`: same split and same rules for all three (fit on the 41 fit normals, τ and the box
lines from tune, test scored once; boxes scored against the hand labels). PatchCore's saved run is reused (no refit).

| Method | Test AUROC | Caught / false alarms | Defects in a box | Scratch / ink found | Box precision | False boxes / carton | Carton sent | Fit · score / carton |
|---|---|---|---|---|---|---|---|---|
| Golden template (classical: Lab mean ± std, 8-px cells) | 1.00 | 25/25 · 0/10 | 77 % | 42/76 · 100/109 | 75 % | 2.1 | 3 % | 1 s · 29 ms |
| PatchCore, one box line (V0) | 1.00 | 25/25 · 0/10 | 57 % | 23/76 · 83/109 | 77 % | 1.6 | 2 % | 81 s · 0.28 s |
| **PatchCore, two box lines (V1, ours)** | 1.00 | 25/25 · 0/10 | **97 %** | 72/76 · 107/109 | **89 %** | **0.8** | 7 % | 81 s · 0.28 s |
| AnomalyDINO (DINOv2 ViT-S/14, 980 × 672 → 48 × 70 tokens) | 1.00 | 25/25 · 0/10 | 99 % | 76/76 · 108/109 | 65 % | 3.6 | 13 % | 3 s · 81 ms |

- All three are perfect at carton level, so that test does not separate them (session caveat above). PatchCore has
  the smallest margin (test defects at 1.1–1.3 × τ).
- The boxes decide: the golden template misses light scratches and turns print shifts into false boxes; AnomalyDINO's
  14-px patches find nearly everything but are loose (IoU ≥ 0.3 only 31 %) and fire on tape / text print (23 false
  boxes on C2__2054). PatchCore + two lines is the best balance; one line alone finds only 57 %.
- IoU and mAP favour small tight boxes (golden, V0: mAP@0.3 0.74 / 0.70 vs 0.44 for V1); the cascade needs the defect
  inside a crop, so "found" is the main box metric.
- Figures: `docs/figures/stage1_compare_{scores,confusion,boxes,pros,cons}.png` (examples: pros C2__2048, 2031, 2052;
  cons C2__2054, 2034, 2047).

### Stage 1 boxes — where to look on a flagged carton

The boxes are the last part of Stage 1, not a separate stage. **Tune** sets two kinds of threshold: τ per carton (normal or anomaly) and two box lines per patch, SEED and GROW, both read from the 10 tune normals. **Inference** scores the carton against τ and, if it is flagged, boxes the same heat-map:

```
flagged carton (score ≥ τ): patch map 93×136
  → upsample to 1088×744, Gaussian blur σ = 4 px
  → regions above GROW = 1.14 (99.9th percentile of the tuning normals' patches: 1 in 1,000)
     kept only if they hold a patch whose own score, before the blur, reaches SEED = 1.40 (99.99th percentile: 1 in 10,000)
  → one box per kept region, ×2 to the 2176×1488 aligned carton, score = highest patch score inside
  → at least one box per flagged carton (around its highest patch)
```

- **Why two lines.** One threshold at the highest normal patch (1.60, rule V0, the baseline) missed weak defects (the C2__2030 scratch, most of the C2__2054 stains) and broke long scratches into pieces. With two levels, a weak stretch still joins the box when it touches a strong spot, and isolated weak noise is dropped. V1 was designed after looking at these V0 failures; its lines still come only from the tune normals.
- **Why 1 in 10,000 and 1 in 1,000 (fixed defaults, not tuned).** The numbers come from counting patches:
  - The 1088 × 744 input becomes a 93 × 136 grid (layer 2, stride 8), so a carton has 12,648 ≈ 10,000 patches.
  - The memory bank keeps 10% of the 41 fit normals' 518,568 patches (51,856). A patch's score is its distance to the nearest bank patch.
  - The 10 tune normals are not in the bank, so their 126,480 patch scores show how high a normal patch can go.
  - **SEED, 1 in 10,000:** about one patch per normal carton reaches it. In practice only 13 did, on 2 of the 10 cartons, so reaching it is strong evidence of a defect.
  - **GROW, 1 in 1,000:** reached by about 13 patches per normal carton (127 in total, scattered over 8 cartons). That is too common to trust alone, but next to a seed it traces the whole defect.
  - **The percentiles are rarities, not raw scores.** If the backbone or the memory bank changes, the score values are simply re-read.
  - **They are tied to the patch count.** A full-size input (186 × 272 = 50,592 patches) would need a seed of about 1 in 50,000.
  - **SEED 1.40 < τ 1.77,** so every flagged carton holds a seed and gets at least one box (all 47 do). τ is compared with the highest raw patch score, so this holds by construction.
  - **The seed is checked on the raw patch scores, before the blur (since 2026-12-04).** Both lines are percentiles of raw patch scores, so the test uses the same numbers. The blur is only for the region's shape. Before, the seed was checked on the blurred map, and the blur lowers the peak of a small defect (one patch wide) far more than that of a wide one, so small defects faced a stricter line than 1 in 10,000.
    - Tune evidence: the raw-score seed keeps 17 more tune regions (218 → 235 boxes). By eye, about 12 are real: about 10 tiny ink dots (C2__1779, 1781, 1786, 1787), a crease and a scuff (C2__1789). The other 5 are tape print or glare, which Stage 2 must reject.
    - Honest note: the change was prompted by a test image (C2__2031: a thin ink mark on the carton edge, raw patch 1.41, blurred 1.36, seed 1.40, so it was dropped). The decision rests on the principle above and the tune check. On test it adds 8 boxes (186 → 194): 2 real (the C2__2031 mark, a faint scratch on C2__2034) and 6 tape print or the dark carton edge (C2__2033).
  - **Limitation:** these are round numbers chosen by this reasoning, not searched. A grid search on labelled tune boxes could pick better values. Deck slide 15 (slide 14 shows the same rule along one line of C2__2030: `docs/figures/stage1_profile.png`).
- **Classic image processing (course methods).** The two lines are the **hysteresis step of the Canny edge detector** (Canny 1986), applied to the anomaly map instead of the image gradient: SEED = Canny's high threshold, GROW = its low threshold, 8-connected. Seen another way, it is **seeded region growing** (Adams & Bischof 1994): start at the seed patches and add neighbours while they stay ≥ GROW. The Gaussian blur before it and the connected-component labelling are course methods too; Canny's non-maximum suppression is skipped because we want defect areas, not 1-px edges. One difference: Canny's thresholds are set by hand (high ≈ 2–3 × low), ours are percentiles of normal patches. On C2__2030, 13 regions pass GROW, the 7 that hold a seed are kept as 7 boxes (one of them a tape-print spot whose best patch is 1.402, just over the seed), and growing doubles the kept area (19.7 k → 39.0 k px).
- **Costs of V1:**
  - **It can merge two nearby defects into one box.** The heat-map is coarse (one score per 8 px of the 1088-px input, then blurred), so two close defects can touch above GROW and grow into one region. Stage 1 has no classes, so the box may hold an ink mark and a scratch together. In this data, ink marks are often drawn right next to the damage.
    - Test (checked by eye): in 3 boxes the join is right: one long ink line whose seed broke into pieces (C2__2045, 2046, 2048). In 2 of the 194 boxes it is wrong: C2__2030 box 5 (an ink line and a scratch) and C2__2032 box 4 (a dent and an ink mark). So about 1% of the test boxes hold two defects.
    - Tune: growing joined 18 boxes (5 right, 11 wrong, 2 unclear); the 17 regions added by the raw-score seed join no two defects. Until 2026-12-04 a second step also joined kept regions closer than 24 px (dilation). On tune it joined 7 more boxes (on C2__1783, 1785, 1786, 1787, 1789), 6 of them wrongly. Growing alone already keeps a long line whole, so the 24 px step was switched off (`merge_px = 0`, fair: decided on tune). Figure: `docs/figures/stage1_merge_tradeoff.png` (deck slide 16).
    - Effect on the scores: "found" still counts both defects. Only IoU and mAP drop for these boxes.
    - Stage 2.2 must accept more than one type per crop (see §5.3).
    - Future fix: a marker-controlled watershed, with one marker per seed blob, would split the region where two blobs meet. But it would also split a long scratch whose seed broke into pieces; the heat-map alone can't tell these cases apart.
  - it gives more boxes on busy cartons (19 on C2__1782);
  - its boxes are looser (median long side 188 px on test).
  - more false boxes on tape print and glare: a few tape spots just reach the seed (e.g. C2__2030 box 7, 1.402). Stage 2 must reject them.
  - Stage 2 and the labels will show whether this matters.
  - Review by eye: `python scripts/stage1_review.py` draws the seed, grown and dropped regions and the boxes for the 35 inference cartons in `outputs/stage1/review/`. Use it only for looking; the lines are not changed because of the test images.
- **First numbers (no labels needed):**
  - median 7 boxes per test carton (5–11), 8 per tune carton (6–19);
  - no normal carton is flagged, so none gets boxes;
  - 31 ms per carton.
- **Run:**
  - `python scripts/stage1_boxes.py` writes `outputs/stage1/boxes/` (`boxes.csv` and one crop per box, the input of Stage 2), `docs/figures/stage1_boxes.png`, `docs/figures/stage1_boxes_v0_v1.png` and `docs/figures/stage1_hysteresis.png`;
  - `python scripts/eval_boxes.py --set tune` scores the boxes against the labels (metrics in §6).
- **Results against the hand labels (2026-12-05; box settings fixed before the labels existed, test run once):**

  | Set | Labelled defects | Inside a box ("found") | IoU ≥ 0.3 | Crops | Real / false | Share of carton sent |
  |---|---|---|---|---|---|---|
  | tune (22) | 262 (188 ink, 74 scratch) | 245 (94 %) | 65 % | 235 | 220 / 15 | 11 % |
  | **test (25)** | 185 (109 ink, 76 scratch) | **179 (97 %)**; ink 98 %, scratch 95 % | 64 % | 194 | 173 / 21 | 7 % |

  - Normal cartons: no false boxes (none is flagged).
  - Missed defects are mostly tiny ink dots. Ink boxes are loose (IoU ≥ 0.3 only 44 % on test), which the "found" rule allows: Stage 2 sees the whole crop.
  - The 21 false test crops are tape print, glare, the dark carton edge and faint scuffs, as expected for a recall-first rule.
  - 5 test crops (15 tune) hold an ink mark and a scratch together.
  - mAP@0.3 is 0.44 on test (0.57 tune); mAP@0.5 is low (0.08) because the boxes come from a coarse heat-map, not a detector.

![Stage 1 boxes](docs/figures/stage1_boxes.png)

![V0 vs V1 on the two hard cartons](docs/figures/stage1_boxes_v0_v1.png)

![Seeds, grown regions (kept / dropped) and boxes on C2__2030](docs/figures/stage1_hysteresis.png)

### Stage 1 DL #2 (AnomalyDINO) — same idea, different features

```
aligned image resized to 980×672 (a multiple of the 14-px ViT patch)
  → DINOv2 ViT-S/14 (frozen, 21 M params; local weights loaded with timm)
  → 70×48 = 3,360 patch tokens × 384-d per image (last layer)
TRAIN:  41 normal images → 137,760 patch vectors = memory bank (all kept, no coreset)
TEST:   each patch → cosine distance to the nearest memory-bank vector = anomaly map (48×70)
        image score = mean of the top 1% patch distances   → compare with τ
```

Result (above): carton AUROC 1.00 and the most defects inside a box (99 %), but a 14-px token covers about 31 px of
the 2176-px aligned carton (PatchCore: 16 px), so its boxes are loose and it fires on print. A larger input or tiles
could tighten them (not tried: tuning on test is not allowed, and the tune set would need its own run).

---

## 5. Training pipeline

![Training pipeline](docs/figures/pipeline_training.png)

Only Stage 1 is fitted, and only on normal images. Every other stage is set up from rules, prompts and a few examples, and tuned on the tune set.

### 5.0 Shared data preparation (once, by everyone)

1. **Preprocess every image:** BMP → `src/preprocess.py` → aligned, flat-fielded 2176 × 1488 carton.
   - *Carton segmentation:* HSV colour threshold (carton is yellow-brown, background is blue/dark), then morphology, largest contour and minimum-area rectangle.
   - *Alignment:* rotate by the measured tilt (−2° to +4.5° in this data) and crop to the carton.
   - *Flat-field:* divide the LAB lightness channel by a heavily blurred copy of itself.
2. **Fix the split once (seed 42) and share it as a CSV** (`splits/split_seed42.csv`):

| Split | Normal | Defect (labelled) | Used by |
|---|---|---|---|
| fit | 41 | — | Stage 1 memory bank; same-position normal crops for Stage 2 |
| tune | 10 | 22 `Cam2 Defect` | every threshold, rule and prompt (Stages 1, 2, 2.2) |
| **test** | **10 (held out)** | **25 `Cam2 Test`** | final numbers for every stage and for the full pipeline — touched once |

3. **Label the 47 defect images** with boxes and 2 classes (scratch, ink). Follow `docs/labeling_guide.md`:
   - `python scripts/export_for_labeling.py` writes the aligned images to `data/labeling/`.
   - Draw the boxes in CVAT on those aligned images, so every stage shares the coordinates.
   - Export as YOLO 1.1 into `data/labels/tune/` and `data/labels/test/`. These label files are tracked in git.
   - Done on 2026-12-05: 445 boxes on the raw photos (`groundtruth_label.zip`), plus 2 pen lines across the "PRODUCT OF" print that we added after a look at the crops (C2__1787 on 2026-12-05, C2__1786 on 2026-12-06; both tune, ink) = **447 labels**. `python scripts/import_labels.py groundtruth_label.zip` moves them into the aligned carton with the same rotation and crop as preprocessing; the raw-photo files stay in `data/labels/raw_frame/`, which is now the source (after an edit there: `python scripts/import_labels.py data/labels/raw_frame`).
   - `python scripts/export_stage2_package.py` writes `outputs/stage1_crops_for_stage2.zip` for Stages 2 and 2.2: the Stage-1 crops sorted into `tune|test / real|false` folders (type in the file name: ink, scratch, ink+scratch), one table `crops.csv` (box on the aligned carton and on the original photo), and `overview/` (the original photo with every box drawn and numbered, plus the same boxes as YOLO labels).
   - A crop counts as real only if it holds at least half of a label (or IoU ≥ 0.3). So a box over a small piece of a long labelled line stays "false" (tune: C2__1783 box 10, C2__1786 box 6), by choice, so the rule matches the "found" rule used for the box metrics.
   - Label the 22 tune images first. The 20 normal cartons need no labels.

### 5.1 Stage 1 — anomaly classification (unsupervised)

| Step | What |
|---|---|
| Input | 41 aligned normal images (no defect images in training) |
| Augmentation | brightness/contrast ± 10%, rotation ± 1°, shift ± 8 px (to imitate small alignment errors). No flips, because the printed text is never mirrored. |
| Fit | PatchCore and AnomalyDINO: build the memory banks (minutes, no back-prop) · Golden template: compute the mean/std images |
| Tune (per carton) | On tune (10 normal + 22 defect): pick τ so that recall = 100% with the lowest false-positive rate |
| Tune (per patch) | Box lines SEED and GROW = 99.99th and 99.9th percentiles of the tune normals' patch scores (1 in 10,000 / 1 in 1,000); SEED is checked on the raw patch scores, GROW on the smoothed map; no merge step (one box per kept region). **Fixed defaults, not tuned on box labels:** a carton has 93 × 136 = 12,648 ≈ 10,000 patches, so SEED is reached by about one patch per normal carton and GROW by about 13 (see "Why 1 in 10,000 and 1 in 1,000" in §5.1 and deck slide 15). The box labels are used only to score the boxes on test |
| Robustness | Add Gaussian noise (σ = 10, 20), blur and JPEG compression to the test images and report how much AUROC drops (covers the "noise addition" topic) |
| Output | `stage1.pt` (memory bank) + τ + box lines + anomaly maps; at inference, `boxes.csv` + one crop per box (box + 15% margin) from the 2176 × 1488 carton |

### 5.2 Stage 2 — strict box check (no training)

| Step | What |
|---|---|
| Input | The Stage-1 crops. A crop's ground truth comes from the labels: **real** if it holds a labelled defect, **false** otherwise (same rule as `src/box_eval.py`) |
| References | For each box, crops from the **same position** on the 41 fit normals (alignment makes this possible) |
| WinCLIP | Zero-shot: crop vs. text prompts ("a photo of flawless cardboard" vs. "a photo of scratched / marked cardboard"). Few-shot: also compare the crop's patches with the reference crops |
| Tune | On tune crops, set two thresholds: *reject* below the low one, *keep* above the high one. "Strict" means it rejects as many false boxes as possible while keeping ≥ 95% of the real ones |
| Fallback | Crops between the two thresholds go to a frontier VLM API with a yes/no prompt (normal reference crop + suspect crop) |

### 5.3 Stage 2.2 — defect type (scratch / ink)

| Step | What |
|---|---|
| Input | The crops Stage 2 keeps; for training and tuning, crops of the labelled boxes |
| VLM (main) | No training. Prompt with the 2 class definitions, the tie-breaker and one example image per class; ask for JSON `{types, confidence, reason}`, where `types` is a list. Tune the prompt on tune crops only |
| One crop, two types | A Stage-1 box can hold two close defects, such as an ink mark next to a scratch (2 of the 194 test boxes, and 11 of the 235 tune boxes). So `types` may be `["ink", "scratch"]`. **The labels keep 2 classes, one box per defect; there is no "both" class.** "Both" comes from a merged box, not from the carton |
| Scoring | Per labelled defect: it counts as correctly typed if its class is among the types predicted for the box that covers it. A predicted type with no labelled defect of that class inside the box is a false type. For the CLIP and CNN baselines, which give one type per crop, use their top type (or every type with p ≥ 0.5) |
| CLIP baseline | Zero-shot with prompts such as "a black ink mark on cardboard" vs. "a scratch or tear on cardboard" |
| CNN baseline | Train ResNet-18 on the tune crops (augmentation: rotations, flips, colour jitter) |

---

## 6. Evaluation metrics

| Stage | Main metric | Also report | Why |
|---|---|---|---|
| 1 — Anomaly classification | **Image AUROC** | Recall (defect catch rate), Precision, F1, Specificity, confusion matrix, ms/image | AUROC doesn't depend on a threshold and is the standard metric (MVTec AD). Recall matters most in quality control, because a missed defect ships to a customer. |
| 1 — Boxes | **Defects found**: share of labelled defects with at least half inside one box | Recall at IoU ≥ 0.3, boxes and false boxes per carton, share of the carton sent on, class-agnostic mAP@0.5 | A found defect is all Stage 2 needs. IoU and mAP are reported because they are standard, but loose or merged boxes score low on them. |
| 2 — Box check | **False boxes removed** at ≥ 95% of real boxes kept | AUROC of the check score, real-box recall, API calls per carton | Measures how "strict" it is without losing defects. |
| 2.2 — Type | **Macro-F1** (2 classes), counted per labelled defect | Accuracy, per-class P/R, 2 × 2 confusion matrix, false types per crop, cost & latency per crop | Ink marks are more common than scratches, so macro-F1 is fairer than accuracy. Counting per labelled defect means a merged box with both types is still scored fairly (§5.3). |
| End-to-end | **Count accuracy** (Positive/Negative vs. truth) and **defects found after all stages** | Image-level confusion matrix on the 35 test images, total time per carton | This is what the original diagram measures, plus what the report shows. |

---

## 7. Experiments (rubric: baseline + 2 adjustments)

| Stage | Baseline | Adjustment 1 | Adjustment 2 | Extra ablations |
|---|---|---|---|---|
| 1 | Golden-template z-score (classical) | PatchCore (DL #1, CNN features) | AnomalyDINO (DL #2, DINOv2 features) | with vs. without preprocessing; 256 px vs. 1088 px input; noise robustness |
| 1 — boxes | V0: one threshold at the highest normal patch | V1: two-level threshold (region growing) | V1 + full-resolution golden-template tightening (shrink each box to the pixels that differ from the mean normal) | percentiles; merge step on/off (off since 2026-12-04) |
| 2 | Accept every box (no check) | WinCLIP zero-shot (text prompts only) | WinCLIP few-shot (same-position normal crops) + API for unsure crops | number of reference crops; prompt sets |
| 2.2 | CLIP zero-shot | ResNet-18 trained on tune crops | VLM zero-/few-shot | prompt with vs. without example images |

For the Analysis slides, pick **3 test images where the DL model beats the classical one** and **3 failure cases**. Good candidates to check:

- low-contrast dents (classical likely misses)
- a defect on the tape or the printed text (the "normal" region is busy there)
- test image 2054 (large whitish stain, unlike any training defect)
- C2__1782 (many small ink dots: merged or missed boxes?)

---

## 8. Literature (2025–2026)

The literature review uses only papers from 2025 onward. The older methods we still build on (PatchCore, MVTec AD, WinCLIP, CLIP) are listed separately at the end of this section, so readers can see where the ideas come from.

### Review papers (start here)

| # | Paper | Why read it |
|---|---|---|
| ★ | **Lin et al., "A Survey on RGB, 3D, and Multimodal Approaches for Unsupervised Industrial Image Anomaly Detection," *Information Fusion*, 2025.** [arXiv:2410.21982](https://arxiv.org/abs/2410.21982) | **The review paper for Stage 1.** Peer-reviewed and recent. It organises unsupervised industrial AD into families (memory bank, reconstruction, student–teacher, foundation models), and PatchCore, AnomalyDINO and Dinomaly all fit into that map. |
| S2 | Cheng, Cao, Yao, Luo, Jiang, Zhang, Shen, "A Comprehensive Survey for Real-World Industrial Defect Detection: Challenges, Approaches, and Prospects," arXiv 2025. [arXiv:2507.13378](https://arxiv.org/abs/2507.13378) | Covers **both** unsupervised anomaly detection and supervised defect detection, so it frames the whole cascade (useful for all three members). |

### For Stage 1 (anomaly classification)

| # | Paper | What it does | Strength | Limitation | How we use it |
|---|---|---|---|---|---|
| 1 | Heckler-Kram, Neudeck, Scheler, König, Steger, "**The MVTec AD 2 Dataset**: Advanced Scenarios for Unsupervised Anomaly Detection," *IJCV* 2026. [arXiv:2503.21622](https://arxiv.org/abs/2503.21622) | Harder successor to MVTec AD: high-resolution images, very small defects, lighting changes in the test set | The benchmark closest to our cartons | State-of-the-art methods stay **below 60% average AU-PRO**, so the problem is still open | Justifies flat-field correction and high-resolution input; we use its evaluation ideas |
| 2 | Damm, Laszkiewicz, Lederer, Fischer, "**AnomalyDINO**: Boosting Patch-Based Few-Shot Anomaly Detection with DINOv2," *WACV* 2025 (oral). [arXiv:2405.14529](https://arxiv.org/abs/2405.14529) · [code](https://github.com/dammsi/AnomalyDINO) | PatchCore-style nearest-neighbour search on frozen DINOv2 patch features | Training-free; 96.6% image AUROC on MVTec AD from **one** normal image | 14-px ViT patches give a coarser map | **Our DL #2** (DINOv2 features vs PatchCore's CNN features) |
| 3 | Guo, Lu, Zhang, Chen, Li, Liao, "**Dinomaly**: The Less Is More Philosophy in Multi-Class Unsupervised Anomaly Detection," *CVPR* 2025. [arXiv:2405.14325](https://arxiv.org/abs/2405.14325) | Pure-Transformer encoder–decoder that reconstructs DINOv2 features | 99.6% image AUROC on MVTec AD (multi-class); available in Anomalib ≥ 2.1 | Needs training; default 448-px input would erase our 5–10 px scratches | State-of-the-art reference for the pros/cons slide; optional extra run |
| 4 | Luo, Cao et al., "Exploring Intrinsic Normal Prototypes within a Single Image for Universal Anomaly Detection" (**INP-Former**), *CVPR* 2025. [arXiv:2503.02424](https://arxiv.org/abs/2503.02424) | Takes "normal" prototypes from the **test image itself** and reconstructs from them | Adapts to each image; works zero-/few-shot | Extra trained module; more complex | Idea for the normal tape/print variation that may fool PatchCore (future work) |
| 5 | Lendering, Akdag, Bondarev, "**SubspaceAD**: Training-Free Few-Shot Anomaly Detection via Subspace Modeling," *CVPR* 2026. [arXiv:2602.23013](https://arxiv.org/abs/2602.23013) | Fits a PCA subspace to DINOv2 features of normal patches; score = reconstruction error | Training-free with no memory bank; 97.1% 1-shot image AUROC on MVTec AD | Very new; few independent results | Cheap extra check that reuses the AnomalyDINO features |
| 6 | Tian, Li, Dai, Chen, Liu, Chen, "**FastRef**: Fast Prototype Refinement for Few-Shot Industrial Anomaly Detection," *CVPR* 2026. [arXiv:2506.21398](https://arxiv.org/abs/2506.21398) | Refines the normal prototypes of PatchCore / WinCLIP / AnomalyDINO at test time | Plugs into **our** two DL methods | Designed for 1–4 normal shots (we have 41) | Shows PatchCore's memory-bank idea is still the base of 2026 work |

### For Stage 2 (strict box check: CLIP-based zero-/few-shot anomaly detection)

| # | Paper | What it does | How we use it |
|---|---|---|---|
| 7 | Gao et al., "**AdaptCLIP**: Adapting CLIP for Universal Visual Anomaly Detection," *AAAI* 2026. [arXiv:2505.09926](https://arxiv.org/abs/2505.09926) · [code](https://github.com/gaobb/AdaptCLIP) | Keeps CLIP frozen and adds three small adapters (visual, textual, prompt-query); learns the visual and text sides alternately. Zero- and few-shot; once trained on a base dataset it needs no training on a new domain. State of the art on 12 industrial and medical benchmarks. | **2025 successor of WinCLIP** for the box check: its few-shot mode compares the query with normal references, exactly our same-position normal crops. Drop-in upgrade if WinCLIP is not strict enough. |
| 8 | Ma, Zhang et al. (S. Kevin Zhou's group), "**AA-CLIP**: Enhancing Zero-Shot Anomaly Detection via Anomaly-Aware CLIP," *CVPR* 2025. [arXiv:2503.06661](https://arxiv.org/abs/2503.06661) · [code](https://github.com/Mwxinnn/AA-CLIP) | Makes CLIP "anomaly-aware": first separates normal/abnormal text anchors, then aligns patch features to them, with light residual adapters | Shows why plain CLIP prompts are weak at "normal vs. damaged" and how a small adapter fixes it; zero-shot option for Stage 2. |
| 9 | Gu et al., "**UniVAD**: A Training-free Unified Model for Few-shot Visual Anomaly Detection," *CVPR* 2025. [arXiv:2412.03342](https://arxiv.org/abs/2412.03342) · [code](https://github.com/FantasticGNU/UniVAD) | Training-free; detects anomalies on unseen objects from a few normal reference images, with part-aware patch matching; SOTA few-shot on 9 datasets | Supports the **few-shot, normal-reference** design of our box check (no defect training data needed). |
| 10 | Qu, Tao et al., "**Bayes-PFL**: Bayesian Prompt Flow Learning for Zero-Shot Anomaly Detection," *CVPR* 2025. [arXiv:2503.10080](https://arxiv.org/abs/2503.10080) | Learns a *distribution* of text prompts instead of a few hand-written ones; SOTA zero-shot on 15 datasets | Why one hand-written prompt is fragile: we average several prompts per class (prompt ensemble). |

### For Stage 2.2 (defect type with a vision-language model) and the domain

| # | Paper | Why it matters to us |
|---|---|---|
| 11 | Jiang et al., "**MMAD**: A Comprehensive Benchmark for Multimodal Large Language Models in Industrial Anomaly Detection," *ICLR* 2025. [arXiv:2410.09453](https://arxiv.org/abs/2410.09453) | 39,672 questions on 8,366 industrial images. The best model (GPT-4o) reaches 74.9% average accuracy, which the authors call far short of industrial needs. This is **why our VLM only names defects that earlier stages have already boxed and checked**, instead of searching the whole carton. |
| 12 | Li, Cao, Liu, Xiong, Dong, Huang, "**IAD-R1**: Reinforcing Consistent Reasoning in Industrial Anomaly Detection," *AAAI* 2026. [arXiv:2508.09178](https://arxiv.org/abs/2508.09178) | Post-trains VLMs for inspection (supervised fine-tuning, then GRPO reinforcement learning with rewards for location, anomaly type and consistent reasoning). A trained 0.5 B model beats GPT-4.1 and Claude Sonnet 4 zero-shot. Shows that **small VLMs can type defects** once adapted; a future-work path if the zero-shot VLM is weak. |
| 13 | Xu et al., "Towards Zero-Shot Anomaly Detection and Reasoning with Multimodal Large Language Models" (**Anomaly-OV**), *CVPR* 2025. [arXiv:2502.07601](https://arxiv.org/abs/2502.07601) | A VLM trained specifically for anomaly reasoning. The authors also report that general MLLMs (GPT-4o) miss fine-grained anomaly details. A possible Stage 2.2 alternative. |
| 14 | Lyu et al., "**MVREC**: A General Few-shot Defect Classification Model Using Multi-View Region-Context," *AAAI* 2025. [arXiv:2412.16897](https://arxiv.org/abs/2412.16897) | Few-shot defect **type** classification with CLIP-style adapters and region context (crop + surroundings); introduces the MVTec-FS benchmark. Supports giving the type model some context around each box, and is the few-shot CLIP alternative to our VLM. |
| 15 | Qwen Team, "**Qwen3-VL** Technical Report," arXiv 2025. [arXiv:2511.21631](https://arxiv.org/abs/2511.21631) | The Stage 2.2 open-weight VLM (8 B; 4-bit fits our 8 GB GPU). Successor of Qwen2.5-VL ([arXiv:2502.13923](https://arxiv.org/abs/2502.13923)). |
| 16 | Zhu, Li, Zhang, Du, Zhang, "**YOLOv8-PD**: An Optimized YOLOv8n-Based Model for Household Appliance Packaging Damage Detection," *J. Imaging Sci. Technol.* 70(3), 2026. [link](https://library.imaging.org/jist/articles/70/3/030407) | **Closest domain paper** (carton damage: scratches, holes, wet stains). It trains a light YOLO on its own box-labelled dataset. We cite it for the domain and for the **contrast**: a supervised detector needs many box labels, which we don't have, so we take boxes from the anomaly map instead. |
| 17 | Luo, Du, Wang, Mo, Yu, Dou, "**DScanNet**: Packaging Defect Detection Algorithm Based on Selective State Space Models," *Algorithms* 18(6):370, 2025. [link](https://www.mdpi.com/1999-4893/18/6/370) | Logistics-packaging defects with a YOLO + state-space (Mamba-style) detector aimed at small defects. A second domain reference (also supervised). |

### Earlier methods we still build on (cite as background, not as the review)

- Roth et al., "Towards Total Recall in Industrial Anomaly Detection" (**PatchCore**), CVPR 2022. [arXiv:2106.08265](https://arxiv.org/abs/2106.08265). This is our main Stage-1 model; AnomalyDINO and FastRef extend it.
- Jeong et al., "**WinCLIP**: Zero-/Few-Shot Anomaly Classification and Segmentation," CVPR 2023. [arXiv:2303.14814](https://arxiv.org/abs/2303.14814). This is our Stage-2 box check; AdaptCLIP, AA-CLIP and Bayes-PFL build on it.
- Radford et al., "**CLIP**," ICML 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020). The backbone of WinCLIP and the Stage-2.2 zero-shot baseline.
- Bergmann et al., "**MVTec AD**," CVPR 2019. This is the standard protocol (image AUROC).
- Oquab et al., "**DINOv2**: Learning Robust Visual Features without Supervision," TMLR 2024. This is the backbone of AnomalyDINO, Dinomaly and SubspaceAD.
- Akcay et al., "**Anomalib**," ICIP 2022. This library implements PatchCore, WinCLIP and Dinomaly.
- Canny, "A Computational Approach to Edge Detection," IEEE TPAMI 8(6), 1986. Its hysteresis step (two thresholds) is our box rule.
- Adams & Bischof, "Seeded Region Growing," IEEE TPAMI 16(6), 1994. The same box rule seen as region growing from seed pixels.
- Monti et al., "DIE-VIS: An Automated Visual Inspection System for Cardboard Box Manufacturing," ECCV 2024 Workshops. This is an earlier cardboard-box inspection system.

**The gap we address:**
- Even the 2025–2026 methods are developed on aligned benchmarks of about 1 k px. MVTec AD 2 shows that they struggle with tiny defects under lighting change.
- The defect detectors for packaging need many box labels.
- Our cartons are 5 MP, come from two capture sessions (pose and lighting shift), have 5–10 px defects, and come with no location or type labels.
- Our answer: alignment, flat-field correction and high-resolution patch-kNN anomaly detection, then boxes taken from the anomaly map. Foundation models (CLIP, a VLM) check and name those boxes, so no stage needs a large labelled training set.

---

## 9. Team roles (proposed for v2 — rename as needed)

| Member | Owns | Also helps with |
|---|---|---|
| **Member 1** | Stage 1 (golden template, PatchCore, AnomalyDINO, and the boxes from the heat-map) + the shared preprocessing + **ground-truth labels** and box metrics (`eval_boxes.py`) | Stage-1 literature |
| Member 2 | Stage 2: strict box check (WinCLIP zero-/few-shot with same-position normal crops; frontier-API fallback) | Stage-2 literature, API prompt |
| Member 3 | Stage 2.2: defect type (CLIP, ResNet-18, VLM) + end-to-end evaluation, the report output and the demo | Stage-2.2 literature, slides |

---

## 10. Checklist against the grading criteria

| Criterion | Covered by |
|---|---|
| 1. Dataset & visualisation | §2: table, samples, the 2 label classes, statistics, split |
| 2. Literature (4 papers for 3 people) | §8: 2025–2026 only: 2 surveys + 6 Stage-1 papers + 4 Stage-2 papers + 7 for Stage 2.2 and the domain |
| 3. ≥ 2 preprocessing methods | alignment, flat-field, augmentation, noise robustness, crops with margin |
| 4. Model understanding | §3–4 pipeline + PatchCore internals + the Stage-1 box rule (Canny's hysteresis / seeded region growing) |
| 5. Experiments (baseline + 2) | §7, for every stage |
| 6. Analysis (pros/cons, 3 + 3 examples) | §7 candidate examples; the Analysis slides |
| 7. Peer review + Q&A | **Prepare at least one question for the group we are assigned to (Column G of `Schedule_Image_Project_2026.xlsx`).** |
| Roles slide (2 pts) | §9 |
| 10 min talk + 5 min Q&A | The deck has 26 slides, so about 23 s each. Move the backup slides (the second literature slide, the Stage 2 detail slide, the pros/cons table and the three box-line detail slides 14–16) to the end if time is short; the Stage 1 step-by-step slide can be shown live with the demo app. Rehearse. |

## 11. Open questions (need answers from the professor or the team)

1. ~~Do the 25 test images have ground-truth labels?~~ **Answered:** all 25 are defective; we draw the boxes and types ourselves (§5.0). Still to confirm with the professor: is adding 10 held-out normal images to the test set OK?
2. ~~Criterion 1 says "public dataset"; does SKU1 count?~~ **Answered by the team:** the criterion means "state the data source, and cite it if it is public". SKU1 is private, and slide 3 says so.
3. Is a paid API allowed (Stage 2 fallback, Stage 2.2), or must everything run on open-weight models? If not, the fallback becomes Qwen3-VL running locally.
4. ~~Official defect-type list?~~ **Decided by the team:** 2 classes, scratch and ink (§2).

---

## 12. Repository layout

```
SKU1/                  raw data (git-ignored)
data/stage1/           Stage-1 images by step: 1_fit/, 2_tune/, 3_inference/ (hard links to SKU1/, git-ignored)
data/labeling/         aligned JPEGs to label in CVAT (python scripts/export_for_labeling.py, git-ignored)
data/labels/           the CVAT exports: tune/, test/ (YOLO 1.1, tracked in git)
src/preprocess.py      carton alignment, flat-field, CLAHE, tiling
src/split.py           the fixed seed-42 split -> splits/split_seed42.csv (shared by all stages) + the data/stage1/ layout
src/patchcore.py       Stage 1 model (PatchCore)
src/boxes.py           Stage 1 box rule (heat-map -> boxes)
src/box_eval.py        label reading (CVAT YOLO export) and box metrics, shared by the Stage-1 boxes and Stage 2
scripts/make_figures.py  regenerates docs/figures/ (python scripts/make_figures.py)
scripts/make_stage1_folders.py  builds data/stage1/ from the split
scripts/stage1_patchcore.py  Stage 1 demo: fit -> tune tau -> test -> figures (outputs/stage1/, git-ignored)
scripts/stage1_boxes.py      Stage 1 boxes: boxes + crops for every flagged carton (outputs/stage1/boxes/)
scripts/stage1_review.py     review sheets: seed / grown / dropped regions + boxes, 35 inference cartons (outputs/stage1/review/)
scripts/export_for_labeling.py  writes data/labeling/ for CVAT
scripts/eval_boxes.py        scores the boxes against data/labels/<set>/
scripts/import_labels.py     raw-photo labels (CVAT/YOLO zip) -> aligned-carton labels in data/labels/<set>/
scripts/export_stage2_package.py  Stage-1 crops sorted into tune|test / real|false (+ type) -> outputs/stage1_crops_for_stage2.zip
app/server.py, app/static/   demo web app, Stage 1 with boxes (python app/server.py -> http://127.0.0.1:9000)
docs/labeling_guide.md       how to draw the labels (2 classes, box rules, CVAT steps)
docs/figures/          figures used here and in the slides (pipeline_inference.png, pipeline_training.png, ...)
slides/Carton_Defect_Inspection.pptx   presentation (course template, 26 slides; Stage 1 filled in, Stages 2 + 2.2 placeholders)
slides/stage1_diagram.pptx            editable source of docs/figures/stage1_pipeline.png
slides/pipeline_diagrams.pptx          editable source of the two pipeline diagrams
```
