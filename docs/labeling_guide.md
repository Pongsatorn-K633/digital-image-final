# Labelling guide: defect boxes + type (CVAT)

**What to label:** the 47 defect images in `data/labeling/` (run `python scripts/export_for_labeling.py` first).

| Folder | Images | Used for |
|---|---|---|
| `1_tune_defect/` | 22 (Cam2 Defect) | **Label first.** Tunes the box lines (Stage 1), the strictness of the box check (Stage 2), and the examples for the type model (Stage 2.2). |
| `2_test_defective/` | 25 (Cam2 Test) | Final test, scored once. Don't change any setting after looking at these scores. |

The 20 normal cartons (10 tune + 10 held-out) are not exported. They have no defects, so their label is "no boxes".

The images are the aligned, flat-field-corrected cartons (2176 × 1488 px): exactly what every stage sees. Draw on these images, not on the raw photos.

## Two classes

| Class (YOLO id) | What it is | Examples |
|---|---|---|
| **scratch** (0) | Any damage to the cardboard: scratch lines, peel / scuff (grey inner layer showing), tear / slit, dent / crush, stains (dark or whitish) | ![](figures/type_scratch.jpg) ![](figures/type_peel_scuff.jpg) ![](figures/type_tear_slit.jpg) ![](figures/type_dent_crush.jpg) |
| **ink** (1) | Black marker or pen marks on the surface: lines, dots, smudges | ![](figures/type_ink_mark.jpg) |

**Tie-breaker:** solid black marker/pen mark → **ink**. Anything else → **scratch**.

## Box rules

1. **One box per defect,** tight around the visible mark (a few pixels of margin).
2. **A long scratch is one box** covering the whole line, even if it crosses the tape or the print.
3. **Separate marks get separate boxes,** even when they are close together.
4. **Each ink dot gets its own box** (e.g. the dots on C2__1782).
5. **Defects on the tape count.** Normal things do not: printed text, tape seams and wrinkles, the carton's own edges, the conveyor.
6. **Label what you can see at 100 % zoom.** If you would reject the carton because of the mark, label it.
7. **When a defect could belong to either class,** use the tie-breaker above. Don't skip it.

## CVAT steps

1. **Create a project** with two rectangle labels, in this order: `scratch`, then `ink`.
2. **Create two tasks** in the project: `tune` (upload `1_tune_defect/`) and `test` (upload `2_test_defective/`).
3. **Draw the boxes.** Press `N` to start a new box and pick the label for each one.
4. **Export each task:** *Actions → Export task dataset → YOLO 1.1*. Untick "Save images".
5. **Unzip the exports** into:
   - `data/labels/tune/`
   - `data/labels/test/`

   Each folder holds `obj.names` and one `.txt` per image.
6. **Score the Stage-1 boxes against your labels:** `python scripts/eval_boxes.py --set tune`.
   - Run `--set test` only once, at the end.
   - If you used *Ultralytics YOLO Detection* instead, that works too: the script reads `data.yaml` as well as `obj.names`.
