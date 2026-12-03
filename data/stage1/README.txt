Stage 1 images, one folder per step (built from splits/split_seed42.csv by
python scripts/make_stage1_folders.py). The BMPs are hard links to SKU1/: the same files,
no extra disk space. Do not edit them here; change the split and rebuild instead.

1_fit/normal                    41 images
2_tune/normal                   10 images
2_tune/defect                   22 images
3_inference/heldout_normal      10 images
3_inference/test_defective      25 images
