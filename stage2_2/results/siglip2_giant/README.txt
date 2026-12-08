SigLIP 2 Giant: zero-shot classification of existing crops into ink, scratch, both.
No training or anomaly segmentation. Filenames/labels are used for local evaluation only.
Predictions use normalized average text embeddings per class and image-text similarity.
Original images are copied unchanged; the model uses RGB pixels with official 384x384 preprocessing.
Sigmoid scores are not calibrated probabilities. needs_review is only a cosine-margin heuristic.
reason is an algorithmic score explanation; SigLIP does not generate visual explanations.
Accuracy excludes errors, pending, and unknown labels. Check coverage before reporting results.
Both is an exact third class; both->ink or both->scratch is incorrect.
Use tune for prompt choices; evaluate a separate test set after fixing prompts.
Files support resuming while this Colab runtime retains them. Download before deleting runtime.
config.json records the model revision, descriptions, precision, package versions and input checksum.
