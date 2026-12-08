Gemini classification of real defect crops into ink, scratch, both (ink+scratch).
Ground truth is parsed locally from the final filename suffix, after removing its extension.
Neither filenames, paths nor filename labels are sent to Gemini. Only RGB PNG image bytes and a fixed prompt are sent.
both requires visible evidence of ink AND scratch; it does not mean uncertainty.
classification_evaluation.xlsx contains per-image comparisons and summary metrics.
Accuracy = correct / evaluated. Only successful predictions with recognized labels are evaluated.
API errors, pending inputs and unknown labels are excluded; coverage shows the evaluated fraction of all inputs.
A both->ink or both->scratch result is incorrect under exact three-class matching.
needs_review is not calibrated confidence. Ground truth correctness is assumed from your filenames.
This measures classification of provided real crops, not detector performance or false-positive rejection.
Use tune images to refine prompts; reserve test images for final evaluation. No dataset split is assumed from real.zip.
Cached successes are reused only for the same input/model/prompt/workflow while Colab files remain.
Download partial results before deleting the runtime. No API key is saved in this output.
