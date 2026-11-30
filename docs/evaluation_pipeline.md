# Corruption & Evaluation Pipeline (Member 2)

This document covers the corruption, evaluation and results part of the project:
`src/corruptions.py`, `src/metrics.py`, `src/evaluate.py`, `src/plots.py`,
`scripts/run_evaluation.py`.

---

## 1. Quick start

```bash
# from the repository root, with the project venv active
# 1. put Member 1's trained models here:
#      saved_models/baseline.keras
#      saved_models/augmented.keras
# 2. sanity-check the corruptions + save example images (about 10 s)
python -m src.corruptions
# 3. quick smoke test on 1,000 images (NOT for the final numbers)
python -m scripts.run_evaluation --limit 1000 --results-dir results_smoke
# 4. full experiment: 19 conditions x 2 models x 10,000 images (a few minutes on CPU)
python -m scripts.run_evaluation
# 5. (optional) redraw graphs only, no TensorFlow/models needed
python -m src.plots
```

Useful options for `scripts.run_evaluation` / `src.evaluate`:

| Option | Meaning |
|---|---|
| `--limit N` | use only the first N test images (smoke test) |
| `--baseline PATH`, `--augmented PATH` | use other model files (e.g. `saved_models/baseline_quicktest.keras`) |
| `--no-contrast` | skip the contrast corruption |
| `--cm-condition gaussian_noise/strong` | pick the corruption shown in the confusion matrices (default: the strong corruption that hurt the baseline most) |
| `--results-dir DIR` | write outputs somewhere other than `results/` |

---

## 2. Test conditions

All corruptions take `float32` images of shape `(N, 32, 32, 3)` with values in
`[0, 1]` and return the **same shape**, clipped to `[0, 1]`. **Labels are never
changed.** Every corruption is deterministic. Gaussian noise uses a fixed seed (42).

| Corruption | Mild | Medium | Strong | What it does | Simulates |
|---|---|---|---|---|---|
| Gaussian noise | σ = 0.04 | σ = 0.08 | σ = 0.12 | adds random N(0, σ²) to every pixel/channel | camera sensor noise, low light |
| Gaussian blur | σ = 0.5 px | σ = 1.0 px | σ = 1.5 px | Gaussian filter over height and width (5×5 / 9×9 / 13×13 kernel), reflect padding | out of focus, motion softness |
| Rotation | 5° | 15° | 30° | counter-clockwise about the centre, output stays 32×32, bilinear interpolation, corners filled by mirroring the edge (`reflect`) | tilted camera/object |
| Darker | −0.10 | −0.25 | −0.40 | subtracts a constant from every pixel | under-exposure |
| Brighter | +0.10 | +0.25 | +0.40 | adds a constant to every pixel | over-exposure |
| Low contrast | ×0.7 | ×0.5 | ×0.3 | `mean + factor·(pixel − mean)`, mean per image and channel | haze, washed-out photo |

That makes **19 conditions**: 1 clean condition plus 6 corruptions × 3 severities.

**How these relate to the augmented model's training** (`src/augmentations.py`):
it trained with flips, ±15° rotation, ±10% shifts, brightness ±0.2,
contrast ±20% and noise σ = 0.03. So:

* **Blur was never seen in training.** It is the clearest test of whether the
  augmented model is more robust in general.
* Rotation 5° and 15°, and brightness 0.10, are **inside** the training range.
  Rotation 30°, brightness 0.25/0.40, contrast ×0.5/×0.3 and all three noise levels
  are **outside** it.

---

## 3. Output files

| File | Contents |
|---|---|
| `results/tables/comparison.csv` | condition, severity, parameter, baseline %, augmented %, difference (pp), each model's drop from its own clean accuracy |
| `results/tables/per_class_accuracy.csv` | accuracy of every class under every condition, both models |
| `results/tables/per_class_summary.csv` | per class: clean accuracy, mean corrupted accuracy, drop, augmentation gain |
| `results/tables/predictions.npz` | every predicted label, used to redraw graphs without re-running the models |
| `results/tables/run_info.json` | test-set size, model paths, severity settings, date |
| `results/summary.txt` | automatic answers to the project questions |
| `results/figures/corruption_overview.png` | one image under every corruption and severity |
| `results/figures/corruption_examples_<corruption>.png` | 4 test images × original/mild/medium/strong |
| `results/figures/clean_accuracy.png` | clean accuracy of both models |
| `results/figures/overall_comparison.png` | both models on all 19 conditions |
| `results/figures/augmentation_gain.png` | augmented − baseline for each condition |
| `results/figures/severity_<corruption>.png`, `severity_all.png` | accuracy vs severity |
| `results/figures/per_class_clean.png`, `per_class_drop.png` | per-class accuracy and per-class drop |
| `results/confusion_matrices/*.png / *.csv` | baseline and augmented on clean data and on one strong corruption, plus a 2×2 slide |

Accuracy is in **percent**. Difference and drop are in **percentage points (pp)**.

---

## 4. Explaining the evaluation in the presentation

**Why the labels stay the same.** A blurry truck is still a truck. We only change
how the image looks, so any change in the prediction comes from image quality
alone. That is the variable we want to measure.

**Why both models get identical corrupted images.** For each condition the code
creates the corrupted test set **once** (`x_cond = apply_corruption(...)`) and
passes that same array to both models. Noise uses a fixed seed, so re-running
gives the same images every time. If each model got its own random noise, part
of any difference could come from luck in the noise rather than from training.
Neither model is retrained for any corruption. We only test them.

**What severity means.** It is how strong the corruption is: the noise standard
deviation, the blur width, the rotation angle, the brightness shift, or the
contrast factor. Three levels let us check whether accuracy falls steadily as
images get worse, instead of relying on one data point.

**What accuracy tells us.** It is the percentage of the 10,000 test images
classified correctly. With 10 balanced classes, random guessing scores 10%. We
report two related numbers:
* *accuracy on a corrupted set*: how useful the model is in that condition;
* *drop* = clean accuracy − corrupted accuracy for the **same** model: how
  *sensitive* the model is. A smaller drop means more robust. This matters
  because the augmented model already starts higher on clean images.

**How to read a confusion matrix.** Rows are the true class and columns are the
predicted class. Each row has 1,000 test images. The diagonal holds the correct
predictions, and every off-diagonal cell is a specific mistake. For example,
row *cat*, column *dog* counts cats called dogs. Under corruption, watch for:
the diagonal fading, and a single column filling up, which means the model
dumps many images into one class (for example, everything dark becomes "frog").
All four matrices share one colour scale, so their darkness can be compared
directly.

**What per-class accuracy tells us.** Overall accuracy can hide that some classes
fail much more than others. Per-class accuracy is the diagonal cell divided by
the 1,000 images in that row. It answers questions like whether cats and dogs
are especially hard (they look alike) and which classes lose the most under
corruption.

**How to read each graph.**
* *clean_accuracy*: both models on normal images. Did augmentation cost
  clean accuracy?
* *overall_comparison*: every condition at once. A longer orange bar means the
  augmented model did better.
* *augmentation_gain*: just the difference. Bars to the right (orange) mean
  augmentation helped, bars to the left (blue) mean it hurt. Large right bars
  on **blur** count most, because blur was never in training.
* *severity_* curves: the x-axis goes clean → mild → medium → strong.
  A steeper line means the model is more sensitive. A gap that grows between
  the lines means augmentation helps more as the corruption gets worse. All
  panels use the same 0–100 y-axis, so corruptions can be compared directly.
* *per_class_drop*: which classes are most fragile under corruption.

**Limits (be honest about these).** Each model was trained once (one seed),
and no statistical test was run. Treat differences of about 1 pp or less as
inconclusive. Our corruptions are synthetic versions of real effects.

---

## 5. Text for the main README (Member 1 can paste this)

~~~markdown
## Corruption & Evaluation (Member 2)
Both trained models are tested on the clean CIFAR-10 test set and 18 corrupted
copies of it (6 corruptions x 3 severities). Each corrupted test set is generated
once, deterministically, and the same array is given to both models; labels are
never changed.

| Corruption | Mild | Medium | Strong |
|---|---|---|---|
| Gaussian noise (sigma) | 0.04 | 0.08 | 0.12 |
| Gaussian blur (sigma, px) | 0.5 | 1.0 | 1.5 |
| Rotation (counter-clockwise) | 5 deg | 15 deg | 30 deg |
| Darker / Brighter (pixel shift) | 0.10 | 0.25 | 0.40 |
| Low contrast (factor) | 0.7 | 0.5 | 0.3 |

```bash
python -m src.corruptions                         # checks + example images
python -m scripts.run_evaluation --limit 1000     # smoke test
python -m scripts.run_evaluation                  # full evaluation + all graphs
python -m src.plots                               # redraw graphs from saved tables
```
Results: `results/tables/comparison.csv`, `results/summary.txt`,
`results/figures/`, `results/confusion_matrices/`.
Details: `docs/evaluation_pipeline.md`.
~~~
