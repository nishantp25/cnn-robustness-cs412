# Improving CNN Robustness to Common Image Corruptions Using Data Augmentation

CS 412 – Introduction to Machine Learning, Final Project
Team: Nishant Patel, Mahi Patel

## Research Question
Does data augmentation improve the robustness of a Convolutional Neural Network
to common image corruptions?

## Experiment
- **Dataset:** CIFAR-10 (50,000 train / 10,000 test, 32×32 RGB, 10 classes)
- **Model A – Baseline CNN:** trained on standard training images
- **Model B – Augmented CNN:** same architecture, trained with data augmentation
  (horizontal flip, ±15° rotation, ±10% translation, brightness ±0.2,
  contrast ±20%, Gaussian noise σ=0.03)
- **Test conditions:** clean, plus Gaussian noise, blur, rotation, darker,
  brighter and low contrast, each at 3 severity levels (19 conditions in total)
- Both models are evaluated on the exact same clean and corrupted test sets.

## Setup
Requires Python 3.10–3.13 (TensorFlow does not support newer versions yet).

```bash
python3.12 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

All commands are run from the repository root.

## Training (Member 1)
```bash
python -m src.data               # sanity-check CIFAR-10 loading
python -m src.models             # print the CNN architecture
python -m src.train_baseline     # trains Model A -> saved_models/baseline.keras
python -m src.augmentations      # saves example augmented images
python -m src.train_augmented    # trains Model B -> saved_models/augmented.keras
python -m src.verify_models      # reloads both models and checks them
```
Add `--quick` to either training script for a 1-epoch smoke test.

Shared training settings (`src/utils.py`): Adam (lr 0.001), sparse categorical
cross-entropy, batch size 64, up to 50 epochs, EarlyStopping on validation loss
(patience 5, best weights restored), seed 42, fixed 45,000 / 5,000
train/validation split.

## Integration Guide for Corruption / Evaluation Code (Member 2)

### Data contract
| Item | Format |
|---|---|
| Images | `float32` NumPy array, shape `(N, 32, 32, 3)`, values in `[0, 1]` |
| Labels | `int64` NumPy array, shape `(N,)`, values `0–9` |
| Class names | `src.data.CLASS_NAMES` (index = label) |

Corruption functions should:
1. take and return images in the format above (clip outputs to `[0, 1]`)
2. never change the labels
3. be deterministic: use a fixed random seed (e.g. for Gaussian noise), so the
   same corrupted test set can be regenerated
4. be applied **once** per condition, with the **same** corrupted array passed to
   both models

### Functions available from Member 1's code
```python
from src.data import load_cifar10, CLASS_NAMES, NUM_CLASSES, get_class_name
(x_train, y_train), (x_test, y_test) = load_cifar10()   # normalized to [0, 1]
```

### Example evaluation
```python
from tensorflow import keras
from src.data import load_cifar10
from src.corruptions import add_gaussian_noise   # Member 2's function

_, (x_test, y_test) = load_cifar10()
baseline = keras.models.load_model("saved_models/baseline.keras")
augmented = keras.models.load_model("saved_models/augmented.keras")

x_noisy = add_gaussian_noise(x_test, severity="medium")   # create ONCE
_, acc_base = baseline.evaluate(x_noisy, y_test, verbose=0)
_, acc_aug = augmented.evaluate(x_noisy, y_test, verbose=0)
```
The augmentation layers inside `augmented.keras` are automatically inactive
during `evaluate()` / `predict()`, so both models see identical test images.

### Saved models
The two final models **are committed** (about 4.3 MB each):
`saved_models/baseline.keras` and `saved_models/augmented.keras`. Every reported
result below comes from these two files. `.gitignore` still excludes any other
`.keras`/`.h5` file, such as `--quick` test models. Re-running the training
commands above (~5 min baseline, ~15 min augmented on a laptop CPU) overwrites
these files and gives slightly different accuracies.

## Corruption & Evaluation (Member 2)
Both models are tested on the clean CIFAR-10 test set and on 18 corrupted copies
of it (6 corruptions × 3 severities). Each corrupted test set is generated once,
deterministically (Gaussian noise uses seed 42). The **same array** goes to both
models, and labels are never changed.

| Corruption | Mild | Medium | Strong |
|---|---|---|---|
| Gaussian noise (σ) | 0.04 | 0.08 | 0.12 |
| Gaussian blur (σ, pixels) | 0.5 | 1.0 | 1.5 |
| Rotation (counter-clockwise, reflect padding) | 5° | 15° | 30° |
| Darker / Brighter (pixel shift on [0, 1]) | 0.10 | 0.25 | 0.40 |
| Low contrast (factor toward image mean) | ×0.7 | ×0.5 | ×0.3 |

```bash
python -m src.corruptions                         # checks + corruption example images
python -m scripts.run_evaluation --limit 1000 --results-dir results_smoke   # smoke test
python -m scripts.run_evaluation                  # full evaluation + all graphs (~2 min)
python -m src.plots                               # redraw graphs from saved tables
```
Outputs: `results/tables/comparison.csv`, `results/tables/per_class_*.csv`,
`results/summary.txt`, `results/figures/`, `results/confusion_matrices/`.
Details: `docs/evaluation_pipeline.md`. Presentation notes: `docs/results_talking_points.md`.

## Repository Structure
```
src/           core code (data, models, augmentations, corruptions, training, evaluation, plots)
scripts/       entry points for running experiments
results/       tables, figures, confusion matrices, training histories
saved_models/  the two final trained models (baseline.keras, augmented.keras)
docs/          report / presentation material
```

## Team Responsibilities
- **Nishant (ML / Training Lead):** data loading, CNN, augmentation, training — branch `feature/model-training`
- **Mahi (Corruption / Evaluation Lead):** corruptions, evaluation, plots — branch `feature/corruption-evaluation`

## Results
These are from a single training run per model (seed 42), evaluated on the full
10,000-image CIFAR-10 test set. No statistical significance test was performed.

### Clean test accuracy
| Model | Clean test accuracy | Best epoch | Stopped at |
|---|---:|---:|---:|
| Baseline CNN | 74.16% | 8 | 13 |
| Augmented CNN | 77.98% | 39 | 44 |

### Clean vs corrupted test accuracy
| Test condition | Baseline CNN | Augmented CNN | Difference |
|---|---:|---:|---:|
| Clean | 74.16% | 77.98% | +3.82 |
| Gaussian noise, mild (σ 0.04) | 70.68% | 77.17% | +6.49 |
| Gaussian noise, medium (σ 0.08) | 59.27% | 70.16% | +10.89 |
| Gaussian noise, strong (σ 0.12) | 45.27% | 55.95% | +10.68 |
| Gaussian blur, mild (σ 0.5 px) | 72.18% | 77.59% | +5.41 |
| Gaussian blur, medium (σ 1.0 px) | 54.11% | 62.37% | +8.26 |
| Gaussian blur, strong (σ 1.5 px) | 36.40% | 39.85% | +3.45 |
| Rotation 5° | 72.16% | 77.26% | +5.10 |
| Rotation 15° | 68.19% | 74.17% | +5.98 |
| Rotation 30° | 52.02% | 58.33% | +6.31 |
| Darker, mild (−0.10) | 73.49% | 77.40% | +3.91 |
| Darker, medium (−0.25) | 66.17% | 73.42% | +7.25 |
| Darker, strong (−0.40) | 49.80% | 62.52% | +12.72 |
| Brighter, mild (+0.10) | 73.40% | 77.65% | +4.25 |
| Brighter, medium (+0.25) | 68.16% | 75.65% | +7.49 |
| Brighter, strong (+0.40) | 54.09% | 68.04% | +13.95 |
| Low contrast, mild (×0.7) | 68.53% | 75.10% | +6.57 |
| Low contrast, medium (×0.5) | 53.26% | 62.27% | +9.01 |
| Low contrast, strong (×0.3) | 29.97% | 32.77% | +2.80 |

Difference = augmented − baseline, in percentage points.

### Key findings
- **The augmented CNN was more accurate on all 18 corrupted test sets.** It averaged
  66.54% versus 59.29% for the baseline. It also lost less accuracy relative to
  its own clean score: an average drop of 11.44 pp versus 14.87 pp.
- **Augmentation did not hurt clean accuracy.** Clean accuracy went up 3.82 pp.
- **Low contrast and blur were the most damaging corruptions** for both models.
  Brightness changes and rotation were the least damaging.
- **Accuracy fell at every severity step** for every corruption and both models.
- **The largest gains were for brightness and noise**, which overlap with the
  training augmentation. The smallest gains were for strong blur (never used in
  training) and strong low contrast (far beyond the ±20% used in training). There,
  the augmented model's lead was smaller than its clean-accuracy lead.
- **Bird, cat and dog were the hardest classes** on clean images, and cats and dogs
  were often confused with each other. **Truck, automobile and horse** lost the
  most accuracy under corruption.

Full automatic summary: `results/summary.txt`. Graphs: `results/figures/` and
`results/confusion_matrices/`.

## Related Work
- Zhong et al., "Random Erasing Data Augmentation," AAAI 2020.
- Hendrycks & Dietterich, "Benchmarking Neural Network Robustness to Common Corruptions and Perturbations," ICLR 2019.