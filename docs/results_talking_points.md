# Results & Presentation Talking Points

All numbers come from `results/tables/comparison.csv` and `results/summary.txt`.
They were produced by `python -m scripts.run_evaluation` on the full CIFAR-10 test
set (10,000 images per condition). Models: `saved_models/baseline.keras` and
`saved_models/augmented.keras`, both trained with the repo code (seed 42, same
45,000 / 5,000 split). Each model was trained once, and no significance test was run.

## Headline numbers

| Test condition | Setting | Baseline | Augmented | Diff (pp) |
|---|---|---:|---:|---:|
| Clean | none | 74.16% | 77.98% | +3.82 |
| Gaussian noise, mild | σ = 0.04 | 70.68% | 77.17% | +6.49 |
| Gaussian noise, medium | σ = 0.08 | 59.27% | 70.16% | +10.89 |
| Gaussian noise, strong | σ = 0.12 | 45.27% | 55.95% | +10.68 |
| Gaussian blur, mild | σ = 0.5 px | 72.18% | 77.59% | +5.41 |
| Gaussian blur, medium | σ = 1.0 px | 54.11% | 62.37% | +8.26 |
| Gaussian blur, strong | σ = 1.5 px | 36.40% | 39.85% | +3.45 |
| Rotation, mild | 5° | 72.16% | 77.26% | +5.10 |
| Rotation, medium | 15° | 68.19% | 74.17% | +5.98 |
| Rotation, strong | 30° | 52.02% | 58.33% | +6.31 |
| Darker, mild | −0.10 | 73.49% | 77.40% | +3.91 |
| Darker, medium | −0.25 | 66.17% | 73.42% | +7.25 |
| Darker, strong | −0.40 | 49.80% | 62.52% | +12.72 |
| Brighter, mild | +0.10 | 73.40% | 77.65% | +4.25 |
| Brighter, medium | +0.25 | 68.16% | 75.65% | +7.49 |
| Brighter, strong | +0.40 | 54.09% | 68.04% | +13.95 |
| Low contrast, mild | ×0.7 | 68.53% | 75.10% | +6.57 |
| Low contrast, medium | ×0.5 | 53.26% | 62.27% | +9.01 |
| Low contrast, strong | ×0.3 | 29.97% | 32.77% | +2.80 |

**Average over the 18 corrupted sets:** baseline 59.29%, augmented 66.54% (+7.25 pp).
**Average drop from each model's own clean accuracy:** baseline 14.87 pp, augmented 11.44 pp.

## Answers to our research questions

1. **Does augmentation improve robustness?** Yes, on these test sets. The augmented
   CNN was more accurate on **all 18** corrupted sets. It also lost less accuracy
   relative to its own clean score: an average drop of 11.4 pp versus 14.9 pp.
2. **How much does corruption hurt?** It depends on the type and strength. Mild
   corruptions cost the baseline under 6 pp (0.7–5.6). Strong ones cost 20–44 pp.
3. **Which corruption hurts most?** **Low contrast**, then **blur**, for both models.
   Strong low contrast (×0.3) cuts the baseline from 74.2% to 30.0%. Brightness changes
   and rotation hurt the least.
4. **Does higher severity mean lower accuracy?** Yes. For every corruption and both
   models, accuracy drops at each step from clean to mild, medium and strong.
5. **Does augmentation hurt clean accuracy?** No. It *raised* clean accuracy by
   3.8 pp (74.16% to 77.98%), probably because augmentation also reduces overfitting.
   The baseline stopped early at epoch 13; the augmented model trained until epoch 44.
6. **Which classes are most vulnerable?** On clean images, **bird, cat and dog**
   are hardest for the baseline (55.9%, 56.9%, 57.8%). Cat and dog confuse each other
   most: 188 dogs are called "cat" by the baseline. Under corruption, **truck,
   automobile and horse** lose the most accuracy. Augmentation helped dog (+17.8 pp),
   automobile (+16.4 pp) and bird (+14.1 pp) the most.

## The important nuance (say this; professors like it)

Augmentation helped most where the corruption **resembled the training
augmentation**. It helped least at the **extreme, never-seen** levels:

* Biggest gains: strong brightness (+13–14 pp) and noise (+10–11 pp). Training
  included brightness ±0.2 and light noise (σ 0.03), and the benefit **carried over
  to stronger levels than training used**.
* Rotation 15°, which is inside the ±15° training range: the augmented model drops
  only 3.8 pp, versus 6.0 pp for the baseline.
* **Strong blur** (never in training) and **strong low contrast** (far beyond the
  ±20% in training): the lead shrinks to +3.5 and +2.8 pp, which is *smaller* than
  the +3.8 pp clean lead. Measured as drop from its own clean score, the augmented
  model loses about as much as the baseline here (blur: 38.1 vs 37.8 pp; contrast:
  45.2 vs 44.2 pp). So at those extremes its advantage comes from its higher
  starting accuracy, not from extra robustness.
* Medium blur is a middle case. Blur is unseen, yet the augmented model drops less
  (15.6 vs 20.1 pp), so some robustness does carry over to a new corruption type.

This matches what our intermediate report predicted: no single augmentation
protects against every corruption, so it matters which training transformations
match which test corruption.

## Reading the confusion matrices (`confusion_matrices_2x2.png`)

* **Clean (top row):** a strong diagonal for both models. The largest off-diagonal
  cells are cat↔dog, automobile↔truck and deer↔horse, which are visually similar pairs.
* **Strong low contrast (bottom row):** the diagonal collapses, and each model
  starts dumping images into a few "default" classes. The baseline labels about
  4,150 of the 10,000 images **deer**. The augmented model mostly picks **bird**
  (about 2,900), then **cat** and **ship** (about 1,800 and 1,700). Washed-out grey images lose the colour and edge cues
  the network relies on. Vehicles almost disappear: truck is correct only 4 times
  (baseline) and 9 times (augmented) out of 1,000.
* This also explains a quirk in `per_class_drop.png`: deer seems "robust" for the
  baseline partly because the baseline predicts deer for everything when images
  are washed out.

## Limitations to mention

* One training run per model and one random seed. No statistical significance
  test, so differences of about 1 pp or less are not reliable.
* The corruptions are synthetic and applied to 32×32 images. Real-world
  corruptions can be more complex.
* The clean accuracies differ slightly from the earlier README numbers (74.72% and
  78.48%) because both models were retrained. All final results use the models
  listed above.

## Slide suggestions

1. `results/figures/corruption_overview.png`: what the corruptions look like.
2. `results/figures/clean_accuracy.png`: augmentation did not hurt clean accuracy.
3. `results/figures/severity_all.png`: the main result in one slide.
4. `results/figures/augmentation_gain.png`: where augmentation helped most and least.
5. `results/confusion_matrices/confusion_matrices_2x2.png`: what breaks under corruption.
6. `results/figures/per_class_drop.png`: which classes are fragile.
