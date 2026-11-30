"""
Metrics and the automatic written summary (Member 2).

Pure NumPy / pandas - no TensorFlow - so tables, plots and the summary can be
regenerated from saved predictions on any machine.

    accuracy            fraction of images whose predicted class == true class
    confusion matrix    10x10 counts: row = TRUE class, column = PREDICTED class
    per-class accuracy  diagonal / row total = accuracy on the images of one class
"""

import numpy as np
import pandas as pd

from src.corruptions import CORRUPTIONS, DISPLAY_NAMES, SEVERITIES

NUM_CLASSES = 10


# ---------------------------------------------------------------------------
# Basic metrics
# ---------------------------------------------------------------------------
def accuracy(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred, num_classes=NUM_CLASSES):
    """cm[i, j] = number of images of true class i predicted as class j."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def per_class_accuracy(cm):
    """Accuracy for each true class = correct / total images of that class."""
    totals = cm.sum(axis=1)
    return np.divide(np.diag(cm), totals, out=np.zeros(len(cm)), where=totals > 0)


# ---------------------------------------------------------------------------
# Automatic summary
# ---------------------------------------------------------------------------
def _label(row):
    if row["condition"] == "clean":
        return "Clean"
    return f"{DISPLAY_NAMES[row['condition']]} ({row['severity']}, {row['parameter']})"


def _pp(x):
    """Format a difference in percentage points with sign."""
    return f"{x:+.2f} pp"


def build_summary(comparison, per_class_summary, cm_condition=None):
    """
    Answer the project questions using ONLY the numbers in the result tables.

    comparison:        DataFrame from results/tables/comparison.csv
    per_class_summary: DataFrame from results/tables/per_class_summary.csv
    Returns the summary as a string.
    """
    df = comparison.copy()
    df["label"] = df.apply(_label, axis=1)
    clean = df[df["condition"] == "clean"].iloc[0]
    corrupted = df[df["condition"] != "clean"]
    b_clean, a_clean = clean["baseline_accuracy"], clean["augmented_accuracy"]

    # Average over severities -> one number per corruption type.
    by_type = (corrupted.groupby("condition", sort=False)
               [["baseline_accuracy", "augmented_accuracy", "difference",
                 "baseline_drop", "augmented_drop"]].mean())
    by_type.index = [DISPLAY_NAMES[c] for c in by_type.index]

    L = []
    w = L.append
    w("AUTOMATIC RESULTS SUMMARY")
    w("Improving CNN Robustness to Common Image Corruptions Using Data Augmentation")
    w("=" * 78)
    w("All numbers below are computed from results/tables/comparison.csv and")
    w("results/tables/per_class_summary.csv (CIFAR-10 test set, "
      f"{int(clean['n_images'])} images per condition).")
    w("Accuracy is in percent; 'pp' = percentage points; 'drop' = clean accuracy")
    w("minus corrupted accuracy for the SAME model.")
    w("")

    # 0. Clean accuracy
    w("0. Clean test accuracy")
    w(f"   Baseline CNN : {b_clean:.2f}%")
    w(f"   Augmented CNN: {a_clean:.2f}%")
    w("")

    # 1 / 2. Worst corruption for each model
    for i, (model, col, drop) in enumerate(
            [("baseline", "baseline_accuracy", "baseline_drop"),
             ("augmented", "augmented_accuracy", "augmented_drop")], start=1):
        worst = corrupted.loc[corrupted[drop].idxmax()]
        worst_type = by_type[drop].idxmax()
        w(f"{i}. Which corruption hurt the {model} model most?")
        w(f"   Single condition: {worst['label']} -> {worst[col]:.2f}% "
          f"(drop of {worst[drop]:.2f} pp from clean).")
        w(f"   Averaged over its 3 severities: {worst_type} "
          f"(mean drop {by_type.loc[worst_type, drop]:.2f} pp).")
        w(f"   Ranking by mean drop: " + ", ".join(
            f"{name} {v:.1f}" for name, v in by_type[drop].sort_values(ascending=False).items()))
        w("")

    # 3. Severity trend
    w("3. Did increased severity lower accuracy?")
    all_monotonic = True
    for name in CORRUPTIONS:
        rows = df[df["condition"] == name].set_index("severity")
        if rows.empty:
            continue
        for model, col in (("Baseline", "baseline_accuracy"), ("Augmented", "augmented_accuracy")):
            seq = [clean[col]] + [rows.loc[s, col] for s in SEVERITIES]
            mono = all(a >= b for a, b in zip(seq, seq[1:]))
            all_monotonic &= mono
            w(f"   {DISPLAY_NAMES[name]:<15} {model:<9}: "
              + " -> ".join(f"{v:.1f}" for v in seq)
              + ("   (decreases every step)" if mono else "   (NOT strictly decreasing)"))
    w("   (sequence = clean -> mild -> medium -> strong)")
    w("   Overall: " + ("yes - for every corruption and both models, each higher severity "
                        "gave lower (or equal) accuracy." if all_monotonic else
                        "mostly, but not in every case - see the rows marked NOT above."))
    w("")

    # 4. Benefit of augmentation
    best = corrupted.loc[corrupted["difference"].idxmax()]
    worst = corrupted.loc[corrupted["difference"].idxmin()]
    w("4. Which corruption benefited most from augmentation?")
    w(f"   Single condition: {best['label']}: augmented - baseline = {_pp(best['difference'])} "
      f"({best['baseline_accuracy']:.2f}% -> {best['augmented_accuracy']:.2f}%).")
    w(f"   Averaged by type: {by_type['difference'].idxmax()} "
      f"({_pp(by_type['difference'].max())}).")
    w("   Mean gain by type: " + ", ".join(
        f"{name} {_pp(v)}" for name, v in by_type["difference"].sort_values(ascending=False).items()))
    w(f"   Smallest gain / largest loss: {worst['label']} ({_pp(worst['difference'])}).")
    w("")

    # 5. Clean accuracy
    diff_clean = a_clean - b_clean
    w("5. Did augmentation hurt clean accuracy?")
    if diff_clean >= 0:
        w(f"   No. Clean accuracy changed by {_pp(diff_clean)} "
          f"({b_clean:.2f}% -> {a_clean:.2f}%).")
    else:
        w(f"   Yes, slightly. Clean accuracy changed by {_pp(diff_clean)} "
          f"({b_clean:.2f}% -> {a_clean:.2f}%).")
    w("")

    # 6. Classes
    pcs = per_class_summary.set_index("class")
    w("6. Which classes were most vulnerable?")
    w("   Hardest on CLEAN images (lowest accuracy):")
    for model in ("baseline", "augmented"):
        s = pcs[f"{model}_clean"].sort_values()
        w(f"     {model:<9}: " + ", ".join(f"{c} {v:.1f}%" for c, v in s.head(3).items()))
    w("   Largest average drop under corruption (clean - mean corrupted):")
    for model in ("baseline", "augmented"):
        s = pcs[f"{model}_drop"].sort_values(ascending=False)
        w(f"     {model:<9}: " + ", ".join(f"{c} {v:.1f} pp" for c, v in s.head(3).items()))
    gain = pcs["augmentation_gain"].sort_values(ascending=False)
    w("   Classes that gained most from augmentation (mean corrupted accuracy):")
    w("     " + ", ".join(f"{c} {_pp(v)}" for c, v in gain.head(3).items()))
    if {"cat", "dog"} <= set(pcs.index):
        rank = pcs["baseline_clean"].rank().astype(int)
        w(f"   Cats and dogs: baseline clean accuracy cat {pcs.loc['cat', 'baseline_clean']:.1f}% "
          f"(rank {rank['cat']}/10 from worst), dog {pcs.loc['dog', 'baseline_clean']:.1f}% "
          f"(rank {rank['dog']}/10).")
    if cm_condition:
        w(f"   Confusion matrices for clean data and for '{cm_condition}' are in "
          "results/confusion_matrices/.")
    w("")

    # 7. Overall
    b_mean, a_mean = corrupted["baseline_accuracy"].mean(), corrupted["augmented_accuracy"].mean()
    b_drop, a_drop = corrupted["baseline_drop"].mean(), corrupted["augmented_drop"].mean()
    wins = int((corrupted["difference"] > 0).sum())
    n = len(corrupted)
    w("7. Was the augmented CNN more robust overall?")
    w(f"   Mean accuracy over all {n} corrupted conditions: baseline {b_mean:.2f}%, "
      f"augmented {a_mean:.2f}% ({_pp(a_mean - b_mean)}).")
    w(f"   Augmented was more accurate in {wins} of {n} corrupted conditions.")
    w(f"   Mean drop from each model's own clean accuracy: baseline {b_drop:.2f} pp, "
      f"augmented {a_drop:.2f} pp.")
    higher = a_mean > b_mean
    smaller_drop = a_drop < b_drop
    if higher and smaller_drop:
        verdict = ("Yes on both measures: higher accuracy on corrupted images AND a smaller "
                   "drop relative to its own clean accuracy.")
    elif higher:
        verdict = ("Partly: the augmented model is more accurate on corrupted images, but its "
                   "drop from clean accuracy is not smaller, so part of the advantage comes from "
                   "its higher clean accuracy rather than extra robustness.")
    elif smaller_drop:
        verdict = ("Partly: the augmented model loses less accuracy relative to its own clean "
                   "score, but it is not more accurate on corrupted images on average.")
    else:
        verdict = "No: on these test sets augmentation did not improve robustness on average."
    w(f"   Answer: {verdict}")
    w("")

    w("Caveats")
    w("   - One training run per model (seed 42) and one fixed corrupted copy of the")
    w("     test set per condition. No statistical significance test was performed,")
    w("     so differences of about 1 pp or less should be treated as inconclusive.")
    w("   - The augmented model was trained with rotation (+/-15 deg), brightness")
    w("     (+/-0.2), contrast (+/-20%) and light noise (sigma 0.03). Those corruptions")
    w("     overlap with its training; blur did not appear in training at all.")
    w("   - Gains on 'unseen' corruptions (blur, and levels beyond the training range)")
    w("     are the fairest evidence of general robustness.")
    return "\n".join(L) + "\n"
