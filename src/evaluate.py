"""
Evaluate the baseline and augmented CNNs on clean + corrupted CIFAR-10 test sets.

FAIRNESS RULE: for every test condition the corrupted test set is generated
ONCE, and that exact same array is given to BOTH models. Labels are never
changed. Models are never retrained.

Outputs (default results/ folder):
    tables/comparison.csv           one row per condition, both models' accuracy
    tables/per_class_accuracy.csv   accuracy of every class under every condition
    tables/per_class_summary.csv    per class: clean, mean corrupted, drop, gain
    tables/predictions.npz          every predicted label (lets plots be redrawn
                                    without TensorFlow or re-running models)
    tables/run_info.json            settings used for this run
    confusion_matrices/*.csv        confusion matrices (clean + one strong corruption)
    summary.txt                     automatic written answers to the project questions

Run (from the repository root):
    python -m src.evaluate                  # full 10,000-image test set
    python -m src.evaluate --limit 1000     # quick smoke test on 1,000 images
Usually you run scripts/run_evaluation.py instead, which also makes all graphs.
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from src.corruptions import (BLUR_SIGMA, BRIGHTNESS_DELTA, CONTRAST_FACTOR, DISPLAY_NAMES,
                             NOISE_SIGMA, ROTATION_DEGREES, SEED, apply_corruption,
                             describe, list_conditions)
from src.metrics import build_summary, confusion_matrix, per_class_accuracy

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]  # same order as src.data
MODEL_NAMES = ("baseline", "augmented")
DEFAULT_MODEL_PATHS = {
    "baseline": os.path.join("saved_models", "baseline.keras"),
    "augmented": os.path.join("saved_models", "augmented.keras"),
}
PREDICT_BATCH = 256


def condition_key(corruption, severity):
    """'gaussian_noise/strong', 'clean/none', ... used as a file/dict key."""
    return f"{corruption}/{severity}"


def results_paths(results_dir):
    return {
        "tables": os.path.join(results_dir, "tables"),
        "figures": os.path.join(results_dir, "figures"),
        "cms": os.path.join(results_dir, "confusion_matrices"),
        "summary": os.path.join(results_dir, "summary.txt"),
    }


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_models(paths=None):
    """Load both saved Keras models. Returns {"baseline": model, "augmented": model}."""
    from tensorflow import keras  # imported here so the rest of the file works without TF

    paths = paths or DEFAULT_MODEL_PATHS
    models = {}
    for name in MODEL_NAMES:
        path = paths[name]
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} not found. Train it (python -m src.train_{name}) or copy "
                f"Member 1's {os.path.basename(path)} into saved_models/.")
        models[name] = keras.models.load_model(path)
        print(f"Loaded {name:<9} model from {path}")
    return models


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------
def predict_labels(model, images):
    probs = model.predict(images, batch_size=PREDICT_BATCH, verbose=0)
    return np.argmax(probs, axis=1).astype(np.int64)


def evaluate_models(models, x_test, y_test, conditions=None):
    """
    Run every model on every condition.

    Returns:
        predictions: {condition_key: {model_name: predicted labels}}
    """
    conditions = conditions or list_conditions()
    predictions = {}
    for i, (corruption, severity) in enumerate(conditions, start=1):
        start = time.time()
        # Generated ONCE per condition - the same array goes to both models.
        x_cond = apply_corruption(x_test, corruption, severity)
        key = condition_key(corruption, severity)
        predictions[key] = {name: predict_labels(model, x_cond)
                            for name, model in models.items()}
        accs = "  ".join(f"{name}={np.mean(p == y_test) * 100:6.2f}%"
                         for name, p in predictions[key].items())
        print(f"[{i:2d}/{len(conditions)}] {DISPLAY_NAMES[corruption]:<15} {severity:<7}"
              f"{describe(corruption, severity):<12} {accs}   ({time.time() - start:.1f}s)")
        del x_cond
    return predictions


def build_tables(predictions, y_test):
    """Turn raw predictions into the comparison / per-class DataFrames (accuracy in %)."""
    rows, class_rows = [], []
    clean_acc = {}
    for key, preds in predictions.items():
        corruption, severity = key.split("/")
        row = {"condition": corruption, "display_name": DISPLAY_NAMES[corruption],
               "severity": severity, "parameter": describe(corruption, severity),
               "n_images": len(y_test)}
        per_class = {}
        for name in MODEL_NAMES:
            cm = confusion_matrix(y_test, preds[name])
            row[f"{name}_accuracy"] = np.trace(cm) / cm.sum() * 100
            per_class[name] = per_class_accuracy(cm) * 100
        if corruption == "clean":
            clean_acc = {n: row[f"{n}_accuracy"] for n in MODEL_NAMES}
        rows.append(row)
        for c, cls in enumerate(CLASS_NAMES):
            class_rows.append({"condition": corruption, "severity": severity,
                               "parameter": row["parameter"], "class": cls,
                               "baseline_accuracy": per_class["baseline"][c],
                               "augmented_accuracy": per_class["augmented"][c]})

    comparison = pd.DataFrame(rows)
    comparison["difference"] = comparison["augmented_accuracy"] - comparison["baseline_accuracy"]
    for name in MODEL_NAMES:
        comparison[f"{name}_drop"] = clean_acc[name] - comparison[f"{name}_accuracy"]

    per_class = pd.DataFrame(class_rows)
    per_class["difference"] = per_class["augmented_accuracy"] - per_class["baseline_accuracy"]

    # One row per class: clean accuracy, mean over all corrupted conditions, drop, gain.
    clean_pc = per_class[per_class["condition"] == "clean"].set_index("class")
    corr_pc = per_class[per_class["condition"] != "clean"].groupby("class")[
        ["baseline_accuracy", "augmented_accuracy"]].mean()
    summary = pd.DataFrame({
        "class": CLASS_NAMES,
        "baseline_clean": clean_pc.loc[CLASS_NAMES, "baseline_accuracy"].values,
        "augmented_clean": clean_pc.loc[CLASS_NAMES, "augmented_accuracy"].values,
        "baseline_corrupted_mean": corr_pc.loc[CLASS_NAMES, "baseline_accuracy"].values,
        "augmented_corrupted_mean": corr_pc.loc[CLASS_NAMES, "augmented_accuracy"].values,
    })
    summary["baseline_drop"] = summary["baseline_clean"] - summary["baseline_corrupted_mean"]
    summary["augmented_drop"] = summary["augmented_clean"] - summary["augmented_corrupted_mean"]
    summary["augmentation_gain"] = (summary["augmented_corrupted_mean"]
                                    - summary["baseline_corrupted_mean"])
    return comparison, per_class, summary


def pick_cm_condition(comparison):
    """The 'strong' corruption that hurt the BASELINE most (used for confusion matrices)."""
    strong = comparison[comparison["severity"] == "strong"]
    row = strong.loc[strong["baseline_drop"].idxmax()]
    return condition_key(row["condition"], row["severity"])


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------
def save_results(predictions, y_test, results_dir="results", cm_condition=None,
                 model_paths=None):
    """Write all tables, confusion-matrix CSVs, run info and summary.txt."""
    p = results_paths(results_dir)
    for d in (p["tables"], p["cms"]):
        os.makedirs(d, exist_ok=True)

    comparison, per_class, pc_summary = build_tables(predictions, y_test)
    cm_condition = cm_condition or pick_cm_condition(comparison)
    if cm_condition not in predictions:
        raise ValueError(f"--cm-condition {cm_condition!r} is not one of {list(predictions)}")

    comparison.round(2).to_csv(os.path.join(p["tables"], "comparison.csv"), index=False)
    per_class.round(2).to_csv(os.path.join(p["tables"], "per_class_accuracy.csv"), index=False)
    pc_summary.round(2).to_csv(os.path.join(p["tables"], "per_class_summary.csv"), index=False)

    keys = list(predictions)
    np.savez_compressed(
        os.path.join(p["tables"], "predictions.npz"),
        y_true=y_test.astype(np.int8),
        conditions=np.array(keys),
        **{name: np.stack([predictions[k][name] for k in keys]).astype(np.int8)
           for name in MODEL_NAMES})

    for key in ("clean/none", cm_condition):
        for name in MODEL_NAMES:
            cm = confusion_matrix(y_test, predictions[key][name])
            fname = f"{name}_{key.replace('/', '_')}.csv"
            pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
                os.path.join(p["cms"], fname), index_label="true \\ predicted")

    run_info = {
        "n_test_images": int(len(y_test)),
        "model_paths": model_paths or DEFAULT_MODEL_PATHS,
        "cm_condition": cm_condition,
        "noise_seed": SEED,
        "severity_settings": {
            "gaussian_noise_sigma": NOISE_SIGMA, "gaussian_blur_sigma_px": BLUR_SIGMA,
            "rotation_degrees": ROTATION_DEGREES, "brightness_delta": BRIGHTNESS_DELTA,
            "contrast_factor": CONTRAST_FACTOR},
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(p["tables"], "run_info.json"), "w") as f:
        json.dump(run_info, f, indent=2)

    # Summary is built from the SAVED (rounded) tables, so it matches the CSVs exactly.
    summary_text = build_summary(
        pd.read_csv(os.path.join(p["tables"], "comparison.csv")),
        pd.read_csv(os.path.join(p["tables"], "per_class_summary.csv")),
        cm_condition=cm_condition)
    with open(p["summary"], "w", encoding="utf-8") as f:
        f.write(summary_text)

    print(f"\nSaved tables to       {p['tables']}")
    print(f"Saved confusion CSVs  {p['cms']}")
    print(f"Saved summary to      {p['summary']}")
    return comparison, cm_condition, summary_text


def print_comparison(comparison):
    df = comparison[["display_name", "severity", "parameter", "baseline_accuracy",
                     "augmented_accuracy", "difference"]].copy()
    df.columns = ["Condition", "Severity", "Setting", "Baseline %", "Augmented %", "Diff (pp)"]
    print("\n" + df.round(2).to_string(index=False))


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate both CNNs on clean + corrupted CIFAR-10.")
    ap.add_argument("--baseline", default=DEFAULT_MODEL_PATHS["baseline"],
                    help="path to the baseline .keras model")
    ap.add_argument("--augmented", default=DEFAULT_MODEL_PATHS["augmented"],
                    help="path to the augmented .keras model")
    ap.add_argument("--limit", type=int, default=None,
                    help="use only the first N test images (smoke test; NOT for final results)")
    ap.add_argument("--no-contrast", action="store_true", help="skip the contrast corruption")
    ap.add_argument("--cm-condition", default=None,
                    help="condition for the corrupted confusion matrices, e.g. "
                         "'gaussian_noise/strong' (default: strong corruption with "
                         "the largest baseline drop)")
    ap.add_argument("--results-dir", default="results", help="where to write outputs")
    return ap.parse_args(argv)


def run(args):
    """Load data + models, evaluate, save everything. Returns (comparison, cm_condition)."""
    from src import data  # Member 1's loader (normalized to [0, 1])

    # CLASS_NAMES is copied above so tables/plots work without TensorFlow;
    # make sure the copy still matches Member 1's list.
    assert list(data.CLASS_NAMES) == CLASS_NAMES, "class order differs from src.data"
    _, (x_test, y_test) = data.load_cifar10()
    if args.limit:
        x_test, y_test = x_test[:args.limit], y_test[:args.limit]
        print(f"*** SMOKE TEST: only {len(y_test)} test images - do not report these numbers ***")

    paths = {"baseline": args.baseline, "augmented": args.augmented}
    models = load_models(paths)
    conditions = list_conditions(include_contrast=not args.no_contrast)
    print(f"\nEvaluating {len(models)} models x {len(conditions)} conditions "
          f"on {len(y_test)} test images\n")
    predictions = evaluate_models(models, x_test, y_test, conditions)
    comparison, cm_condition, summary_text = save_results(
        predictions, y_test, args.results_dir, args.cm_condition, model_paths=paths)
    print_comparison(comparison)
    print("\n" + summary_text)
    return comparison, cm_condition


if __name__ == "__main__":
    run(parse_args())
