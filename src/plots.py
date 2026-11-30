"""
Presentation-ready graphs for the corruption experiment (Member 2).

Everything except the corruption example images is drawn from the files that
src/evaluate.py saved, so graphs can be regenerated quickly (no TensorFlow,
no re-running the models):

    python -m src.plots

Figures written to results/figures/:
    corruption_overview.png          one image, every corruption at 3 severities
    corruption_examples_<name>.png   4 test images x (original, mild, medium, strong)
    clean_accuracy.png               clean accuracy, baseline vs augmented
    overall_comparison.png           both models on every condition
    augmentation_gain.png            augmented - baseline, per condition
    severity_<name>.png              accuracy vs severity, one per corruption
    severity_all.png                 all severity curves in one slide (same y-scale)
    per_class_clean.png              per-class accuracy on clean images
    per_class_drop.png               per-class average drop under corruption
Confusion matrices written to results/confusion_matrices/:
    baseline_clean.png, augmented_clean.png,
    baseline_<strong corruption>.png, augmented_<strong corruption>.png,
    confusion_matrices_2x2.png
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")  # write files, never open windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.corruptions import CORRUPTIONS, DISPLAY_NAMES, SEVERITIES, apply_corruption, describe
from src.metrics import confusion_matrix

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]

# ---- Style (colour-blind-safe pair, checked with a palette validator) ----
COLORS = {"baseline": "#2a78d6", "augmented": "#eb6834"}   # blue / orange
LABELS = {"baseline": "Baseline CNN", "augmented": "Augmented CNN"}
SURFACE = "#ffffff"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
CM_CMAP = LinearSegmentedColormap.from_list(
    "blues", ["#fcfcfb", "#cde2fb", "#86b6ef", "#2a78d6", "#184f95", "#0d366b"])
DPI = 200

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 11, "axes.titlesize": 14, "axes.titleweight": "bold",
    "axes.labelsize": 12, "axes.labelcolor": TEXT_2, "text.color": TEXT,
    "axes.edgecolor": GRID, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False,
})


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


def _pretty(param):
    """Graph-only formatting of a parameter string (CSV keeps plain ASCII)."""
    return str(param).replace("sigma=", "σ=").replace(" deg", "°")


def _condition_label(row, with_param=True):
    if row["condition"] == "clean":
        return "Clean"
    label = f"{DISPLAY_NAMES[row['condition']]} - {row['severity']}"
    return f"{label} ({_pretty(row['parameter'])})" if with_param else label


# ---------------------------------------------------------------------------
# Corruption example images (need the actual test images)
# ---------------------------------------------------------------------------
def _first_index_of(y, label):
    return int(np.flatnonzero(y == label)[0])


def plot_corruption_examples(x, y, out_dir, classes=("cat", "ship", "automobile", "horse")):
    """For each corruption: rows = sample images, columns = original/mild/medium/strong."""
    idx = [_first_index_of(y, CLASS_NAMES.index(c)) for c in classes]
    sample = x[idx]
    for name in CORRUPTIONS:
        versions = [sample] + [apply_corruption(sample, name, s) for s in SEVERITIES]
        titles = ["Original"] + [f"{s.capitalize()}\n{_pretty(describe(name, s))}" for s in SEVERITIES]
        fig, axes = plt.subplots(len(idx), 4, figsize=(7, 1.85 * len(idx) + 0.6))
        for r in range(len(idx)):
            for c in range(4):
                ax = axes[r, c]
                ax.imshow(versions[c][r], interpolation="nearest")
                ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if r == 0:
                    ax.set_title(titles[c], fontsize=11, fontweight="bold")
                if c == 0:
                    ax.set_ylabel(classes[r], fontsize=11, color=TEXT)
        fig.suptitle(f"{DISPLAY_NAMES[name]} - test-image examples", fontsize=14,
                     fontweight="bold", y=1.0)
        fig.tight_layout()
        _save(fig, os.path.join(out_dir, f"corruption_examples_{name}.png"))


def plot_corruption_overview(x, y, out_dir, cls="horse"):
    """One test image; rows = corruptions, columns = original/mild/medium/strong."""
    i = _first_index_of(y, CLASS_NAMES.index(cls))
    img = x[i:i + 1]
    names = list(CORRUPTIONS)
    fig, axes = plt.subplots(len(names), 4, figsize=(6.4, 1.75 * len(names) + 0.4))
    for r, name in enumerate(names):
        imgs = [img] + [apply_corruption(img, name, s) for s in SEVERITIES]
        for c in range(4):
            ax = axes[r, c]
            ax.imshow(imgs[c][0], interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(["Original", "Mild", "Medium", "Strong"][c], fontsize=11,
                             fontweight="bold")
            if c > 0:
                ax.set_xlabel(_pretty(describe(name, SEVERITIES[c - 1])), fontsize=9, color=TEXT_2)
            if c == 0:
                ax.set_ylabel(DISPLAY_NAMES[name], fontsize=10, color=TEXT)
    fig.suptitle(f"All test corruptions (true label stays '{cls}')", fontsize=13,
                 fontweight="bold", y=1.0)
    fig.tight_layout()
    _save(fig, os.path.join(out_dir, "corruption_overview.png"))


# ---------------------------------------------------------------------------
# Accuracy graphs (from comparison.csv)
# ---------------------------------------------------------------------------
def plot_clean_accuracy(df, out_dir):
    clean = df[df["condition"] == "clean"].iloc[0]
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for i, m in enumerate(("baseline", "augmented")):
        v = clean[f"{m}_accuracy"]
        ax.bar(i, v, width=0.55, color=COLORS[m], edgecolor=SURFACE, linewidth=2)
        ax.text(i, v + 1.5, f"{v:.2f}%", ha="center", va="bottom", fontsize=13,
                fontweight="bold", color=TEXT)
    ax.set_xticks([0, 1], [LABELS["baseline"], LABELS["augmented"]])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Test accuracy (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Clean CIFAR-10 test accuracy")
    _save(fig, os.path.join(out_dir, "clean_accuracy.png"))


def plot_overall_comparison(df, out_dir):
    labels = [_condition_label(r) for _, r in df.iterrows()]
    y = np.arange(len(df))[::-1]  # first condition at the top
    h = 0.38
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(df) + 1.5))
    for k, m in enumerate(("baseline", "augmented")):
        ax.barh(y + (h / 2 if k == 0 else -h / 2), df[f"{m}_accuracy"], height=h,
                color=COLORS[m], edgecolor=SURFACE, linewidth=1, label=LABELS[m])
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Test accuracy (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=11)
    ax.set_title("Accuracy on clean and corrupted CIFAR-10 test sets", pad=30)
    _save(fig, os.path.join(out_dir, "overall_comparison.png"))


def plot_augmentation_gain(df, out_dir):
    d = df[df["condition"] != "clean"].reset_index(drop=True)
    y = np.arange(len(d))[::-1]
    colors = [COLORS["augmented"] if v >= 0 else COLORS["baseline"] for v in d["difference"]]
    fig, ax = plt.subplots(figsize=(9, 0.4 * len(d) + 1.5))
    ax.barh(y, d["difference"], height=0.6, color=colors, edgecolor=SURFACE, linewidth=1)
    ax.axvline(0, color=TEXT_2, linewidth=1)
    for yi, v in zip(y, d["difference"]):
        ax.text(v + (0.4 if v >= 0 else -0.4), yi, f"{v:+.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=9, color=TEXT_2)
    ax.set_yticks(y, [_condition_label(r) for _, r in d.iterrows()])
    lim = max(5, np.abs(d["difference"]).max() * 1.25)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Augmented accuracy - baseline accuracy (percentage points)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Where did augmentation help?\n"
                 "(orange = augmented better, blue = baseline better)", fontsize=13)
    _save(fig, os.path.join(out_dir, "augmentation_gain.png"))


def _severity_axes(ax, df, name, title=None, show_legend=True):
    clean = df[df["condition"] == "clean"].iloc[0]
    rows = df[df["condition"] == name].set_index("severity").loc[list(SEVERITIES)]
    xt = ["Clean"] + [f"{s.capitalize()}\n{_pretty(rows.loc[s, 'parameter'])}" for s in SEVERITIES]
    x = np.arange(4)
    ends = {m: rows.loc["strong", f"{m}_accuracy"] for m in ("baseline", "augmented")}
    # Push the two end labels apart when the lines finish close together.
    gap = ends["augmented"] - ends["baseline"]
    nudge = max(0.0, (6.0 - abs(gap)) / 2) * (1 if gap >= 0 else -1)
    label_y = {"augmented": ends["augmented"] + nudge, "baseline": ends["baseline"] - nudge}
    for m in ("baseline", "augmented"):
        vals = [clean[f"{m}_accuracy"]] + list(rows[f"{m}_accuracy"])
        ax.plot(x, vals, color=COLORS[m], linewidth=2.2, marker="o", markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=LABELS[m])
        ax.annotate(f"{vals[-1]:.1f}%", (x[-1], vals[-1]), xytext=(x[-1] + 0.08, label_y[m]),
                    textcoords="data", va="center", fontsize=10, color=TEXT)
    ax.set_xticks(x, xt)
    ax.set_xlim(-0.25, 3.45)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Test accuracy (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title(title or f"Accuracy vs {DISPLAY_NAMES[name].lower()} severity")
    if show_legend:
        ax.legend(loc="lower left")


def plot_severity_curves(df, out_dir):
    names = [n for n in CORRUPTIONS if n in set(df["condition"])]
    for name in names:
        fig, ax = plt.subplots(figsize=(7, 4.8))
        _severity_axes(ax, df, name)
        _save(fig, os.path.join(out_dir, f"severity_{name}.png"))

    cols = 3
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4.3 * rows), squeeze=False)
    for ax, name in zip(axes.ravel(), names):
        _severity_axes(ax, df, name, title=DISPLAY_NAMES[name], show_legend=False)
    for ax in axes.ravel()[len(names):]:
        ax.set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=12,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Accuracy vs corruption severity (same y-scale in every panel)",
                 fontsize=15, fontweight="bold", y=1.05)
    fig.tight_layout()
    _save(fig, os.path.join(out_dir, "severity_all.png"))


# ---------------------------------------------------------------------------
# Per-class graphs (from per_class_summary.csv)
# ---------------------------------------------------------------------------
def _grouped_class_bars(pcs, cols, ylabel, title, path, ylim=None):
    x = np.arange(len(pcs))
    w = 0.38
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    for k, (m, col) in enumerate(zip(("baseline", "augmented"), cols)):
        ax.bar(x + (k - 0.5) * w, pcs[col], width=w, color=COLORS[m],
               edgecolor=SURFACE, linewidth=1, label=LABELS[m])
    ax.set_xticks(x, pcs["class"])
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_title(title, pad=28)
    _save(fig, path)


def plot_per_class(pcs, out_dir):
    _grouped_class_bars(pcs, ["baseline_clean", "augmented_clean"], "Accuracy (%)",
                        "Per-class accuracy on clean test images",
                        os.path.join(out_dir, "per_class_clean.png"), ylim=(0, 100))
    _grouped_class_bars(pcs, ["baseline_drop", "augmented_drop"],
                        "Clean - mean corrupted accuracy (pp)",
                        "Per-class accuracy drop, averaged over all corrupted test sets",
                        os.path.join(out_dir, "per_class_drop.png"))


# ---------------------------------------------------------------------------
# Confusion matrices (from predictions.npz)
# ---------------------------------------------------------------------------
def _draw_cm(ax, cm, title, vmax):
    im = ax.imshow(cm, cmap=CM_CMAP, vmin=0, vmax=vmax)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm[i, j]
            if v == 0:
                continue
            ax.text(j, i, str(v), ha="center", va="center", fontsize=7.5,
                    color="white" if v > 0.55 * vmax else TEXT)
    ax.set_xticks(range(10), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASS_NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=12)
    return im


def plot_confusion_matrices(results_dir, cm_condition):
    p_tables = os.path.join(results_dir, "tables")
    p_cms = os.path.join(results_dir, "confusion_matrices")
    data = np.load(os.path.join(p_tables, "predictions.npz"))
    keys = list(data["conditions"])
    y_true = data["y_true"].astype(np.int64)
    if cm_condition not in keys:
        raise ValueError(f"{cm_condition!r} not in saved conditions {keys}")
    vmax = np.bincount(y_true, minlength=10).max()  # same colour scale for all four

    panels = []
    for key in ("clean/none", cm_condition):
        corruption, severity = key.split("/")
        cond_txt = "clean" if corruption == "clean" else \
            f"{DISPLAY_NAMES[corruption].lower()}, {severity} ({_pretty(describe(corruption, severity))})"
        for m in ("baseline", "augmented"):
            pred = data[m][keys.index(key)].astype(np.int64)
            cm = confusion_matrix(y_true, pred)
            acc = np.trace(cm) / cm.sum() * 100
            title = f"{LABELS[m]} - {cond_txt}\naccuracy {acc:.2f}%"
            panels.append((cm, title))
            fig, ax = plt.subplots(figsize=(7, 6.2))
            im = _draw_cm(ax, cm, title, vmax)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Number of images")
            fname = f"{m}_clean.png" if corruption == "clean" else \
                f"{m}_{corruption}_{severity}.png"
            _save(fig, os.path.join(p_cms, fname))

    fig, axes = plt.subplots(2, 2, figsize=(14, 13.5), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.25, w_pad=0.25)
    for ax, (cm, title) in zip(axes.ravel(), panels):
        im = _draw_cm(ax, cm, title, vmax)
    fig.colorbar(im, ax=axes, shrink=0.6, label="Number of images")
    fig.suptitle("Confusion matrices: rows = true class, columns = predicted class "
                 "(diagonal = correct)", fontsize=14, fontweight="bold")
    _save(fig, os.path.join(p_cms, "confusion_matrices_2x2.png"))


# ---------------------------------------------------------------------------
# Everything
# ---------------------------------------------------------------------------
def make_all_plots(results_dir="results", cm_condition=None):
    """Draw every results graph from the saved tables in results_dir."""
    tables = os.path.join(results_dir, "tables")
    figures = os.path.join(results_dir, "figures")
    df = pd.read_csv(os.path.join(tables, "comparison.csv"))
    pcs = pd.read_csv(os.path.join(tables, "per_class_summary.csv"))
    if cm_condition is None:
        with open(os.path.join(tables, "run_info.json")) as f:
            cm_condition = json.load(f)["cm_condition"]

    print("Drawing result graphs...")
    plot_clean_accuracy(df, figures)
    plot_overall_comparison(df, figures)
    plot_augmentation_gain(df, figures)
    plot_severity_curves(df, figures)
    plot_per_class(pcs, figures)
    plot_confusion_matrices(results_dir, cm_condition)


def main():
    ap = argparse.ArgumentParser(description="Redraw all result graphs from saved tables.")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--cm-condition", default=None,
                    help="e.g. gaussian_noise/strong (default: the one saved in run_info.json)")
    ap.add_argument("--examples", action="store_true",
                    help="also redraw the corruption example images (loads CIFAR-10, needs TF)")
    args = ap.parse_args()
    make_all_plots(args.results_dir, args.cm_condition)
    if args.examples:
        from src.data import load_cifar10
        _, (x_test, y_test) = load_cifar10()
        out = os.path.join(args.results_dir, "figures")
        plot_corruption_overview(x_test, y_test, out)
        plot_corruption_examples(x_test, y_test, out)


if __name__ == "__main__":
    main()
