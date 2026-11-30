"""
One command for the whole corruption experiment (Member 2):

    1. load CIFAR-10 test set + both saved models
    2. build each corrupted test set ONCE and evaluate BOTH models on it
    3. save tables, confusion-matrix CSVs, predictions and results/summary.txt
    4. draw every graph + confusion matrix + corruption example images

Run from the repository root:
    python -m scripts.run_evaluation                 # final results (10,000 images)
    python -m scripts.run_evaluation --limit 1000    # quick smoke test
Options are the same as src/evaluate.py (--baseline, --augmented, --no-contrast,
--cm-condition, --results-dir).
"""

import os
import time

from src.evaluate import parse_args, run
from src.plots import make_all_plots, plot_corruption_examples, plot_corruption_overview


def main():
    args = parse_args()
    start = time.time()

    _, cm_condition = run(args)

    make_all_plots(args.results_dir, cm_condition)

    from src.data import load_cifar10
    _, (x_test, y_test) = load_cifar10()
    figures = os.path.join(args.results_dir, "figures")
    plot_corruption_overview(x_test, y_test, figures)
    plot_corruption_examples(x_test, y_test, figures)

    print(f"\nDone in {time.time() - start:.0f}s. Results are in '{args.results_dir}/'.")


if __name__ == "__main__":
    main()
