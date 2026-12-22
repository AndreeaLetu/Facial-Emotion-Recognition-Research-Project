"""Make the report's bar charts with matplotlib.

Run from the project root:
    python src/report_figures.py

Saves to report/figures/ (each as .png for documents and .pdf for LaTeX):
    class_distribution_bars   training images per emotion (Fig. 1)
    f1_per_emotion            test F1-score per emotion for each model (Fig. 3)

The numbers are read from the project, not typed in:
    class counts       from the training split (load_fer2013)
    F1 per emotion     from the metrics files written by evaluate.py and ensemble.py

By default the newest matching run folders in experiments/ are used; they can
be given explicitly:
    python src/report_figures.py --baseline experiments/baseline_20261207-1012 \
        --custom experiments/custom_20261217-1330 \
        --ensemble experiments/ensemble_test_tta_20261222-1236
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import EMOTIONS, class_counts, load_fer2013

OUT_DIR = Path("report/figures")
WIDTH = 3.5          # inches: one column of an IEEE page
GRAY = "#b8b8b8"
BLUE = "#3b6fc9"
GREEN = "#2e9e4f"

plt.rcParams.update({
    "font.family": "serif",      # matches the LaTeX text
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def newest(pattern):
    """Newest folder in experiments/ matching a pattern, or None."""
    folders = sorted(Path("experiments").glob(pattern))
    return folders[-1] if folders else None


def f1_scores(metrics_file):
    """F1-score per emotion, in the order of EMOTIONS, from a metrics .json file."""
    with open(metrics_file) as f:
        per_class = json.load(f)["per_class"]
    return np.array([per_class[e]["f1-score"] for e in EMOTIONS])


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{name}.{ext}")
    plt.close(fig)
    print(f"Saved {OUT_DIR / name}.png and .pdf")


def plot_class_distribution(counts):
    """Horizontal bars, largest class on top; the rarest class highlighted."""
    order = np.argsort(counts)  # smallest first = bottom of the chart
    names = [EMOTIONS[i] for i in order]
    values = counts[order]
    colors = [BLUE if i == order[0] else GRAY for i in order]

    fig, ax = plt.subplots(figsize=(WIDTH, 2.3))
    bars = ax.barh(names, values, color=colors, height=0.65)
    ax.bar_label(bars, labels=[f"{v:,}" for v in values], padding=3, fontsize=7)
    ax.set_xlabel("Training images")
    ax.set_xlim(0, values.max() * 1.15)
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(axis="y", length=0)
    save(fig, "class_distribution_bars")


def plot_f1(series):
    """Grouped horizontal bars: one group per emotion, one bar per model.

    series: list of (label, color, F1 array). Emotions are sorted by the F1 of
    the last model, best on top.
    """
    order = np.argsort(series[-1][2])  # worst first = bottom of the chart
    y = np.arange(len(EMOTIONS))
    height = 0.8 / len(series)

    fig, ax = plt.subplots(figsize=(WIDTH, 3.4))
    for k, (label, color, f1) in enumerate(series):
        # first model at the bottom of each group, last model on top
        offsets = y + (k - (len(series) - 1) / 2) * height
        bars = ax.barh(offsets, f1[order], height=height * 0.92, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in f1[order]], padding=2, fontsize=6)

    ax.set_yticks(y, [EMOTIONS[i] for i in order])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("F1-score (test set)")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=len(series), frameon=False, fontsize=7)
    save(fig, "f1_per_emotion")


def main():
    parser = argparse.ArgumentParser(description="Make the report's bar charts.")
    parser.add_argument("--baseline", help="baseline run folder (uses metrics_test.json)")
    parser.add_argument("--custom", help="custom CNN run folder (uses metrics_test_tta.json)")
    parser.add_argument("--ensemble", help="ensemble folder from ensemble.py on the test set")
    args = parser.parse_args()

    # Fig. 1: class distribution of the training split (before removing blank images)
    _, y_train = load_fer2013()["train"]
    plot_class_distribution(class_counts(y_train))

    # Fig. 3: F1 per emotion on the test set
    baseline = Path(args.baseline) if args.baseline else newest("baseline_*")
    custom = Path(args.custom) if args.custom else newest("custom_2*")  # plain custom run
    ensemble = Path(args.ensemble) if args.ensemble else newest("ensemble_test_tta_*")

    series = []
    for label, color, folder, file in [
        ("Baseline", GRAY, baseline, "metrics_test.json"),
        ("Custom CNN + TTA", BLUE, custom, "metrics_test_tta.json"),
        ("Ensemble of 4 + TTA", GREEN, ensemble, "metrics.json"),
    ]:
        if folder is None or not (folder / file).exists():
            print(f"Skipped {label}: no {file} found"
                  f"{'' if folder is None else ' in ' + str(folder)}")
            continue
        print(f"{label:22s} {folder / file}")
        series.append((label, color, f1_scores(folder / file)))

    if series:
        plot_f1(series)


if __name__ == "__main__":
    main()