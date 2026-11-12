"""Stage 1: data exploration for FER2013.

Run from the project root:
    python src/explore.py

Prints the class distribution and basic data quality checks, and saves the
figures used in the report to report/figures/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files without opening windows
import matplotlib.pyplot as plt
import numpy as np

from data import EMOTIONS, NUM_CLASSES, class_counts, load_fer2013

FIG_DIR = Path("report/figures")
SPLIT_TITLES = {"train": "Training", "val": "Validation (PublicTest)", "test": "Test (PrivateTest)"}


def print_distribution(data):
    counts = {split: class_counts(y) for split, (_, y) in data.items()}

    print("\nClass distribution")
    print(f"{'emotion':10s}" + "".join(f"{s:>16s}" for s in data))
    for i, emotion in enumerate(EMOTIONS):
        row = f"{emotion:10s}"
        for split in data:
            c = counts[split][i]
            row += f"{c:>8d} ({100 * c / counts[split].sum():4.1f}%)"
        print(row)
    print(f"{'total':10s}" + "".join(f"{counts[s].sum():>8d}        " for s in data))

    train = counts["train"]
    print(
        f"\nImbalance ratio in training (largest / smallest class): "
        f"{train.max() / train.min():.1f}x "
        f"({EMOTIONS[train.argmax()]} vs {EMOTIONS[train.argmin()]})"
    )
    return counts


def plot_distribution(counts):
    fig, axes = plt.subplots(1, len(counts), figsize=(15, 4))
    for ax, (split, c) in zip(axes, counts.items()):
        bars = ax.bar(EMOTIONS, c, color="#4C72B0")
        ax.bar_label(bars, fontsize=8)
        ax.set_title(SPLIT_TITLES[split])
        ax.set_ylabel("Number of images")
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("FER2013 class distribution")
    fig.tight_layout()
    path = FIG_DIR / "class_distribution.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def plot_samples(x, y, per_class=8, seed=42):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(NUM_CLASSES, per_class, figsize=(per_class * 1.2, NUM_CLASSES * 1.3))
    for row, emotion in enumerate(EMOTIONS):
        idx = rng.choice(np.where(y == row)[0], size=per_class, replace=False)
        for col, i in enumerate(idx):
            ax = axes[row, col]
            ax.imshow(x[i].squeeze(), cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(emotion, rotation=0, ha="right", va="center", fontsize=10)
    fig.suptitle("Random training samples per emotion")
    fig.tight_layout()
    path = FIG_DIR / "samples_per_class.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def check_quality(data):
    print("\nData quality checks")
    for split, (x, _) in data.items():
        flat = x.reshape(len(x), -1)
        constant = int((flat.std(axis=1) == 0).sum())
        print(
            f"{split:5s} pixel range=[{x.min()}, {x.max()}] "
            f"mean={x.mean():.1f} std={x.std():.1f} "
            f"constant (blank) images={constant}"
        )


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    data = load_fer2013()
    for split, (x, y) in data.items():
        print(f"{split:5s} images={x.shape} labels={y.shape}")

    counts = print_distribution(data)
    check_quality(data)
    plot_distribution(counts)
    plot_samples(*data["train"])


if __name__ == "__main__":
    main()