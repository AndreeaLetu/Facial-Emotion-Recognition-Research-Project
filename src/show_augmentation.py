"""Save a figure with augmented versions of a few training images.

Run from the project root:
    python src/show_augmentation.py

The first column is the original image, the other columns are random
augmented versions of it. Saved to report/figures/augmentation_examples.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data import EMOTIONS, load_fer2013
from custom_model import build_augmentation

FIG_PATH = Path("report/figures/augmentation_examples.png")
NUM_IMAGES = 5    # rows: different faces
NUM_VERSIONS = 6  # columns after the original: augmented versions


def main():
    x_train, y_train = load_fer2013()["train"]
    rng = np.random.default_rng(0)
    idx = rng.choice(len(x_train), size=NUM_IMAGES, replace=False)

    augment = build_augmentation()

    fig, axes = plt.subplots(NUM_IMAGES, NUM_VERSIONS + 1,
                             figsize=((NUM_VERSIONS + 1) * 1.4, NUM_IMAGES * 1.5))
    for row, i in enumerate(idx):
        image = x_train[i].astype("float32")
        # Same image repeated, so every copy gets different random transformations
        batch = np.repeat(image[np.newaxis], NUM_VERSIONS, axis=0)
        # training=True turns the random layers on, as during model.fit
        augmented = augment(batch, training=True).numpy()

        versions = [image] + list(augmented)
        for col, img in enumerate(versions):
            ax = axes[row, col]
            ax.imshow(img.squeeze(), cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title("original" if col == 0 else f"aug {col}", fontsize=9)
            if col == 0:
                ax.set_ylabel(EMOTIONS[y_train[i]], rotation=0, ha="right",
                              va="center", fontsize=10)

    fig.suptitle("Data augmentation examples")
    fig.tight_layout()
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=150)
    plt.close(fig)
    print(f"Saved {FIG_PATH}")


if __name__ == "__main__":
    main()