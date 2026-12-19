"""Show which emotions the model confuses, with example images.

Run from the project root:
    python src/error_analysis.py --run experiments/custom_20261217-1330 --tta

Prints the most frequent confusions and the average confidence of correct and
wrong predictions, and saves errors_<split>.png in the run folder: one row per
frequent confusion, with the wrong predictions the model was most sure about.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from data import EMOTIONS, load_fer2013
from evaluate import load_trained_model, predict
from runs import run_faces

TOP_CONFUSIONS = 5   # rows in the figure
PER_ROW = 8          # examples per confusion


def main():
    parser = argparse.ArgumentParser(description="Error analysis for a trained model.")
    parser.add_argument("--run", required=True, help="run folder created by train.py")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--tta", action="store_true", help="flip test-time augmentation")
    args = parser.parse_args()
    run_dir = Path(args.run)

    model = load_trained_model(run_dir)
    # Evaluate on the same kind of faces the model was trained on
    x, y_true = load_fer2013(faces=run_faces(run_dir))[args.split]
    probs = predict(model, x, tta=args.tta)
    y_pred = probs.argmax(axis=1)
    confidence = probs.max(axis=1)  # probability of the predicted emotion
    correct = y_pred == y_true

    # How sure is the model when it is right and when it is wrong?
    print(f"Model: {run_dir.name}, split: {args.split}{', with TTA' if args.tta else ''}")
    print(f"Accuracy: {correct.mean():.4f}")
    print(f"Average confidence when correct: {confidence[correct].mean():.2f}")
    print(f"Average confidence when wrong:   {confidence[~correct].mean():.2f}")

    # Most frequent confusions: largest values outside the diagonal
    cm = confusion_matrix(y_true, y_pred, labels=range(len(EMOTIONS)))
    off_diagonal = cm.copy()
    np.fill_diagonal(off_diagonal, 0)
    pairs = np.dstack(np.unravel_index(np.argsort(-off_diagonal, axis=None),
                                       cm.shape))[0][:TOP_CONFUSIONS]

    print(f"\nMost frequent confusions (true -> predicted):")
    for t, p in pairs:
        share = cm[t, p] / cm[t].sum()
        print(f"  {EMOTIONS[t]:8s} -> {EMOTIONS[p]:8s} {cm[t, p]:4d} images "
              f"({share:.0%} of all {EMOTIONS[t]})")

    # Figure: for each confusion, the wrong predictions with the highest confidence
    fig, axes = plt.subplots(len(pairs), PER_ROW,
                             figsize=(PER_ROW * 1.4, len(pairs) * 1.7))
    for row, (t, p) in enumerate(pairs):
        idx = np.where((y_true == t) & (y_pred == p))[0]
        idx = idx[np.argsort(-confidence[idx])][:PER_ROW]
        for col in range(PER_ROW):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            if col < len(idx):
                i = idx[col]
                ax.imshow(x[i].squeeze(), cmap="gray", vmin=0, vmax=255)
                ax.set_title(f"p={confidence[i]:.2f}", fontsize=8)
            else:
                ax.axis("off")
        axes[row, 0].set_ylabel(f"{EMOTIONS[t]}\n-> {EMOTIONS[p]}", rotation=0,
                                ha="right", va="center", fontsize=9)
    fig.suptitle(f"Most confident errors for the most frequent confusions "
                 f"({run_dir.name}, {args.split})")
    fig.tight_layout()
    suffix = f"{args.split}_tta" if args.tta else args.split
    path = run_dir / f"errors_{suffix}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()