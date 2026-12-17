"""Evaluate a trained model on FER2013.

Run from the project root:
    python src/evaluate.py --run experiments/baseline_20261207-1713
    python src/evaluate.py --run experiments/baseline_20261207-1713 --split val
    python src/evaluate.py --run experiments/custom_20261217-1330 --split val --tta

Results are saved in the run folder (with a _tta suffix when --tta is used):
    metrics_<split>.json            accuracy, macro-F1 and per-class scores
    confusion_matrix_<split>.png    counts and row-normalized percentages
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from custom_model import build_custom
from data import EMOTIONS, load_fer2013
from models import build_baseline

MODELS = {"baseline": build_baseline, "custom": build_custom}


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained FER2013 model.")
    parser.add_argument("--run", required=True, help="run folder created by train.py")
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--tta", action="store_true",
                        help="test-time augmentation: average the predictions "
                             "for each image and its mirror image")
    return parser.parse_args()


def predict(model, x, tta=False):
    """Probabilities for the 7 emotions, optionally with flip TTA."""
    probs = model.predict(x, batch_size=256, verbose=0)
    if tta:
        # Mirror every image left-right (axis 2 is the width) and average
        x_flipped = np.flip(x, axis=2)
        probs_flipped = model.predict(x_flipped, batch_size=256, verbose=0)
        probs = (probs + probs_flipped) / 2
    return probs


def plot_confusion_matrix(cm, path, title):
    # Each row divided by its total: the share of each true emotion
    # that was predicted as each emotion (the diagonal is the recall).
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, matrix, fmt, subtitle in [
        (axes[0], cm, "d", "Counts"),
        (axes[1], cm_norm, ".0%", "Normalized by true class"),
    ]:
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(EMOTIONS)):
            for j in range(len(EMOTIONS)):
                color = "white" if cm_norm[i, j] > 0.5 else "black"
                ax.text(j, i, format(matrix[i, j], fmt), ha="center", va="center",
                        color=color, fontsize=9)
        ax.set_xticks(range(len(EMOTIONS)), EMOTIONS, rotation=45, ha="right")
        ax.set_yticks(range(len(EMOTIONS)), EMOTIONS)
        ax.set_xlabel("Predicted emotion")
        ax.set_ylabel("True emotion")
        ax.set_title(subtitle)
    fig.colorbar(im, ax=axes, fraction=0.025)
    fig.suptitle(title)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def load_trained_model(run_dir):
    """Rebuild the architecture from the code and load the trained weights.

    The model name is read from the run's config.json. Rebuilding from code
    avoids a Keras bug where some augmentation layers (RandomShear) cannot be
    re-created from the saved model file.
    """
    with open(run_dir / "config.json") as f:
        model_name = json.load(f)["model"]
    model = MODELS[model_name]()
    model.load_weights(run_dir / "best_model.keras")
    return model


def main():
    args = parse_args()
    run_dir = Path(args.run)

    model = load_trained_model(run_dir)
    x, y_true = load_fer2013()[args.split]

    # Probabilities for the 7 emotions -> index of the most probable one
    probs = predict(model, x, tta=args.tta)
    y_pred = probs.argmax(axis=1)
    suffix = f"{args.split}_tta" if args.tta else args.split

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    report = classification_report(
        y_true, y_pred, target_names=EMOTIONS, digits=3, output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=range(len(EMOTIONS)))

    print(f"Model: {run_dir.name}, split: {args.split} ({len(y_true)} images)"
          f"{', with TTA' if args.tta else ''}\n")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=EMOTIONS, digits=3,
                                zero_division=0))

    metrics = {
        "split": args.split,
        "tta": args.tta,
        "num_images": int(len(y_true)),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": {e: report[e] for e in EMOTIONS},
        "confusion_matrix": cm.tolist(),
    }
    with open(run_dir / f"metrics_{suffix}.json", "w") as f:
        json.dump(metrics, f, indent=2)

    plot_confusion_matrix(
        cm,
        run_dir / f"confusion_matrix_{suffix}.png",
        f"{run_dir.name} on {suffix}: accuracy {accuracy:.1%}, macro-F1 {macro_f1:.3f}",
    )
    print(f"Saved metrics_{suffix}.json and confusion_matrix_{suffix}.png in {run_dir}")


if __name__ == "__main__":
    main()