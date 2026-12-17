"""Train a model on FER2013.

Run from the project root:
    python src/train.py --debug          # quick pipeline check (2 epochs, small subset)
    python src/train.py --model baseline # full training

Each run gets its own folder in experiments/ with:
    config.json          the settings used for the run
    best_model.keras     the model with the lowest validation loss
    history.csv          loss and accuracy after every epoch
    training_curves.png  plots of loss and accuracy
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorflow import keras

from data import NUM_CLASSES, load_fer2013
from custom_model import build_custom
from models import build_baseline

MODELS = {"baseline": build_baseline, "custom": build_custom}


def parse_args():
    parser = argparse.ArgumentParser(description="Train a FER2013 model.")
    parser.add_argument("--model", default="baseline", choices=MODELS.keys())
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument("--patience", type=int, default=8,
                        help="epochs without improvement before stopping")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", action="store_true",
                        help="small subset and 2 epochs, to check the pipeline")
    return parser.parse_args()


def remove_blank_images(x, y):
    """Drop images where every pixel has the same value (no information)."""
    keep = x.reshape(len(x), -1).std(axis=1) > 0
    return x[keep], y[keep], int((~keep).sum())


def plot_history(history, path):
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
    epochs = np.arange(1, len(history) + 1)

    ax_loss.plot(epochs, history["loss"], label="train")
    ax_loss.plot(epochs, history["val_loss"], label="validation")
    ax_loss.set_title("Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.legend()

    ax_acc.plot(epochs, history["accuracy"], label="train")
    ax_acc.plot(epochs, history["val_accuracy"], label="validation")
    ax_acc.set_title("Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    if args.debug:
        args.epochs = 2

    # Same seed -> same initial weights and same data order -> reproducible runs
    keras.utils.set_random_seed(args.seed)

    # Data: official split, blank images removed from the training set only
    data = load_fer2013(debug=args.debug)
    x_train, y_train = data["train"]
    x_val, y_val = data["val"]
    x_train, y_train, removed = remove_blank_images(x_train, y_train)
    print(f"Training images: {len(x_train)} ({removed} blank removed), "
          f"validation images: {len(x_val)}")

    # One-hot labels: 3 -> [0, 0, 0, 1, 0, 0, 0]
    y_train_oh = keras.utils.to_categorical(y_train, NUM_CLASSES)
    y_val_oh = keras.utils.to_categorical(y_val, NUM_CLASSES)

    # Model
    model = MODELS[args.model]()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.lr),
        loss=keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    # Output folder for this run, e.g. experiments/baseline_20261207-1730
    run_name = f"{args.model}_{time.strftime('%Y%m%d-%H%M')}"
    if args.debug:
        run_name += "_debug"
    run_dir = Path("experiments") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    callbacks = [
        # Keep the model from the epoch with the lowest validation loss
        keras.callbacks.ModelCheckpoint(
            run_dir / "best_model.keras", monitor="val_loss", save_best_only=True
        ),
        # Stop when validation loss has not improved for `patience` epochs
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=args.patience, restore_best_weights=True
        ),
        # Save loss and accuracy after every epoch
        keras.callbacks.CSVLogger(run_dir / "history.csv"),
    ]

    start = time.time()
    model.fit(
        x_train,
        y_train_oh,
        validation_data=(x_val, y_val_oh),
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        callbacks=callbacks,
        verbose=2,
    )
    minutes = (time.time() - start) / 60

    history = pd.read_csv(run_dir / "history.csv")
    plot_history(history, run_dir / "training_curves.png")

    best = history.loc[history["val_loss"].idxmin()]
    print(f"\nTraining took {minutes:.1f} min")
    print(f"Best epoch: {int(best['epoch']) + 1}, "
          f"val_loss={best['val_loss']:.4f}, val_accuracy={best['val_accuracy']:.4f}")
    print(f"Results saved in {run_dir}")


if __name__ == "__main__":
    main()