"""Train a model on FER2013.

Run from the project root:
    python src/train.py --model custom --debug   # quick check: 2 epochs, small subset
    python src/train.py --model baseline         # full training, baseline settings
    python src/train.py --model custom           # full training, custom CNN settings

Default settings for each model are in PRESETS; any of them can be overridden,
e.g. python src/train.py --model custom --epochs 60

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

from data import EMOTIONS, NUM_CLASSES, load_fer2013
from runs import build_model, load_trained_model

MODELS = ["baseline", "custom"]

# Default training settings for each model. Any of them can be changed
# from the command line, e.g. --epochs 60 or --optimizer adam.
PRESETS = {
    "baseline": {"optimizer": "adam", "lr": 1e-3, "batch_size": 64,
                 "epochs": 50, "patience": 8, "reduce_lr_patience": 0},
    "custom": {"optimizer": "nadam", "lr": 1e-3, "batch_size": 32,
               "epochs": 100, "patience": 15, "reduce_lr_patience": 5},
}

OPTIMIZERS = {"adam": keras.optimizers.Adam, "nadam": keras.optimizers.Nadam}


def parse_args():
    parser = argparse.ArgumentParser(description="Train a FER2013 model.")
    parser.add_argument("--model", default="baseline", choices=MODELS)
    parser.add_argument("--optimizer", choices=OPTIMIZERS.keys())
    parser.add_argument("--lr", type=float, help="initial learning rate")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int, help="maximum number of epochs")
    parser.add_argument("--patience", type=int,
                        help="epochs without improvement before stopping")
    parser.add_argument("--reduce-lr-patience", type=int,
                        help="epochs without improvement before halving the "
                             "learning rate (0 = never)")
    parser.add_argument("--label-smoothing", type=float, default=0.0,
                        help="label smoothing factor, e.g. 0.1 (0 = off)")
    parser.add_argument("--class-weights", action="store_true",
                        help="weight the loss so that every emotion counts equally "
                             "(balanced class weights)")
    parser.add_argument("--faces", default="original", choices=["original", "mtcnn"],
                        help="train on the original images or on the faces "
                             "cropped by extensions/mtcnn/face_crop.py")
    parser.add_argument("--init-from",
                        help="run folder whose trained weights to start from (fine-tuning)")
    parser.add_argument("--no-augment", action="store_true",
                        help="train the custom CNN without the augmentation layer")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", action="store_true",
                        help="small subset and 2 epochs, to check the pipeline")
    args = parser.parse_args()

    # Settings not given on the command line come from the model's preset
    for key, value in PRESETS[args.model].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


class LogLearningRate(keras.callbacks.Callback):
    """Add the learning rate used in each epoch to the logged values."""

    def on_epoch_end(self, epoch, logs=None):
        lr = self.model.optimizer.learning_rate
        logs["learning_rate"] = float(keras.ops.convert_to_numpy(lr))


def remove_blank_images(x, y):
    """Drop images where every pixel has the same value (no information)."""
    keep = x.reshape(len(x), -1).std(axis=1) > 0
    return x[keep], y[keep], int((~keep).sum())


def plot_history(history, path):
    show_lr = "learning_rate" in history and history["learning_rate"].nunique() > 1
    fig, axes = plt.subplots(1, 3 if show_lr else 2, figsize=(16 if show_lr else 11, 4))
    ax_loss, ax_acc = axes[0], axes[1]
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

    if show_lr:
        axes[2].plot(epochs, history["learning_rate"])
        axes[2].set_yscale("log")
        axes[2].set_title("Learning rate")
        axes[2].set_xlabel("Epoch")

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
    data = load_fer2013(debug=args.debug, faces=args.faces)
    x_train, y_train = data["train"]
    x_val, y_val = data["val"]
    x_train, y_train, removed = remove_blank_images(x_train, y_train)
    print(f"Settings: {args.optimizer}, lr={args.lr}, batch={args.batch_size}, "
          f"max epochs={args.epochs}, patience={args.patience}, "
          f"reduce_lr_patience={args.reduce_lr_patience}, "
          f"label_smoothing={args.label_smoothing}, "
          f"augment={args.model == 'custom' and not args.no_augment}, "
          f"faces={args.faces}, class_weights={args.class_weights}")
    print(f"Training images: {len(x_train)} ({removed} blank removed), "
          f"validation images: {len(x_val)}")

    # Balanced class weights: total / (number of classes * images of the class)
    class_weight = None
    if args.class_weights:
        counts = np.bincount(y_train, minlength=NUM_CLASSES)
        weights = len(y_train) / (NUM_CLASSES * counts)
        class_weight = {i: float(w) for i, w in enumerate(weights)}
        print("Class weights: " + ", ".join(
            f"{EMOTIONS[i]} {w:.2f}" for i, w in class_weight.items()))

    # One-hot labels: 3 -> [0, 0, 0, 1, 0, 0, 0]
    y_train_oh = keras.utils.to_categorical(y_train, NUM_CLASSES)
    y_val_oh = keras.utils.to_categorical(y_val, NUM_CLASSES)

    # Model
    if args.init_from:
        # Fine-tuning: start from the weights of an earlier run
        model = load_trained_model(args.init_from, augment=not args.no_augment)
        print(f"Starting from the weights of {args.init_from}")
    else:
        model = build_model(args.model, augment=not args.no_augment)
    model.compile(
        optimizer=OPTIMIZERS[args.optimizer](learning_rate=args.lr),
        loss=keras.losses.CategoricalCrossentropy(
            label_smoothing=args.label_smoothing
        ),
        metrics=["accuracy"],
    )

    # Output folder for this run, e.g. experiments/baseline_20261207-1730
    run_name = args.model
    if args.label_smoothing > 0:
        run_name += f"_ls{args.label_smoothing}"
    if args.class_weights:
        run_name += "_cw"
    if args.faces == "mtcnn":
        run_name += "_mtcnn"
    if args.init_from:
        run_name += "_ft"
    if args.no_augment:
        run_name += "_noaug"
    run_name += f"_{time.strftime('%Y%m%d-%H%M')}"
    if args.debug:
        run_name += "_debug"
    run_dir = Path("experiments") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    callbacks = [
        LogLearningRate(),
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
    if args.reduce_lr_patience > 0:
        # Halve the learning rate when validation loss stops improving
        callbacks.append(keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=args.reduce_lr_patience,
            min_lr=1e-6, verbose=1,
        ))

    start = time.time()
    model.fit(
        x_train,
        y_train_oh,
        validation_data=(x_val, y_val_oh),
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        class_weight=class_weight,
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