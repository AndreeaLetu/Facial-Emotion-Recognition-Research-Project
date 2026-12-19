"""Build models and load trained runs from experiments/."""

import json
from pathlib import Path

from custom_model import build_custom
from models import build_baseline


def load_config(run_dir):
    """Settings of a run, from its config.json."""
    with open(Path(run_dir) / "config.json") as f:
        return json.load(f)


def run_faces(run_dir):
    """Which faces a run was trained on: "original" or "mtcnn"."""
    return load_config(run_dir).get("faces", "original")


def build_model(name, augment=True):
    """Build a model by name; augment only applies to the custom CNN."""
    if name == "custom":
        return build_custom(augment=augment)
    return build_baseline()


def copy_weights(src, dst):
    """Copy weights between two models that differ only in the augmentation layer."""
    src_layers = [l for l in src.layers if l.weights and l.name != "augmentation"]
    dst_layers = [l for l in dst.layers if l.weights and l.name != "augmentation"]
    for s, d in zip(src_layers, dst_layers, strict=True):
        d.set_weights(s.get_weights())


def load_trained_model(run_dir, augment=None):
    """Rebuild a run's model from code and load its trained weights.

    The model name and whether it had augmentation are read from config.json.
    Rebuilding from code avoids a Keras bug where some augmentation layers
    (RandomShear) cannot be re-created from the saved model file.
    With augment=True/False the weights are moved into a model with or
    without the augmentation layer.
    """
    run_dir = Path(run_dir)
    config = load_config(run_dir)
    trained_with_aug = not config.get("no_augment", False)

    model = build_model(config["model"], augment=trained_with_aug)
    model.load_weights(run_dir / "best_model.keras")

    if augment is None or augment == trained_with_aug or config["model"] != "custom":
        return model
    new_model = build_model(config["model"], augment=augment)
    copy_weights(model, new_model)
    return new_model