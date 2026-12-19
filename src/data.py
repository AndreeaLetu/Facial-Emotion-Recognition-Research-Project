"""Loading utilities for the FER2013 dataset.

Reads the Kaggle competition CSV (icml_face_data.csv or fer2013.csv) and
returns the official Training / PublicTest / PrivateTest split as NumPy arrays.
"""

from pathlib import Path

import numpy as np
import pandas as pd

IMG_SIZE = 48
NUM_CLASSES = 7
EMOTIONS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

# Official split names in the CSV -> names used in this project
SPLITS = {"Training": "train", "PublicTest": "val", "PrivateTest": "test"}

CSV_CANDIDATES = ["icml_face_data.csv", "fer2013.csv", "fer2013/fer2013.csv"]
CACHE_NAME = "fer2013_cache.npz"
MTCNN_CACHE_NAME = "fer2013_mtcnn.npz"  # created by extensions/mtcnn/face_crop.py


def find_csv(data_dir="data"):
    """Return the path of the first FER2013 CSV found in data_dir."""
    data_dir = Path(data_dir)
    for name in CSV_CANDIDATES:
        path = data_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(
        f"No FER2013 CSV found in '{data_dir}'. Expected one of: {CSV_CANDIDATES}"
    )


def _parse_csv(csv_path):
    """Parse the CSV into {split: (images, labels)}."""
    df = pd.read_csv(csv_path)
    # icml_face_data.csv has a leading space in some column names
    df.columns = [c.strip() for c in df.columns]

    missing = {"emotion", "pixels", "Usage"} - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")

    data = {}
    for csv_name, split in SPLITS.items():
        part = df[df["Usage"].str.strip() == csv_name]
        images = np.stack(
            [np.array(p.split(), dtype=np.uint8) for p in part["pixels"]]
        ).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
        labels = part["emotion"].to_numpy(dtype=np.int64)
        data[split] = (images, labels)
    return data


def load_fer2013(data_dir="data", use_cache=True, debug=False, faces="original"):
    """Load FER2013 with the official split.

    Returns a dict with keys 'train', 'val' and 'test'. Each value is a tuple
    (images, labels): images are uint8 arrays of shape (N, 48, 48, 1) with
    values in 0..255, labels are integers in 0..6 (see EMOTIONS).

    The parsed arrays are cached in data_dir so later runs load in seconds.
    With debug=True only a small subset is returned, for quick pipeline checks.
    With faces="mtcnn" the faces cropped by face_crop.py are returned instead
    (same images, labels and order).
    """
    cache_path = Path(data_dir) / CACHE_NAME
    mtcnn_path = Path(data_dir) / MTCNN_CACHE_NAME

    if faces == "mtcnn":
        if not mtcnn_path.exists():
            raise FileNotFoundError(
                f"{mtcnn_path} not found. Run python src/extensions/mtcnn/face_crop.py first."
            )
        with np.load(mtcnn_path) as cache:
            data = {s: (cache[f"x_{s}"], cache[f"y_{s}"]) for s in SPLITS.values()}
    elif use_cache and cache_path.exists():
        with np.load(cache_path) as cache:
            data = {s: (cache[f"x_{s}"], cache[f"y_{s}"]) for s in SPLITS.values()}
    else:
        data = _parse_csv(find_csv(data_dir))
        if use_cache:
            arrays = {}
            for split, (x, y) in data.items():
                arrays[f"x_{split}"] = x
                arrays[f"y_{split}"] = y
            np.savez_compressed(cache_path, **arrays)

    if debug:
        rng = np.random.default_rng(42)
        sizes = {"train": 2000, "val": 500, "test": 500}
        for split, (x, y) in data.items():
            idx = rng.choice(len(x), size=min(sizes[split], len(x)), replace=False)
            data[split] = (x[idx], y[idx])

    return data


def class_counts(labels):
    """Number of samples per class, in the order of EMOTIONS."""
    return np.bincount(labels, minlength=NUM_CLASSES)


if __name__ == "__main__":
    dataset = load_fer2013()
    for split_name, (x, y) in dataset.items():
        print(f"{split_name:5s} images={x.shape} labels={y.shape}")