"""Crop the faces in FER2013 with MTCNN.

Run from the project root:
    python src/extensions/mtcnn/face_crop.py --debug   # quick check, 300 images per split
    python src/extensions/mtcnn/face_crop.py           # all images -> data/fer2013_mtcnn.npz

Then train on the cropped faces with the usual training script:
    python src/train.py --model custom --faces mtcnn

For each 48x48 image: upscale, pad, detect the face with MTCNN, crop a square
around it with a small margin and resize back to 48x48. If no face is found,
the original image is kept. Prints the detection rate and saves a figure with
examples to report/figures/mtcnn_examples.png.
"""

import argparse
import os
import sys
import time
from pathlib import Path

# This file is in src/extensions/mtcnn/; make the modules in src/ importable
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Hide TensorFlow's internal warnings. MTCNN triggers a harmless one
# ("Incompatible shapes ... [0,48,48,3]") for every batch with no face candidates.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mtcnn import MTCNN

from data import EMOTIONS, IMG_SIZE, class_counts, load_fer2013

MTCNN_CACHE = Path("data/fer2013_mtcnn.npz")
FIG_PATH = Path("report/figures/mtcnn_examples.png")

UPSCALE = 2        # 48x48 -> 96x96, MTCNN works poorly on very small images
PAD_RATIO = 0.25   # border added around the image, as a fraction of its size
MARGIN = 0.1       # extra space around the detected face, on each side
BATCH_SIZE = 64


def crop_one(image, box, size):
    """Square crop around box (x, y, w, h) in an upscaled image of side `size`."""
    x, y, w, h = box
    side = max(w, h) * (1 + 2 * MARGIN)
    side = min(side, size)
    cx, cy = x + w / 2, y + h / 2
    # Keep the square inside the image by shifting it if needed
    x0 = int(round(min(max(cx - side / 2, 0), size - side)))
    y0 = int(round(min(max(cy - side / 2, 0), size - side)))
    side = int(round(side))
    crop = image[y0:y0 + side, x0:x0 + side]
    return cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def crop_faces(images, detector):
    """Return (cropped images, detected flags) for an array of shape (N, 48, 48, 1)."""
    size = IMG_SIZE * UPSCALE
    pad = int(size * PAD_RATIO)
    cropped = images.copy()
    detected = np.zeros(len(images), dtype=bool)

    for start in range(0, len(images), BATCH_SIZE):
        batch = images[start:start + BATCH_SIZE, :, :, 0]
        upscaled = [cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
                    for img in batch]
        # MTCNN expects color images; the border helps when the face fills the frame
        inputs = [np.repeat(cv2.copyMakeBorder(img, pad, pad, pad, pad,
                                               cv2.BORDER_REPLICATE)[..., None], 3, axis=2)
                  for img in upscaled]
        results = detector.detect_faces(inputs)

        for i, (img, faces) in enumerate(zip(upscaled, results)):
            if not faces:
                continue
            best = max(faces, key=lambda f: f["confidence"])
            x, y, w, h = best["box"]
            box = (x - pad, y - pad, w, h)  # back to upscaled-image coordinates
            cropped[start + i, :, :, 0] = crop_one(img, box, size)
            detected[start + i] = True
    return cropped, detected


def plot_examples(x, x_crop, detected, y, path, n=8, seed=0):
    rng = np.random.default_rng(seed)
    found = rng.choice(np.where(detected)[0], size=min(n, detected.sum()), replace=False)
    fig, axes = plt.subplots(2, len(found), figsize=(len(found) * 1.4, 3.4))
    for col, i in enumerate(found):
        for row, img in enumerate((x[i], x_crop[i])):
            ax = axes[row, col]
            ax.imshow(img.squeeze(), cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
        axes[0, col].set_title(EMOTIONS[y[i]], fontsize=9)
    axes[0, 0].set_ylabel("original")
    axes[1, 0].set_ylabel("MTCNN crop")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Crop FER2013 faces with MTCNN.")
    parser.add_argument("--debug", action="store_true",
                        help="process only 300 images per split and do not save the dataset")
    args = parser.parse_args()

    data = load_fer2013()
    detector = MTCNN()
    arrays = {}

    for split, (x, y) in data.items():
        if args.debug:
            x, y = x[:300], y[:300]
        start = time.time()
        x_crop, detected = crop_faces(x, detector)
        minutes = (time.time() - start) / 60

        print(f"\n{split}: {detected.sum()} of {len(x)} faces detected "
              f"({detected.mean():.1%}) in {minutes:.1f} min")
        per_class = class_counts(y[detected]) / np.maximum(class_counts(y), 1)
        print("  per emotion: " + ", ".join(
            f"{e} {r:.0%}" for e, r in zip(EMOTIONS, per_class)))

        arrays[f"x_{split}"], arrays[f"y_{split}"] = x_crop, y
        arrays[f"detected_{split}"] = detected
        if split == "train":
            plot_examples(x, x_crop, detected, y, FIG_PATH)
            print(f"  saved examples to {FIG_PATH}")

    if not args.debug:
        np.savez_compressed(MTCNN_CACHE, **arrays)
        print(f"\nSaved cropped dataset to {MTCNN_CACHE}")


if __name__ == "__main__":
    main()