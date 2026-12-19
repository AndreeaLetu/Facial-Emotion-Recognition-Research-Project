"""Recognize facial emotions in a photo or live from the webcam.

Run from the project root:
    python src/demo.py --run experiments/custom_20261217-1330 --image photo.jpg
    python src/demo.py --run experiments/custom_20261217-1330 --folder demo_images

For a folder, every photo is classified and a figure with all the faces and
their predicted emotions is saved to demo/predictions.png.

Faces are found with the MTCNN detector, cropped, resized to 48x48 grayscale
(the FER2013 format) and classified by the trained model. (OpenCV 5 no longer
includes the Haar cascade face detector used in the Keras FER article.)
Each result is saved to demo/<photo name>_result.png.
The webcam mode is commented out below.
"""

import argparse
import os
from pathlib import Path

# Hide TensorFlow's internal warnings (MTCNN prints harmless ones)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mtcnn import MTCNN

from data import EMOTIONS, IMG_SIZE
from evaluate import load_trained_model

OUTPUT_DIR = Path("demo")
MARGIN = 0.1       # extra space around the detected face, on each side
THRESHOLD = 0.5        # below this probability the label is shown as uncertain
MIN_FACE_CONFIDENCE = 0.9  # ignore detections MTCNN is not sure are faces
DETECT_WIDTH = 480     # frames are shrunk to this width for faster detection
FACE_DETECTOR = MTCNN()


def detect_faces(frame):
    """Face boxes (x, y, w, h) in a BGR frame, found by MTCNN."""
    scale = min(1.0, DETECT_WIDTH / frame.shape[1])
    small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
    faces = FACE_DETECTOR.detect_faces(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    return [tuple(int(v / scale) for v in f["box"]) for f in faces
            if f["confidence"] >= MIN_FACE_CONFIDENCE]


def crop_face(gray, box):
    """Square crop around the face with a margin, resized to 48x48."""
    x, y, w, h = box
    side = int(max(w, h) * (1 + 2 * MARGIN))
    cx, cy = x + w // 2, y + h // 2
    # Pad the image so a crop near the border stays square
    padded = cv2.copyMakeBorder(gray, side, side, side, side, cv2.BORDER_REPLICATE)
    x0, y0 = cx - side // 2 + side, cy - side // 2 + side
    crop = padded[y0:y0 + side, x0:x0 + side]
    return cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def classify(model, faces):
    """Probabilities for each 48x48 face, averaged with the mirror image (TTA)."""
    x = np.stack(faces)[..., np.newaxis].astype("float32")
    probs = model(x, training=False).numpy()
    probs_flipped = model(np.flip(x, axis=2), training=False).numpy()
    return (probs + probs_flipped) / 2


def annotate(frame, model):
    """Detect, classify and draw every face in a BGR frame. Returns the results."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = detect_faces(frame)
    if len(boxes) == 0:
        return []

    probs = classify(model, [crop_face(gray, b) for b in boxes])
    results = []
    for (x, y, w, h), p in zip(boxes, probs):
        emotion, confidence = EMOTIONS[p.argmax()], p.max()
        sure = confidence >= THRESHOLD
        label = f"{emotion} {confidence:.0%}" if sure else f"{emotion}? {confidence:.0%}"
        color = (0, 200, 0) if sure else (0, 200, 255)  # green if sure, orange if not
        thickness = max(2, frame.shape[1] // 400)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
        cv2.putText(frame, label, (x, max(y - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.6, w / 250), color, thickness)
        results.append((emotion, p))
    return results


def run_image(model, path):
    frame = cv2.imread(str(path))
    if frame is None:
        raise SystemExit(f"Could not read the image {path}")

    results = annotate(frame, model)
    if not results:
        print("No face found in the image.")
    for i, (emotion, p) in enumerate(results, start=1):
        print(f"\nFace {i}: {emotion}")
        for e, prob in sorted(zip(EMOTIONS, p), key=lambda t: -t[1]):
            print(f"  {e:8s} {prob:6.1%} {'#' * int(prob * 40)}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    out_path = OUTPUT_DIR / f"{Path(path).stem}_result.png"
    cv2.imwrite(str(out_path), frame)
    print(f"\nSaved {out_path}")
    return results


def list_images(folder):
    """All .jpg, .jpeg and .png files in a folder, sorted by name."""
    return sorted(p for p in Path(folder).iterdir()
                  if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def run_folder(model, folder):
    """Run the demo on every image in a folder and save a figure of all faces."""
    paths = list_images(folder)
    if not paths:
        raise SystemExit(f"No .jpg or .png images found in {folder}")

    summary = []
    for path in paths:
        print(f"\n=== {path.name} ===")
        results = run_image(model, path)
        found = ", ".join(f"{e} {p.max():.0%}" for e, p in results) or "no face"
        summary.append((path.name, found))

    print("\nSummary")
    for name, found in summary:
        print(f"  {name:30s} {found}")

    faces, labels = [], []
    for path in paths:
        face, probs = classify_photo(model, path)
        faces.append(face)
        labels.append("no face" if probs is None
                      else f"{EMOTIONS[probs.argmax()]} {probs.max():.0%}")
    plot_faces(faces, [p.name for p in paths], labels, OUTPUT_DIR / "predictions.png")
    print(f"\nSaved {OUTPUT_DIR / 'predictions.png'}")


def classify_photo(model, path):
    """Largest face in a photo -> (48x48 face, probabilities), or (None, None)."""
    frame = cv2.imread(str(path))
    if frame is None:
        return None, None
    boxes = detect_faces(frame)
    if not boxes:
        return None, None
    largest = max(boxes, key=lambda b: b[2] * b[3])
    face = crop_face(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), largest)
    return face, classify(model, [face])[0]


def plot_faces(faces, names, labels, path, per_row=6):
    """Every face the model saw (48x48), with the photo name and predicted emotion."""
    rows = int(np.ceil(len(faces) / per_row))
    fig, axes = plt.subplots(rows, per_row, figsize=(per_row * 1.8, rows * 2.1),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, face, name, label in zip(axes.ravel(), faces, names, labels):
        if face is not None:
            ax.imshow(face, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{name[:18]}\n{label}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# Webcam mode, currently disabled.
# def run_webcam(model):
#     camera = cv2.VideoCapture(0)
#     if not camera.isOpened():
#         raise SystemExit("Could not open the webcam.")
#     print("Webcam started. Press q in the video window to quit.")
#     while True:
#         ok, frame = camera.read()
#         if not ok:
#             break
#         frame = cv2.flip(frame, 1)  # mirror view, like a selfie camera
#         annotate(frame, model)
#         cv2.imshow("Facial Emotion Recognition (press q to quit)", frame)
#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             break
#     camera.release()
#     cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Facial emotion recognition demo.")
    parser.add_argument("--run", required=True, help="run folder created by train.py")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="path to a photo")
    source.add_argument("--folder", help="folder with photos (.jpg, .jpeg, .png)")
    # source.add_argument("--webcam", action="store_true", help="use the webcam")
    args = parser.parse_args()

    model = load_trained_model(Path(args.run))
    # if args.webcam:
    #     run_webcam(model)
    if args.folder:
        run_folder(model, args.folder)
    else:
        run_image(model, args.image)


if __name__ == "__main__":
    main()