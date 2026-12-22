"""Evaluate an ensemble: average the predictions of several trained runs.

Run from the project root:
    python src/ensemble.py --runs experiments/custom_20261217-1330 experiments/custom_mtcnn_20261219-1422 --split val --tta

Each run is evaluated on the faces it was trained on (original or MTCNN), so
models trained on different inputs can be combined. Results are saved in
experiments/ensemble_<split>[_tta]_<date>/.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from data import EMOTIONS, load_fer2013
from evaluate import plot_confusion_matrix, predict
from runs import load_trained_model, run_faces


def main():
    parser = argparse.ArgumentParser(description="Evaluate an ensemble of trained runs.")
    parser.add_argument("--runs", nargs="+", required=True, help="run folders to combine")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--tta", action="store_true", help="flip TTA for every model")
    args = parser.parse_args()

    datasets = {}  # load each kind of faces once
    all_probs = []
    for run in args.runs:
        faces = run_faces(run)
        if faces not in datasets:
            datasets[faces] = load_fer2013(faces=faces)[args.split]
        x, y_true = datasets[faces]
        probs = predict(load_trained_model(run), x, tta=args.tta)
        all_probs.append(probs)
        print(f"{Path(run).name:35s} accuracy {(probs.argmax(axis=1) == y_true).mean():.4f}")

    # Average the probabilities of all models, then take the most probable emotion
    probs = np.mean(all_probs, axis=0)
    y_pred = probs.argmax(axis=1)

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"\nEnsemble of {len(args.runs)} models, split: {args.split}"
          f"{', with TTA' if args.tta else ''}\n")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=EMOTIONS, digits=3,
                                zero_division=0))

    suffix = f"{args.split}_tta" if args.tta else args.split
    out_dir = Path("experiments") / f"ensemble_{suffix}_{time.strftime('%Y%m%d-%H%M')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(EMOTIONS)))
    report = classification_report(y_true, y_pred, target_names=EMOTIONS,
                                   output_dict=True, zero_division=0)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump({"runs": args.runs, "split": args.split, "tta": args.tta,
                   "accuracy": accuracy, "macro_f1": macro_f1,
                   "per_class": {e: report[e] for e in EMOTIONS},
                   "confusion_matrix": cm.tolist()}, f, indent=2)
    plot_confusion_matrix(cm, out_dir / "confusion_matrix.png",
                          f"Ensemble of {len(args.runs)} on {suffix}: accuracy "
                          f"{accuracy:.1%}, macro-F1 {macro_f1:.3f}")
    print(f"Saved metrics.json and confusion_matrix.png in {out_dir}")


if __name__ == "__main__":
    main()