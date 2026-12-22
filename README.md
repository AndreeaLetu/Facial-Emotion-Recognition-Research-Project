# Facial Emotion Recognition on FER2013

Research project **3.5 Facial Emotion Recognition** (Deep Learning course, University of Craiova).
A custom VGG-style convolutional neural network classifies 48×48 grayscale face images
into seven emotions (angry, disgust, fear, happy, sad, surprise, neutral).
The project starts from the tutorial *Facial Emotion Recognition (FER) using Keras*
and evaluates three extensions: label smoothing, MTCNN face cropping and class-imbalance handling.

**Final result (official FER2013 test set, 3,589 images):** ensemble of 4 custom CNNs with flip
test-time augmentation — **67.5% accuracy, macro-F1 0.644** (baseline: 56.1%, 0.467).

## Results

Test set (`PrivateTest`), each final model evaluated once:

| Model | Accuracy | Macro-F1 | Recall disgust | Recall fear |
|---|---|---|---|---|
| Baseline CNN | 56.1% | 0.467 | 1.8% | 21.6% |
| Custom CNN | 65.5% | 0.602 | 29.1% | 34.5% |
| Custom CNN + flip TTA | 65.7% | 0.615 | 38.2% | 34.7% |
| **Ensemble of 4 custom CNNs + TTA** | **67.5%** | **0.644** | **47.3%** | **34.1%** |

Extensions on the validation set (`PublicTest`), used to choose the final model:

| Model | Accuracy + TTA | Macro-F1 + TTA | Recall disgust |
|---|---|---|---|
| Custom CNN | 64.75% | 0.601 | 30.4% |
| + label smoothing 0.1 | 64.08% | 0.567 | 12.5% |
| + MTCNN-cropped faces | 64.47% | 0.587 | 21.4% |
| + class weights | 63.25% | 0.610 | 62.5% |
| **Ensemble of the 4 models** | **65.59%** | **0.617** | 35.7% |

Models are compared on validation by macro-F1 (accuracy hides the rare classes);
the test set is used only once per final model.

## Models

**Baseline** — reproduces the starting tutorial: 3 × (Conv 3×3 ReLU + MaxPool) with 32/64/128 filters,
Dense 128, dropout 0.5, softmax 7. 683,527 parameters. Adam, lr 1e-3, batch 64.

**Custom CNN** (`src/custom_model.py`) — 4 blocks of two Conv 3×3 → BatchNorm → ELU (32/64/128/256 filters),
each block followed by MaxPool and dropout 0.25; global average pooling, Dense 128 + BN + ELU,
dropout 0.5, softmax 7. He-normal initialization. 1,208,743 parameters.
Data augmentation inside the model (training only): horizontal flip, rotation ±10°,
translation ±10%, zoom ±10%, shear 0.1. Nadam, lr 1e-3, batch 32, ReduceLROnPlateau (factor 0.5,
patience 5), early stopping (patience 15), seed 42.

**Extensions** — label smoothing (`--label-smoothing 0.1`), MTCNN face cropping of the dataset
(`--faces mtcnn`), balanced class weights (`--class-weights`), and an ensemble averaging the
TTA probabilities of the four trained custom CNNs.

## Project structure

```
data/                      icml_face_data.csv (not in the repository) and caches
experiments/               one folder per training run (not in the repository)
report/figures/            figures used in the report
src/
  data.py                  loads the Kaggle CSV, official split, cache
  explore.py               class distribution, samples, quality checks
  models.py                baseline CNN
  custom_model.py          augmentation, Conv-BN-ELU block, custom CNN
  train.py                 training with per-model presets and extension options
  evaluate.py              accuracy, macro-F1, per-class metrics, confusion matrix, TTA
  runs.py                  rebuilds trained models from code and loads their weights
  error_analysis.py        confidence, most frequent confusions, most confident errors
  ensemble.py              averages the TTA probabilities of several runs
  demo.py                  face detection (MTCNN) and prediction on photos / a folder
  gui.py                   graphical interface: photo or live webcam
  show_augmentation.py     figure with augmentation examples
  report_figures.py        bar charts of the report (--ro for the Romanian version)
  extensions/mtcnn/
    face_crop.py           crops every FER2013 face with MTCNN
```

## Setup

Python **3.12** (TensorFlow does not support 3.14). Tested on Windows, CPU only.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Windows, if the TensorFlow installation fails with a long-path error, enable
*Win32 long paths* (registry key `LongPathsEnabled = 1`) and reinstall.

**Dataset:** download `icml_face_data.csv` from the Kaggle competition
[Challenges in Representation Learning: Facial Expression Recognition Challenge](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data)
and place it in `data/`. The official split is used: `Training` (28,709), `PublicTest` (3,589, validation),
`PrivateTest` (3,589, test).

## Usage

All commands are run from the project root.

```
python src/explore.py                                   # dataset statistics and figures

python src/train.py --model baseline                    # ~5 min on CPU
python src/train.py --model custom                      # ~2 h on CPU
python src/train.py --model custom --label-smoothing 0.1
python src/train.py --model custom --class-weights
python src/extensions/mtcnn/face_crop.py                # once, before --faces mtcnn
python src/train.py --model custom --faces mtcnn
python src/train.py --model custom --debug              # quick check: 2 epochs, small subset

python src/evaluate.py --run experiments/<run> --split val --tta
python src/error_analysis.py --run experiments/<run> --split test --tta
python src/ensemble.py --runs experiments/<run1> experiments/<run2> ... --split val --tta

python src/demo.py --run experiments/<run> --image photo.jpg
python src/demo.py --run experiments/<run> --folder demo_images
python src/gui.py                                       # graphical interface
python src/report_figures.py                            # report charts (add --ro for Romanian)
```

Each run folder in `experiments/` contains `config.json` (every setting used), `best_model.keras`,
`history.csv` and `training_curves.png`; evaluation adds `metrics_<split>[_tta].json` and the
confusion matrix. Trained models are not included in the repository (size); they are reproduced
with the commands above (fixed seed 42).

**Graphical interface** (`src/gui.py`): open a photo or start the webcam; every face is framed and
labeled (green if the probability is at least 50%, orange with "?" otherwise) and the probabilities
of the largest face are shown as bars. The model can be the ensemble of 4 (most accurate) or the
single custom CNN (faster on the webcam). `RUNS` at the top of the file lists the run folders it loads.


## Progress

| Stage | Description | Tag | Status |
|---|---|---|---|
| 0 | Setup: repository, environment, requirements | `stage-0-setup` | Done |
| 1 | Exploratory data analysis: class distribution, samples, quality checks | `stage-1-eda` | Done |
| 2 | Baseline CNN from the Keras tutorial | `stage-2-baseline` | Done |
| 3 | Custom VGG-style CNN with BN, ELU, dropout, GAP and augmentation | — | Done |
| 4 | Evaluation: flip TTA, error analysis, photo demo with MTCNN | — | Done |
| 5 | Extensions: label smoothing, MTCNN cropping, class weights, ensemble | — | Done |
| 6 | Graphical interface and report figures | `v1.0-final` | Done |


## Known issues

- Keras saves `RandomShear` with a negative factor that it then refuses to load, so `best_model.keras`
  cannot be opened with `keras.models.load_model`. `runs.load_trained_model` rebuilds the model from
  code and loads only its weights.
- OpenCV 5 no longer ships the Haar cascade face detector used in the tutorial; the demo and the
  GUI use MTCNN instead.

## References

- I. J. Goodfellow et al., "Challenges in representation learning: A report on three machine learning contests," ICONIP 2013.
- "Facial emotion recognition (FER) using Keras," Analytics Vidhya, Medium.
- K. Zhang et al., "Joint face detection and alignment using multitask cascaded convolutional networks," IEEE SPL 2016.

The full list of references is in the report.
