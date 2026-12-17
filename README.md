# Facial Emotion Recognition Research Project

Research project on classifying facial expressions into emotions using a custom CNN trained on the FER2013 dataset.

## Topic

- **Problem:** classify facial expressions into seven emotions (angry, disgust, fear, happy, sad, surprise, neutral).
- **Model:** a custom CNN optimized for facial features.
- **Dataset:** Facial Expression Recognition 2013 (FER2013).
- **Starting point:** "Facial Emotion Recognition (FER) using Keras".

## Planned extensions

- Integrate a face detection module (MTCNN) to crop faces before feeding them to the CNN.
- Apply Label Smoothing to account for ambiguity in human emotion labeling.
- Address the severe class imbalance typically found in FER datasets.

## Dataset

The project uses the FER2013 dataset from the Kaggle competition
[Challenges in Representation Learning: Facial Expression Recognition Challenge](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data).

The dataset is not included in this repository. To set it up:

1. Download the competition data from Kaggle (a Kaggle account is required).
2. Extract the archive into the `data/` folder.

## Status

Work in progress. Setup instructions, usage and results will be added as the project evolves.


## Progress

| Stage | Description | Tag | Status |
|---|---|---|---|
| 0 | Project setup and environment | `etapa-0-setup` |  ✅  |
| 1 | Data exploration | `etapa-1-eda` | ✅ |
| 2 | Baseline model and evaluation | `stage-2-baseline` | ✅ |
