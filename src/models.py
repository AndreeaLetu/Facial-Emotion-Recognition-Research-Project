"""Model architectures for FER2013.

Run from the project root to print a summary of the baseline:
    python src/models.py
"""

from tensorflow import keras
from tensorflow.keras import layers

from data import IMG_SIZE, NUM_CLASSES


def build_baseline():
    """Simple 3-block CNN used as the reference model.

    Each block is Conv (3x3, same padding, ReLU) followed by 2x2 max pooling,
    with 32, 64 and 128 filters. The classifier is Flatten -> Dense(128) ->
    Dropout(0.5) -> Dense(7, softmax).

    Input: uint8 images of shape (48, 48, 1) with values 0..255.
    Output: probabilities for the 7 emotions, in the order of data.EMOTIONS.
    """
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1))

    # Scale pixels from 0..255 to 0..1 inside the model,
    # so raw images can be passed directly at prediction time.
    x = layers.Rescaling(1.0 / 255)(inputs)

    # Block 1: 48x48x1 -> 24x24x32
    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Block 2: 24x24x32 -> 12x12x64
    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Block 3: 12x12x64 -> 6x6x128
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Classifier: 6*6*128 = 4608 features -> 7 emotion probabilities
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    return keras.Model(inputs, outputs, name="baseline")


if __name__ == "__main__":
    build_baseline().summary()
    