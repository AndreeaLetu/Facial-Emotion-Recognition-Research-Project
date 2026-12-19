"""Custom CNN for FER2013.

Run from the project root to print a summary:
    python src/custom_model.py
"""

from tensorflow import keras
from tensorflow.keras import layers

from data import IMG_SIZE, NUM_CLASSES


def conv_bn_block(x, filters, activation="elu", initializer="he_normal"):
    """Conv2D (no bias) -> BatchNormalization -> activation."""
    x = layers.Conv2D(filters, (3, 3), padding="same", use_bias=False,
                      kernel_initializer=initializer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation(activation)(x)
    return x


def build_augmentation():
    """Random transformations, active only during training."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(10 / 360, fill_mode="nearest"),
            layers.RandomTranslation(0.1, 0.1, fill_mode="nearest"),
            layers.RandomZoom(0.1, fill_mode="nearest"),
            layers.RandomShear(x_factor=0.1, fill_mode="nearest"),
        ],
        name="augmentation",
    )


def build_custom(augment=True):
    """VGG-style CNN: 4 blocks of two convolutions, then a small classifier.

    With augment=False the model has no augmentation layer (used for fine-tuning).
    """
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1))
    x = build_augmentation()(inputs) if augment else inputs
    x = layers.Rescaling(1.0 / 255)(x)

    # 48x48 -> 24x24 -> 12x12 -> 6x6 -> 3x3
    for filters in (32, 64, 128, 256):
        x = conv_bn_block(x, filters)
        x = conv_bn_block(x, filters)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.25)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, use_bias=False, kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("elu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

    return keras.Model(inputs, outputs, name="custom")


if __name__ == "__main__":
    build_custom().summary()