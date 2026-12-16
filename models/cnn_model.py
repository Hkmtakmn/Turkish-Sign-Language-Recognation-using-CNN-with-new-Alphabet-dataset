"""CNN model for Turkish Sign Language alphabet recognition.

The architecture follows the VISAPP 2023 paper:

    Temel, T. & Vural, R. A. (2023). Turkish Sign Language Recognition
    Using CNN with New Alphabet Dataset.

Specification taken from the paper (Section 4.1):

* Input: 64x64x3 RGB, pixels normalized to [0, 1]
* 4 convolution blocks: 32, 64, 128 and 256 filters, 3x3 kernels
* A block is: Conv2D -> MaxPooling2D (stride 2, "same") -> ReLU -> BatchNorm
  (the 4th block has no pooling layer)
* Flatten -> 4 hidden fully connected layers -> BatchNorm -> softmax output
* Adam optimizer, learning rate 0.002, KL divergence loss, early stopping
"""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers

CONV_FILTERS = (32, 64, 128, 256)
DENSE_UNITS = (512, 256, 128, 64)
IMAGE_SIZE = (64, 64, 3)


def _conv_block(x, filters: int, *, pool: bool, name: str):
    """Conv2D -> [MaxPool] -> ReLU -> BatchNorm (paper's block definition)."""
    x = layers.Conv2D(filters, (3, 3), padding="same", name=f"{name}_conv")(x)
    if pool:
        x = layers.MaxPooling2D(
            (2, 2), strides=2, padding="same", name=f"{name}_pool"
        )(x)
    x = layers.Activation("relu", name=f"{name}_relu")(x)
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return x


def get_loss(name: str):
    """Return the configured Keras loss (KL divergence by default)."""
    key = name.strip().lower().replace("-", "_")
    if key in {"kl", "kl_divergence", "kldivergence", "kullback_leibler"}:
        return keras.losses.KLDivergence(name="kl_divergence")
    if key in {"ce", "crossentropy", "categorical_crossentropy"}:
        return keras.losses.CategoricalCrossentropy(name="categorical_crossentropy")
    if key in {"mse", "mean_squared_error"}:
        return keras.losses.MeanSquaredError(name="mse")
    raise ValueError(
        f"Unknown loss '{name}'. Use one of: kl_divergence, "
        f"categorical_crossentropy, mse."
    )


def build_model(
    num_classes: int,
    input_shape: tuple[int, int, int] = IMAGE_SIZE,
    dense_units: tuple[int, ...] | list[int] = DENSE_UNITS,
    dropout: float = 0.0,
    learning_rate: float = 0.002,
    loss: str = "kl_divergence",
    norm_before_classifier: bool = True,
    metrics: list | None = None,
) -> keras.Model:
    """Build and compile the paper's CNN.

    The Rescaling layer is part of the model, so both training and inference
    accept raw RGB images with pixel values in [0, 255].
    """
    if num_classes < 2:
        raise ValueError("num_classes must be >= 2")
    if len(input_shape) != 3:
        raise ValueError("input_shape must be (height, width, channels)")

    inputs = keras.Input(shape=input_shape, name="input")
    x = layers.Rescaling(1.0 / 255.0, name="normalization")(inputs)

    for index, filters in enumerate(CONV_FILTERS, start=1):
        x = _conv_block(
            x,
            filters,
            pool=index < len(CONV_FILTERS),
            name=f"block{index}",
        )

    x = layers.Flatten(name="flatten")(x)
    for index, units in enumerate(dense_units, start=1):
        x = layers.Dense(units, name=f"fc{index}")(x)
        x = layers.Activation("relu", name=f"fc{index}_relu")(x)
        if dropout and dropout > 0:
            x = layers.Dropout(dropout, name=f"fc{index}_dropout")(x)

    # Paper: batch normalization right before the classification layer.
    if norm_before_classifier:
        x = layers.BatchNormalization(name="fc_bn")(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="classification")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="tsl_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=get_loss(loss),
        metrics=metrics
        or [
            keras.metrics.CategoricalAccuracy(name="accuracy"),
            keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_accuracy"),
        ],
    )
    return model
