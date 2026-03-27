"""
CNN Classifier for MNIST digit recognition.

Provides functions for loading the MNIST dataset and constructing a
convolutional neural network classifier suitable for adversarial
robustness experiments.
"""

from typing import Tuple

import numpy as np
import tensorflow as tf


def load_data() -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Load and preprocess the MNIST dataset.

    Downloads MNIST if not already cached, normalizes pixel values to [0, 1],
    and adds a channel dimension for compatibility with convolutional layers.

    Returns:
        A tuple of ((x_train, y_train), (x_test, y_test)) where:
            - x_train: Training images, shape (60000, 28, 28, 1), float32.
            - y_train: Training labels, shape (60000,), int.
            - x_test: Test images, shape (10000, 28, 28, 1), float32.
            - y_test: Test labels, shape (10000,), int.
    """
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32")[..., np.newaxis] / 255.0
    x_test = x_test.astype("float32")[..., np.newaxis] / 255.0
    return (x_train, y_train), (x_test, y_test)


def build_classifier(
    input_shape: Tuple[int, ...] = (28, 28, 1),
    num_classes: int = 10,
    dropout_rate: float = 0.3,
    learning_rate: float = 0.001,
    use_cnn: bool = True,
) -> tf.keras.Model:
    """Build and compile a classifier for image classification.

    Constructs either a CNN or a dense network depending on the `use_cnn` flag.
    The CNN architecture uses two convolutional blocks with max pooling, followed
    by dense layers. This provides better feature extraction and adversarial
    robustness compared to a purely dense network.

    Args:
        input_shape: Shape of input images (H, W, C).
        num_classes: Number of output classes.
        dropout_rate: Dropout probability for regularization.
        learning_rate: Learning rate for the Adam optimizer.
        use_cnn: If True, builds a CNN. If False, builds a dense network
            (matching the original baseline architecture).

    Returns:
        A compiled Keras model ready for training.
    """
    if use_cnn:
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Conv2D(
                    32, (3, 3), activation="relu", input_shape=input_shape
                ),
                tf.keras.layers.MaxPooling2D((2, 2)),
                tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
                tf.keras.layers.MaxPooling2D((2, 2)),
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(128, activation="relu"),
                tf.keras.layers.Dropout(dropout_rate),
                tf.keras.layers.Dense(num_classes, activation="softmax"),
            ]
        )
    else:
        # Original dense-only architecture (baseline)
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Flatten(input_shape=input_shape),
                tf.keras.layers.Dense(128, activation="relu"),
                tf.keras.layers.Dropout(dropout_rate),
                tf.keras.layers.Dense(num_classes, activation="softmax"),
            ]
        )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model
