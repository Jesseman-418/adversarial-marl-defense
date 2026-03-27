"""
Adversarial Training defense strategy.

Implements the adversarial training procedure proposed by Madry et al. (2017),
where the model is trained on a mixture of clean and adversarial examples to
improve robustness against perturbation-based attacks.

Reference:
    Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2017).
    Towards Deep Learning Models Resistant to Adversarial Attacks.
    arXiv preprint arXiv:1706.06083.
"""

from typing import Callable, Optional

import numpy as np
import tensorflow as tf


class AdversarialTrainer:
    """Trains a model using a mixture of clean and adversarial examples.

    At each training step, adversarial examples are generated on-the-fly from
    the current batch using the provided attack function. The model then trains
    on the concatenation of clean and adversarial examples, effectively learning
    to be robust against the attack.

    Attributes:
        model: The Keras model to train.
        attack_fn: A callable that generates adversarial examples.
            Signature: (model, images, labels, epsilon) -> adversarial_images.
        epsilon: Perturbation budget for the attack function.
    """

    def __init__(
        self,
        model: tf.keras.Model,
        attack_fn: Callable,
        epsilon: float = 0.05,
    ) -> None:
        """Initialize the adversarial trainer.

        Args:
            model: A compiled Keras model.
            attack_fn: Attack function with signature
                (model, images, labels, epsilon) -> np.ndarray.
            epsilon: Perturbation magnitude for generating adversarial examples.
        """
        self.model = model
        self.attack_fn = attack_fn
        self.epsilon = epsilon

    def train(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 10,
        batch_size: int = 64,
        verbose: bool = True,
        callback: Optional[Callable] = None,
    ) -> dict:
        """Run adversarial training for the specified number of epochs.

        For each mini-batch, generates adversarial examples using the attack
        function and trains on the combined clean + adversarial batch.

        Args:
            x_train: Training images of shape (N, H, W, C).
            y_train: Training labels of shape (N,).
            epochs: Number of training epochs.
            batch_size: Number of samples per mini-batch.
            verbose: Whether to print progress information.
            callback: Optional function called at the end of each epoch with
                signature callback(epoch, num_batches). Useful for logging.

        Returns:
            A dictionary containing training history with keys:
                - 'epochs': List of epoch numbers.
                - 'batches_per_epoch': Number of batches processed per epoch.
        """
        history = {"epochs": [], "batches_per_epoch": 0}
        num_samples = len(x_train)
        num_batches = (num_samples + batch_size - 1) // batch_size
        history["batches_per_epoch"] = num_batches

        for epoch in range(epochs):
            if verbose:
                print(f"Epoch {epoch + 1}/{epochs}")

            indices = np.random.permutation(num_samples)

            for i in range(0, num_samples, batch_size):
                batch_idx = indices[i : i + batch_size]
                x_batch = x_train[batch_idx]
                y_batch = y_train[batch_idx]

                # Generate adversarial examples for this batch
                x_adv = self.attack_fn(
                    self.model, x_batch, y_batch, epsilon=self.epsilon
                )

                # Train on combined clean and adversarial data
                x_combined = np.concatenate([x_batch, x_adv])
                y_combined = np.concatenate([y_batch, y_batch])
                self.model.train_on_batch(x_combined, y_combined)

            history["epochs"].append(epoch + 1)

            if callback is not None:
                callback(epoch, num_batches)

        return history
