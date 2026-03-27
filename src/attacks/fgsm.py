"""
Fast Gradient Sign Method (FGSM) adversarial attack.

Implements the FGSM attack proposed by Goodfellow et al. (2014), which generates
adversarial examples by perturbing inputs in the direction of the gradient of the
loss function with respect to the input.

Reference:
    Goodfellow, I. J., Shlens, J., & Szegedy, C. (2014).
    Explaining and Harnessing Adversarial Examples.
    arXiv preprint arXiv:1412.6572.
"""

import numpy as np
import tensorflow as tf


def fgsm_attack(
    model: tf.keras.Model,
    images: np.ndarray,
    labels: np.ndarray,
    epsilon: float = 0.05,
) -> np.ndarray:
    """Generate adversarial examples using the Fast Gradient Sign Method.

    Computes the gradient of the loss with respect to the input images,
    then perturbs each image by epsilon in the sign direction of the gradient.
    The resulting adversarial images are clipped to the valid [0, 1] range.

    Args:
        model: A trained Keras model to attack.
        images: Input images as a NumPy array of shape (N, H, W, C).
        labels: True integer labels of shape (N,).
        epsilon: Perturbation magnitude. Controls the strength of the attack.
            Larger values produce more visible perturbations but higher attack
            success rates. Typical values range from 0.01 to 0.3.

    Returns:
        Adversarial images as a NumPy array with the same shape as the input.

    Example:
        >>> adv_images = fgsm_attack(model, x_test, y_test, epsilon=0.1)
        >>> adv_acc = model.evaluate(adv_images, y_test, verbose=0)[1]
    """
    images_tensor = tf.convert_to_tensor(images, dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(images_tensor)
        predictions = model(images_tensor, training=False)
        loss = tf.keras.losses.sparse_categorical_crossentropy(labels, predictions)

    gradients = tape.gradient(loss, images_tensor)
    adversarial_images = images_tensor + epsilon * tf.sign(gradients)
    adversarial_images = tf.clip_by_value(adversarial_images, 0.0, 1.0)

    return adversarial_images.numpy()
