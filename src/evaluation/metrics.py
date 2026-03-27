"""
Evaluation metrics for adversarial robustness analysis.

Provides functions to measure model performance on clean and adversarial
inputs, compute per-class accuracy, empirical robustness, accuracy disparity,
and robustness curves across varying perturbation strengths.
"""

from typing import Callable, Dict, List, Tuple

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score


def per_class_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 10,
) -> List[float]:
    """Compute accuracy for each class independently.

    Args:
        y_true: Ground-truth integer labels of shape (N,).
        y_pred: Predicted integer labels of shape (N,).
        num_classes: Total number of classes.

    Returns:
        A list of length `num_classes` where each entry is the accuracy
        for that class (0.0 to 1.0). Returns 0.0 for classes with no samples.
    """
    accs = []
    for i in range(num_classes):
        mask = y_true == i
        if np.sum(mask) > 0:
            accs.append(accuracy_score(y_true[mask], y_pred[mask]))
        else:
            accs.append(0.0)
    return accs


def calculate_metrics(
    model: tf.keras.Model,
    x: np.ndarray,
    y: np.ndarray,
    attack_fn: Callable,
    epsilon: float = 0.05,
    num_classes: int = 10,
) -> Dict[str, float]:
    """Compute a comprehensive suite of adversarial robustness metrics.

    Evaluates the model on both clean and adversarial inputs, then computes
    empirical robustness (average relative perturbation norm) and accuracy
    disparity (gap between best and worst per-class accuracy).

    Args:
        model: A trained Keras model.
        x: Test images of shape (N, H, W, C).
        y: True integer labels of shape (N,).
        attack_fn: Attack function with signature
            (model, images, labels, epsilon) -> np.ndarray.
        epsilon: Perturbation budget for the attack.
        num_classes: Number of classes in the dataset.

    Returns:
        A dictionary with keys:
            - 'clean_accuracy': Accuracy on unperturbed inputs (%).
            - 'adversarial_accuracy': Accuracy on adversarial inputs (%).
            - 'empirical_robustness': Average relative perturbation norm (%).
            - 'accuracy_disparity': Max - min per-class accuracy (%).
            - 'per_class_accuracy': List of per-class accuracies on clean data.
    """
    # Clean accuracy
    clean_acc = model.evaluate(x, y, verbose=0)[1] * 100.0

    # Generate adversarial examples and evaluate
    x_adv = attack_fn(model, x, y, epsilon=epsilon)
    adv_acc = model.evaluate(x_adv, y, verbose=0)[1] * 100.0

    # Empirical robustness: average relative L2 perturbation
    perturbation = np.linalg.norm(
        (x_adv - x).reshape(len(x), -1), axis=1
    )
    input_norms = np.linalg.norm(x.reshape(len(x), -1), axis=1) + 1e-9
    empirical_robustness = np.mean(perturbation / input_norms) * 100.0

    # Per-class accuracy and disparity
    y_pred = np.argmax(model.predict(x, verbose=0), axis=1)
    class_accs = per_class_accuracy(y, y_pred, num_classes)
    accuracy_disparity = (max(class_accs) - min(class_accs)) * 100.0

    return {
        "clean_accuracy": clean_acc,
        "adversarial_accuracy": adv_acc,
        "empirical_robustness": empirical_robustness,
        "accuracy_disparity": accuracy_disparity,
        "per_class_accuracy": class_accs,
    }


def robustness_curve(
    model: tf.keras.Model,
    x: np.ndarray,
    y: np.ndarray,
    attack_fn: Callable,
    epsilons: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate model accuracy across a range of perturbation strengths.

    Sweeps epsilon from 0 to a maximum value, measuring how accuracy
    degrades as the attack budget increases. This produces the characteristic
    "robustness curve" used to compare defense methods.

    Args:
        model: A trained Keras model.
        x: Test images of shape (N, H, W, C).
        y: True integer labels of shape (N,).
        attack_fn: Attack function with signature
            (model, images, labels, epsilon) -> np.ndarray.
        epsilons: Array of epsilon values to evaluate. If None, defaults
            to 10 linearly-spaced values from 0 to 0.25.

    Returns:
        A tuple of (epsilons, accuracies) where both are NumPy arrays.
        Accuracies are in percentage (0-100).
    """
    if epsilons is None:
        epsilons = np.linspace(0, 0.25, 10)

    accuracies = []
    for eps in epsilons:
        x_adv = attack_fn(model, x, y, epsilon=eps)
        acc = model.evaluate(x_adv, y, verbose=0)[1] * 100.0
        accuracies.append(acc)

    return epsilons, np.array(accuracies)
