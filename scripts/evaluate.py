#!/usr/bin/env python3
"""
Standalone evaluation script for adversarial robustness analysis.

Loads a saved model (or trains a fresh one) and runs a comprehensive
evaluation suite: metrics computation, robustness curves, per-class
analysis, and comparative benchmarks.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --model-path saved_model.h5 --epsilon 0.1
    python scripts/evaluate.py --sweep-epsilons --save-dir results/
"""

import argparse
import os
import sys

import numpy as np
from tabulate import tabulate

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.attacks import fgsm_attack
from src.evaluation import calculate_metrics, per_class_accuracy, robustness_curve
from src.models import build_classifier, load_data
from src.visualization import plot_class_accuracy, plot_perturbation_curve


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate adversarial robustness of a trained model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to a saved Keras model (.h5 or SavedModel directory). "
        "If not provided, evaluates a freshly initialized (untrained) model.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.05,
        help="FGSM perturbation budget for evaluation",
    )
    parser.add_argument(
        "--sweep-epsilons",
        action="store_true",
        help="Run robustness curve across multiple epsilon values",
    )
    parser.add_argument(
        "--num-epsilons",
        type=int,
        default=15,
        help="Number of epsilon values for robustness curve",
    )
    parser.add_argument(
        "--max-epsilon",
        type=float,
        default=0.3,
        help="Maximum epsilon for robustness curve sweep",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Directory to save plots",
    )
    return parser.parse_args()


def main() -> None:
    """Run the evaluation pipeline."""
    args = parse_args()

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    # ----------------------------------------------------------------
    # Load data and model
    # ----------------------------------------------------------------
    print("Loading MNIST dataset...")
    (_, _), (x_test, y_test) = load_data()
    print(f"  Test set: {x_test.shape}")

    if args.model_path:
        import tensorflow as tf

        print(f"Loading model from {args.model_path}...")
        model = tf.keras.models.load_model(args.model_path)
    else:
        print("No model path provided. Evaluating a freshly initialized model.")
        model = build_classifier()

    model.summary()

    # ----------------------------------------------------------------
    # Core metrics
    # ----------------------------------------------------------------
    print(f"\nEvaluating at epsilon = {args.epsilon}...")
    metrics = calculate_metrics(
        model, x_test, y_test, fgsm_attack, epsilon=args.epsilon
    )

    table = [
        ["Metric", "Value"],
        ["Clean Accuracy (%)", f"{metrics['clean_accuracy']:.2f}"],
        ["Adversarial Accuracy (%)", f"{metrics['adversarial_accuracy']:.2f}"],
        ["Empirical Robustness (%)", f"{metrics['empirical_robustness']:.2f}"],
        ["Accuracy Disparity (%)", f"{metrics['accuracy_disparity']:.2f}"],
    ]
    print("\n" + tabulate(table, headers="firstrow", tablefmt="grid"))

    # ----------------------------------------------------------------
    # Per-class breakdown
    # ----------------------------------------------------------------
    print("\nPer-class accuracy (clean):")
    for i, acc in enumerate(metrics["per_class_accuracy"]):
        bar = "#" * int(acc * 50)
        print(f"  Class {i}: {acc * 100:5.1f}%  {bar}")

    # ----------------------------------------------------------------
    # Robustness sweep
    # ----------------------------------------------------------------
    if args.sweep_epsilons:
        print(f"\nRunning robustness curve (0 to {args.max_epsilon}, "
              f"{args.num_epsilons} points)...")
        epsilons = np.linspace(0, args.max_epsilon, args.num_epsilons)
        eps_arr, accs = robustness_curve(model, x_test, y_test, fgsm_attack, epsilons)

        sweep_table = [["Epsilon", "Accuracy (%)"]]
        for e, a in zip(eps_arr, accs):
            sweep_table.append([f"{e:.4f}", f"{a:.2f}"])
        print("\n" + tabulate(sweep_table, headers="firstrow", tablefmt="grid"))

        save_path = (
            os.path.join(args.save_dir, "robustness_curve.png")
            if args.save_dir
            else None
        )
        plot_perturbation_curve(eps_arr, accs, save_path=save_path)

    # ----------------------------------------------------------------
    # Per-class visualization
    # ----------------------------------------------------------------
    y_pred_clean = np.argmax(model.predict(x_test, verbose=0), axis=1)
    x_adv = fgsm_attack(model, x_test, y_test, epsilon=args.epsilon)
    y_pred_adv = np.argmax(model.predict(x_adv, verbose=0), axis=1)

    clean_class_accs = per_class_accuracy(y_test, y_pred_clean)
    adv_class_accs = per_class_accuracy(y_test, y_pred_adv)

    save_path = (
        os.path.join(args.save_dir, "class_accuracy.png") if args.save_dir else None
    )
    plot_class_accuracy(clean_class_accs, adv_class_accs, save_path=save_path)

    if not args.save_dir:
        import matplotlib.pyplot as plt
        plt.show()
    else:
        print(f"\nPlots saved to {args.save_dir}/")

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
