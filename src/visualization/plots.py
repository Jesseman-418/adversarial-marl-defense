"""
Visualization functions for adversarial robustness experiments.

Generates publication-quality plots for comparing model performance before
and after adversarial training, per-class accuracy breakdowns, robustness
curves, and comparative analyses across defense methods.
"""

import os
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

# Use a clean style for publication-quality figures
plt.style.use("seaborn-v0_8-whitegrid")

# Consistent color palette
COLORS = {
    "before": "#4C72B0",
    "after": "#DD8452",
    "clean": "#55A868",
    "adversarial": "#C44E52",
    "accent": "#8172B3",
    "params": "#64B5CD",
}


def _add_bar_labels(ax: plt.Axes, rects, fmt: str = "{:.1f}%") -> None:
    """Add value labels above bar chart rectangles."""
    for rect in rects:
        height = rect.get_height()
        ax.annotate(
            fmt.format(height),
            xy=(rect.get_x() + rect.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def plot_comparison(
    clean_before: float,
    adv_before: float,
    clean_after: float,
    adv_after: float,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot clean vs adversarial accuracy before and after training.

    Creates a grouped bar chart comparing model performance on clean and
    adversarial inputs, both before and after adversarial training.

    Args:
        clean_before: Clean accuracy before training (%).
        adv_before: Adversarial accuracy before training (%).
        clean_after: Clean accuracy after training (%).
        adv_after: Adversarial accuracy after training (%).
        save_path: If provided, saves the figure to this path.

    Returns:
        The matplotlib Figure object.
    """
    labels = ["Clean", "Adversarial"]
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    rects1 = ax.bar(
        x - width / 2,
        [clean_before, adv_before],
        width,
        label="Before Training",
        color=COLORS["before"],
        edgecolor="white",
    )
    rects2 = ax.bar(
        x + width / 2,
        [clean_after, adv_after],
        width,
        label="After Training",
        color=COLORS["after"],
        edgecolor="white",
    )

    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_title(
        "Model Performance: Clean vs Adversarial", fontsize=14, fontweight="bold"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.legend(fontsize=10)
    ax.set_ylim(0, 110)

    _add_bar_labels(ax, rects1)
    _add_bar_labels(ax, rects2)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_class_accuracy(
    clean_class_accs: List[float],
    adv_class_accs: List[float],
    num_classes: int = 10,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot per-class accuracy for clean and adversarial inputs.

    Creates side-by-side bar charts showing how accuracy varies across
    digit classes for both clean and adversarial evaluation.

    Args:
        clean_class_accs: Per-class accuracy on clean data (list of floats 0-1).
        adv_class_accs: Per-class accuracy on adversarial data (list of floats 0-1).
        num_classes: Number of classes.
        save_path: If provided, saves the figure to this path.

    Returns:
        The matplotlib Figure object.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    classes = list(range(num_classes))

    # Clean accuracy
    bars1 = ax1.bar(
        classes,
        [a * 100 for a in clean_class_accs],
        color=COLORS["clean"],
        edgecolor="white",
    )
    ax1.set_title("Clean Accuracy by Class", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Digit Class", fontsize=11)
    ax1.set_ylabel("Accuracy (%)", fontsize=11)
    ax1.set_xticks(classes)
    ax1.set_ylim(0, 110)
    _add_bar_labels(ax1, bars1)

    # Adversarial accuracy
    bars2 = ax2.bar(
        classes,
        [a * 100 for a in adv_class_accs],
        color=COLORS["adversarial"],
        edgecolor="white",
    )
    ax2.set_title("Adversarial Accuracy by Class", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Digit Class", fontsize=11)
    ax2.set_ylabel("Accuracy (%)", fontsize=11)
    ax2.set_xticks(classes)
    ax2.set_ylim(0, 110)
    _add_bar_labels(ax2, bars2)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_perturbation_curve(
    epsilons: np.ndarray,
    accuracies: np.ndarray,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot model accuracy vs perturbation strength (robustness curve).

    Visualizes how the model's accuracy degrades as the adversarial
    perturbation budget (epsilon) increases.

    Args:
        epsilons: Array of perturbation strengths.
        accuracies: Array of corresponding accuracies (%).
        save_path: If provided, saves the figure to this path.

    Returns:
        The matplotlib Figure object.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        epsilons,
        accuracies,
        marker="o",
        color=COLORS["adversarial"],
        linewidth=2,
        markersize=6,
    )
    ax.fill_between(epsilons, accuracies, alpha=0.15, color=COLORS["adversarial"])
    ax.set_title(
        "Robustness Curve: Accuracy vs Perturbation Strength",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlabel("Perturbation Strength ($\\epsilon$)", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_ylim(0, 105)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_training_progress(
    metrics_before: Dict[str, float],
    metrics_after: Dict[str, float],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot before/after comparison of all robustness metrics.

    Creates a grouped bar chart comparing clean accuracy, adversarial
    accuracy, empirical robustness, and accuracy disparity.

    Args:
        metrics_before: Dict from calculate_metrics() before training.
        metrics_after: Dict from calculate_metrics() after training.
        save_path: If provided, saves the figure to this path.

    Returns:
        The matplotlib Figure object.
    """
    metric_keys = [
        ("clean_accuracy", "Clean Acc (%)"),
        ("adversarial_accuracy", "Adv Acc (%)"),
        ("empirical_robustness", "Emp. Robustness (%)"),
        ("accuracy_disparity", "Acc. Disparity (%)"),
    ]

    labels = [label for _, label in metric_keys]
    before_vals = [metrics_before[k] for k, _ in metric_keys]
    after_vals = [metrics_after[k] for k, _ in metric_keys]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(
        x - width / 2,
        before_vals,
        width,
        label="Before Training",
        color=COLORS["before"],
        edgecolor="white",
    )
    rects2 = ax.bar(
        x + width / 2,
        after_vals,
        width,
        label="After Training",
        color=COLORS["after"],
        edgecolor="white",
    )

    ax.set_ylabel("Value (%)", fontsize=12)
    ax.set_title("Training Progress: All Metrics", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=10)
    ax.legend(fontsize=10)

    _add_bar_labels(ax, rects1, fmt="{:.2f}")
    _add_bar_labels(ax, rects2, fmt="{:.2f}")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_comparative_performance(
    model_names: List[str],
    clean_accs: List[float],
    adv_accs: List[float],
    param_counts: List[float],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot comparative performance across multiple defense methods.

    Creates a dual-axis chart with grouped bars for clean/adversarial
    accuracy and a line plot for parameter counts.

    Args:
        model_names: List of model/defense names.
        clean_accs: Clean accuracy for each model (%).
        adv_accs: Adversarial accuracy for each model (%).
        param_counts: Trainable parameters in millions for each model.
        save_path: If provided, saves the figure to this path.

    Returns:
        The matplotlib Figure object.
    """
    x = np.arange(len(model_names))
    width = 0.25

    fig, ax1 = plt.subplots(figsize=(12, 6))

    rects1 = ax1.bar(
        x - width / 2,
        clean_accs,
        width,
        label="Clean Accuracy (%)",
        color=COLORS["clean"],
        edgecolor="white",
    )
    rects2 = ax1.bar(
        x + width / 2,
        adv_accs,
        width,
        label="Adversarial Accuracy (%)",
        color=COLORS["adversarial"],
        edgecolor="white",
    )
    ax1.set_xlabel("Model", fontsize=12)
    ax1.set_ylabel("Accuracy (%)", fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, rotation=20, ha="right", fontsize=10)
    ax1.set_ylim(0, 110)

    # Secondary axis for parameter count
    ax2 = ax1.twinx()
    ax2.plot(
        x,
        param_counts,
        color=COLORS["params"],
        marker="D",
        linestyle="--",
        linewidth=2,
        label="Parameters (M)",
    )
    ax2.set_ylabel("Parameters (M)", fontsize=12, color=COLORS["params"])
    ax2.tick_params(axis="y", labelcolor=COLORS["params"])
    ax2.set_ylim(bottom=0)

    fig.suptitle(
        "Comparative Performance Across Defense Methods",
        fontsize=14,
        fontweight="bold",
    )

    _add_bar_labels(ax1, rects1, fmt="{:.1f}")
    _add_bar_labels(ax1, rects2, fmt="{:.1f}")

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        fontsize=10,
    )

    plt.tight_layout(rect=[0, 0.08, 1, 0.95])
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_disparity_analysis(
    class_ratios: List[str],
    standard_disparities: List[float],
    our_disparities: List[float],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot class disparity analysis across imbalance ratios.

    Compares accuracy disparity between a standard model and the
    adversarially-trained model under different class imbalance scenarios.

    Args:
        class_ratios: Labels for each class ratio scenario (e.g., ["1:1", "5:1"]).
        standard_disparities: Disparity values for the standard model (%).
        our_disparities: Disparity values for the adversarially-trained model (%).
        save_path: If provided, saves the figure to this path.

    Returns:
        The matplotlib Figure object.
    """
    x = np.arange(len(class_ratios))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    rects1 = ax.bar(
        x - width / 2,
        standard_disparities,
        width,
        label="Standard Model",
        color=COLORS["before"],
        edgecolor="white",
    )
    rects2 = ax.bar(
        x + width / 2,
        our_disparities,
        width,
        label="Our Model (Adv. Trained)",
        color=COLORS["after"],
        edgecolor="white",
    )

    ax.set_ylabel("Accuracy Disparity (%)", fontsize=12)
    ax.set_title("Class Disparity Analysis", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(class_ratios, fontsize=11)
    ax.legend(fontsize=10)

    _add_bar_labels(ax, rects1)
    _add_bar_labels(ax, rects2)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
