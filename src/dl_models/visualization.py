"""Visualization helpers for training curves and model outputs."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


def plot_training_history(history, output_path: Path, metric="accuracy") -> None:
    """Save loss and metric curves from a Keras History object."""
    hist = history.history
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(hist.get("loss", []), label="train")
    axes[0].plot(hist.get("val_loss", []), label="validation")
    axes[0].set_title("Loss")
    axes[0].legend()

    if metric in hist:
        axes[1].plot(hist.get(metric, []), label="train")
        axes[1].plot(hist.get(f"val_{metric}", []), label="validation")
        axes[1].set_title(metric.capitalize())
        axes[1].legend()
    else:
        axes[1].axis("off")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(matrix, class_names, output_path: Path, title="Confusion Matrix") -> None:
    """Save a confusion matrix figure."""
    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=class_names).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        xticks_rotation=45,
    )
    ax.set_title(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_reconstructions(original, reconstructed, output_path: Path, n_images=5) -> None:
    """Save original and reconstructed CIFAR-10 images."""
    n_images = min(n_images, len(original), len(reconstructed))
    fig, axes = plt.subplots(2, n_images, figsize=(3 * n_images, 6))
    for index in range(n_images):
        axes[0, index].imshow(np.clip(original[index].reshape(32, 32, 3), 0, 1))
        axes[0, index].set_title("Original")
        axes[0, index].axis("off")
        axes[1, index].imshow(np.clip(reconstructed[index].reshape(32, 32, 3), 0, 1))
        axes[1, index].set_title("Reconstructed")
        axes[1, index].axis("off")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
