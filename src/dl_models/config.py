"""Shared paths and experiment constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"
METRICS_DIR = OUTPUTS_DIR / "metrics"

CIFAR10_IMAGE_SHAPE = (32, 32, 3)
MNIST_IMAGE_SHAPE = (28, 28, 1)
MNIST_SEQUENCE_SHAPE = (28, 28)
NUM_CLASSES = 10

CIFAR10_CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

MNIST_CLASS_NAMES = [str(index) for index in range(NUM_CLASSES)]

DEFAULT_BATCH_SIZE = 128
DEFAULT_AUTOENCODER_BATCH_SIZE = 256
DEFAULT_EPOCHS = 3


def ensure_output_dirs() -> None:
    """Create output directories used by scripts."""
    for directory in (FIGURES_DIR, MODELS_DIR, METRICS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
