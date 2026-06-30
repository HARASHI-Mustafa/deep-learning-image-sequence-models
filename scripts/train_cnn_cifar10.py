"""Train a CNN classifier on CIFAR-10."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dl_models.cnn_model import build_cifar10_cnn
from dl_models.config import CIFAR10_CLASS_NAMES, DEFAULT_BATCH_SIZE, DEFAULT_EPOCHS, FIGURES_DIR, METRICS_DIR, ensure_output_dirs
from dl_models.data_loader import load_cifar10
from dl_models.evaluation import evaluate_classifier, save_metrics
from dl_models.preprocessing import prepare_cifar10_for_cnn
from dl_models.training import train_model
from dl_models.visualization import plot_confusion_matrix, plot_training_history


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_output_dirs()

    (x_train, y_train), (x_test, y_test) = load_cifar10()
    x_train, y_train, x_test, y_test = prepare_cifar10_for_cnn(x_train, y_train, x_test, y_test)

    model = build_cifar10_cnn()
    history, train_time = train_model(model, x_train, y_train, x_test, y_test, args.epochs, args.batch_size)
    metrics = evaluate_classifier(model, x_test, y_test)
    metrics["train_time_seconds"] = train_time
    metrics["parameters"] = model.count_params()

    plot_training_history(history, FIGURES_DIR / "cnn_cifar10_training_curves.png")
    plot_confusion_matrix(metrics["confusion_matrix"], CIFAR10_CLASS_NAMES, FIGURES_DIR / "cnn_cifar10_confusion_matrix.png")
    save_metrics(metrics, METRICS_DIR / "cnn_cifar10_metrics.json")


if __name__ == "__main__":
    main()
