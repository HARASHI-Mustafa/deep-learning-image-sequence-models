"""Compare CNN and LSTM models on MNIST classification."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dl_models.cnn_model import build_mnist_cnn
from dl_models.config import DEFAULT_BATCH_SIZE, DEFAULT_EPOCHS, FIGURES_DIR, METRICS_DIR, MNIST_CLASS_NAMES, ensure_output_dirs
from dl_models.data_loader import load_mnist
from dl_models.evaluation import evaluate_classifier, save_metrics
from dl_models.preprocessing import prepare_mnist_for_cnn, prepare_mnist_for_sequence
from dl_models.rnn_model import build_stacked_lstm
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

    (x_train, y_train), (x_test, y_test) = load_mnist()
    x_train_cnn, y_train_cat, x_test_cnn, y_test_cat = prepare_mnist_for_cnn(x_train, y_train, x_test, y_test, categorical=True)
    x_train_rnn, _, x_test_rnn, _ = prepare_mnist_for_sequence(x_train, y_train, x_test, y_test, categorical=True)

    cnn_model = build_mnist_cnn()
    rnn_model = build_stacked_lstm()

    cnn_history, cnn_time = train_model(cnn_model, x_train_cnn, y_train_cat, x_test_cnn, y_test_cat, args.epochs, args.batch_size)
    rnn_history, rnn_time = train_model(rnn_model, x_train_rnn, y_train_cat, x_test_rnn, y_test_cat, args.epochs, args.batch_size)

    cnn_metrics = evaluate_classifier(cnn_model, x_test_cnn, y_test_cat, categorical_labels=True)
    rnn_metrics = evaluate_classifier(rnn_model, x_test_rnn, y_test_cat, categorical_labels=True)

    comparison = {
        "cnn": {
            "loss": cnn_metrics["loss"],
            "accuracy": cnn_metrics["accuracy"],
            "train_time_seconds": cnn_time,
            "parameters": cnn_model.count_params(),
        },
        "rnn_lstm": {
            "loss": rnn_metrics["loss"],
            "accuracy": rnn_metrics["accuracy"],
            "train_time_seconds": rnn_time,
            "parameters": rnn_model.count_params(),
        },
    }

    plot_training_history(cnn_history, FIGURES_DIR / "comparison_mnist_cnn_training_curves.png")
    plot_training_history(rnn_history, FIGURES_DIR / "comparison_mnist_rnn_training_curves.png")
    plot_confusion_matrix(cnn_metrics["confusion_matrix"], MNIST_CLASS_NAMES, FIGURES_DIR / "comparison_mnist_cnn_confusion_matrix.png", "CNN Confusion Matrix")
    plot_confusion_matrix(rnn_metrics["confusion_matrix"], MNIST_CLASS_NAMES, FIGURES_DIR / "comparison_mnist_rnn_confusion_matrix.png", "RNN/LSTM Confusion Matrix")
    save_metrics(comparison, METRICS_DIR / "cnn_vs_rnn_mnist_comparison.json")


if __name__ == "__main__":
    main()
