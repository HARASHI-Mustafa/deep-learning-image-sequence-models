"""Train a dense autoencoder for CIFAR-10 image reconstruction."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from dl_models.autoencoder_model import build_dense_cifar10_autoencoder
from dl_models.config import DEFAULT_AUTOENCODER_BATCH_SIZE, DEFAULT_EPOCHS, FIGURES_DIR, METRICS_DIR, ensure_output_dirs
from dl_models.data_loader import load_cifar10
from dl_models.evaluation import save_metrics
from dl_models.preprocessing import prepare_cifar10_for_autoencoder
from dl_models.training import train_autoencoder
from dl_models.visualization import plot_reconstructions, plot_training_history


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_AUTOENCODER_BATCH_SIZE)
    parser.add_argument("--examples", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_output_dirs()

    (x_train, _), (x_test, _) = load_cifar10()
    x_train_flat, x_test_flat = prepare_cifar10_for_autoencoder(x_train, x_test)

    autoencoder = build_dense_cifar10_autoencoder()
    history, train_time = train_autoencoder(autoencoder, x_train_flat, x_test_flat, args.epochs, args.batch_size)
    evaluation_loss = float(autoencoder.evaluate(x_test_flat, x_test_flat, verbose=0))
    reconstructed = autoencoder.predict(x_test_flat[: args.examples], verbose=0)

    plot_training_history(history, FIGURES_DIR / "autoencoder_cifar10_loss_curves.png", metric="accuracy")
    plot_reconstructions(x_test_flat[: args.examples], reconstructed, FIGURES_DIR / "autoencoder_cifar10_reconstructions.png", args.examples)
    save_metrics(
        {
            "reconstruction_mse": evaluation_loss,
            "train_time_seconds": train_time,
            "parameters": autoencoder.count_params(),
        },
        METRICS_DIR / "autoencoder_cifar10_metrics.json",
    )


if __name__ == "__main__":
    main()
