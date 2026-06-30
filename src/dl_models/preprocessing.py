"""Preprocessing utilities for image and sequence experiments."""

import numpy as np
from tensorflow.keras.utils import to_categorical


def normalize_images(x: np.ndarray) -> np.ndarray:
    """Scale image pixels to the [0, 1] range."""
    return x.astype("float32") / 255.0


def prepare_cifar10_for_cnn(x_train, y_train, x_test, y_test):
    """Normalize CIFAR-10 images for sparse-label CNN classification."""
    return normalize_images(x_train), y_train, normalize_images(x_test), y_test


def prepare_cifar10_for_autoencoder(x_train, x_test):
    """Flatten CIFAR-10 images for a dense autoencoder."""
    train = normalize_images(x_train).reshape((x_train.shape[0], -1))
    test = normalize_images(x_test).reshape((x_test.shape[0], -1))
    return train, test


def prepare_mnist_for_sequence(x_train, y_train, x_test, y_test, categorical=False):
    """Represent MNIST images as 28-step sequences of 28 features."""
    train = normalize_images(x_train).reshape((-1, 28, 28))
    test = normalize_images(x_test).reshape((-1, 28, 28))
    if categorical:
        return train, to_categorical(y_train, 10), test, to_categorical(y_test, 10)
    return train, y_train, test, y_test


def prepare_mnist_for_cnn(x_train, y_train, x_test, y_test, categorical=False):
    """Normalize and reshape MNIST images for CNN classification."""
    train = normalize_images(x_train).reshape((-1, 28, 28, 1))
    test = normalize_images(x_test).reshape((-1, 28, 28, 1))
    if categorical:
        return train, to_categorical(y_train, 10), test, to_categorical(y_test, 10)
    return train, y_train, test, y_test
