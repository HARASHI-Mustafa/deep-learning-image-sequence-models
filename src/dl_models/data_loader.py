"""Dataset loading helpers based on TensorFlow/Keras datasets."""

from tensorflow.keras.datasets import cifar10, mnist


def load_cifar10():
    """Return the CIFAR-10 train and test splits."""
    return cifar10.load_data()


def load_mnist():
    """Return the MNIST train and test splits."""
    return mnist.load_data()
