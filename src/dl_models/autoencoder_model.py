"""Dense autoencoder model for CIFAR-10 reconstruction."""

from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Model


def build_dense_cifar10_autoencoder(input_dim=32 * 32 * 3, latent_dim=64):
    """Build a dense autoencoder for flattened CIFAR-10 images."""
    input_layer = Input(shape=(input_dim,), name="cifar10_flat_input")
    encoded = Dense(1024, activation="relu")(input_layer)
    encoded = Dense(512, activation="relu")(encoded)
    bottleneck = Dense(latent_dim, activation="relu", name="latent_space")(encoded)
    decoded = Dense(512, activation="relu")(bottleneck)
    decoded = Dense(1024, activation="relu")(decoded)
    output_layer = Dense(input_dim, activation="sigmoid", name="reconstruction")(decoded)

    autoencoder = Model(input_layer, output_layer, name="dense_cifar10_autoencoder")
    autoencoder.compile(optimizer="adam", loss="mse")
    return autoencoder
