"""Training helpers shared by scripts and notebooks."""

from time import perf_counter


def train_model(model, x_train, y_train, x_val, y_val, epochs=3, batch_size=128, verbose=1):
    """Train a supervised model and return its history plus elapsed time."""
    start = perf_counter()
    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(x_val, y_val),
        verbose=verbose,
    )
    return history, perf_counter() - start


def train_autoencoder(model, x_train, x_val, epochs=3, batch_size=256, verbose=1):
    """Train an autoencoder to reconstruct its inputs."""
    start = perf_counter()
    history = model.fit(
        x_train,
        x_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(x_val, x_val),
        verbose=verbose,
    )
    return history, perf_counter() - start
