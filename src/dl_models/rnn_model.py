"""RNN/LSTM architectures for sequence-based MNIST classification."""

from tensorflow.keras.layers import Dense, Dropout, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam


def build_simple_lstm(input_shape=(28, 28), num_classes=10):
    """Build a compact LSTM classifier with sparse labels."""
    model = Sequential(
        [
            LSTM(128, input_shape=input_shape),
            Dense(num_classes, activation="softmax"),
        ],
        name="mnist_lstm",
    )
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_stacked_lstm(input_shape=(28, 28), num_classes=10):
    """Build a deeper LSTM model for CNN vs RNN comparison."""
    model = Sequential(
        [
            LSTM(128, return_sequences=True, input_shape=input_shape),
            Dropout(0.2),
            LSTM(64, return_sequences=False),
            Dropout(0.2),
            Dense(128, activation="relu"),
            Dropout(0.5),
            Dense(num_classes, activation="softmax"),
        ],
        name="mnist_stacked_lstm",
    )
    model.compile(optimizer=Adam(), loss="categorical_crossentropy", metrics=["accuracy"])
    return model
