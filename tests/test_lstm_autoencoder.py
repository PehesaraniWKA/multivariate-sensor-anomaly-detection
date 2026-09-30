import numpy as np
import pandas as pd

from features.sequence_generator import generate_split_sequences
from models.lstm_autoencoder import LSTMAutoencoder


def make_split_df(start_time, n_rows, freq="10s"):
    timestamps = pd.date_range(start=start_time, periods=n_rows, freq=freq)
    values = np.linspace(0.0, 1.0, n_rows, dtype=np.float32)
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "sensor_a": np.sin(values * 4.0),
            "sensor_b": np.cos(values * 3.0),
        }
    )
    return df


def test_sequence_generation_creates_split_specific_windows():
    train = make_split_df("2020-01-01 00:00:00", 200)
    validation = make_split_df("2020-01-02 00:00:00", 100)
    test = make_split_df("2020-01-03 00:00:00", 100)

    splits = generate_split_sequences(
        train,
        validation,
        test,
        feature_columns=["sensor_a", "sensor_b"],
        window_size=12,
        stride=6,
        timestamp_column="timestamp",
    )

    assert splits["train"].shape[1:] == (12, 2)
    assert splits["validation"].shape[1:] == (12, 2)
    assert splits["test"].shape[1:] == (12, 2)


def test_lstm_autoencoder_forward_and_reconstruction_error():
    config = {
        "input_dim": 2,
        "hidden_dim": 8,
        "latent_dim": 4,
        "num_layers": 1,
        "dropout": 0.0,
        "batch_size": 4,
        "learning_rate": 1e-3,
        "epochs": 1,
        "patience": 1,
        "window_size": 12,
        "random_state": 7,
    }
    model = LSTMAutoencoder(config=config)
    X = np.random.randn(16, 12, 2).astype(np.float32)

    reconstructed = model.forward(X)
    error = model.compute_reconstruction_error(X)

    assert reconstructed.shape == X.shape
    assert error.shape == (16,)
    assert np.all(np.isfinite(error))
