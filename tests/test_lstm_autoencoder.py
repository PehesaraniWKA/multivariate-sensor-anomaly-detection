import numpy as np
import pandas as pd
import pytest
import torch

from features.sequence_generator import generate_split_sequences
from models.lstm_autoencoder import LSTMAutoencoder
from scripts.run_weighted_lstm_experiment import _bounded_mean_one_weights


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
    with torch.no_grad():
        target = torch.from_numpy(X).to(model.device)
        expected_error = (
            (target - model.model(target)) ** 2
        ).mean(dim=(1, 2)).cpu().numpy()

    assert reconstructed.shape == X.shape
    assert error.shape == (16,)
    assert np.all(np.isfinite(error))
    np.testing.assert_allclose(error, expected_error, rtol=1e-6, atol=1e-7)


def test_feature_weighted_reconstruction_error_matches_weighted_feature_mse():
    model = LSTMAutoencoder(
        config={
            "input_dim": 2,
            "hidden_dim": 8,
            "latent_dim": 4,
            "batch_size": 4,
            "epochs": 1,
            "window_size": 12,
            "random_state": 7,
        }
    )
    X = np.random.default_rng(7).normal(size=(3, 12, 2)).astype(np.float32)
    with torch.no_grad():
        target = torch.from_numpy(X).to(model.device)
        squared_error = (target - model.model(target)) ** 2
        expected = (
            squared_error * torch.tensor([0.5, 1.5], device=model.device)
        ).mean(dim=(1, 2)).cpu().numpy()

    model.feature_weights = torch.tensor([0.5, 1.5], device=model.device)

    np.testing.assert_allclose(
        model.compute_reconstruction_error(X),
        expected,
        rtol=1e-6,
        atol=1e-7,
    )


def test_feature_weights_must_match_input_dimension_and_be_positive():
    for weights in ([1.0], [1.0, 0.0], [1.0, float("nan")]):
        with pytest.raises(ValueError, match="feature_weights"):
            LSTMAutoencoder(
                config={
                    "input_dim": 2,
                    "hidden_dim": 8,
                    "latent_dim": 4,
                    "feature_weights": weights,
                }
            )


def test_training_error_weights_are_bounded_and_mean_one():
    weights = _bounded_mean_one_weights(np.array([1.0, 3.0, 20.0]))

    assert weights.mean() == pytest.approx(1.0)
    assert np.all(weights >= 0.5)
    assert np.all(weights <= 2.0)
    assert weights[2] < weights[0]


def test_weighted_lstm_training_and_saved_scoring_keep_feature_weights(tmp_path):
    sequences = torch.randn(8, 6, 2)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(sequences),
        batch_size=4,
        shuffle=False,
    )
    model = LSTMAutoencoder(
        config={
            "input_dim": 2,
            "hidden_dim": 4,
            "latent_dim": 2,
            "batch_size": 4,
            "epochs": 1,
            "patience": 1,
            "window_size": 6,
            "random_state": 3,
            "feature_weights": [0.5, 1.5],
            "checkpoint_path": str(tmp_path),
            "tensorboard_logdir": "",
        }
    )
    model.fit(loader, validation_sequences=loader, early_stopping=False)
    expected_scores = model.compute_reconstruction_error(sequences)
    model.save(tmp_path / "model")

    restored = LSTMAutoencoder.load(tmp_path / "model")

    torch.testing.assert_close(restored.feature_weights, model.feature_weights)
    np.testing.assert_allclose(
        restored.compute_reconstruction_error(sequences),
        expected_scores,
        rtol=1e-6,
        atol=1e-7,
    )
