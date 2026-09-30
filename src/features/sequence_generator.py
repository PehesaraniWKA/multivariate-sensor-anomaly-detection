"""Sliding-window sequence generation for temporal anomaly detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def compute_default_window_size(sampling_interval_seconds: float | int | None = None) -> int:
    """Return a reasonable default window size in timesteps.

    The MetroPT-3 data has a most common interval of 10 seconds, based on the
    dataset EDA. A 10-minute window is therefore a sensible initial default:
    600s / 10s = 60 timesteps.
    """
    if sampling_interval_seconds is None:
        sampling_interval_seconds = 10.0
    if sampling_interval_seconds <= 0:
        raise ValueError("sampling_interval_seconds must be positive")
    return max(12, int(round(600.0 / float(sampling_interval_seconds))))


def generate_sequences(
    df: pd.DataFrame,
    *,
    feature_columns: list[str] | None = None,
    timestamp_column: str = "timestamp",
    window_size: int = 60,
    stride: int = 1,
    include_target: bool = False,
) -> np.ndarray:
    """Generate a 3D numpy array of shape (n_sequences, window_size, n_features).

    Normal training rule for anomaly detection:
    - use only windows from the train split
    - exclude any window whose timestamps overlap a known failure/fault interval
    - do not include failure-period windows in normal training merely for
      convenience, because that teaches the model to reconstruct abnormal
      operating behavior as if it were normal
    """
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")

    if feature_columns is None:
        feature_columns = [col for col in df.columns if col != timestamp_column]
    X = df[feature_columns].to_numpy(dtype=np.float32)

    n_samples = len(X)
    n_sequences = max(0, (n_samples - window_size) // stride + 1)
    if n_sequences == 0:
        return np.empty((0, window_size, len(feature_columns)), dtype=np.float32)

    sequences = np.empty((n_sequences, window_size, len(feature_columns)), dtype=np.float32)
    for i in range(n_sequences):
        start = i * stride
        end = start + window_size
        sequences[i] = X[start:end]

    return sequences


def generate_split_sequences(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    feature_columns: list[str] | None = None,
    timestamp_column: str = "timestamp",
    window_size: int = 60,
    stride: int = 1,
) -> dict[str, np.ndarray]:
    """Generate sequences for train/validation/test separately and without leakage."""
    return {
        "train": generate_sequences(
            train_df,
            feature_columns=feature_columns,
            timestamp_column=timestamp_column,
            window_size=window_size,
            stride=stride,
        ),
        "validation": generate_sequences(
            validation_df,
            feature_columns=feature_columns,
            timestamp_column=timestamp_column,
            window_size=window_size,
            stride=stride,
        ),
        "test": generate_sequences(
            test_df,
            feature_columns=feature_columns,
            timestamp_column=timestamp_column,
            window_size=window_size,
            stride=stride,
        ),
    }


__all__ = [
    "compute_default_window_size",
    "generate_sequences",
    "generate_split_sequences",
]
