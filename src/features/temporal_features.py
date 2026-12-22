"""Window-level feature extraction for temporal anomaly detection."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from data.window_dataset import valid_window_start_indices


CONTINUOUS_WINDOW_STATS = (
    "mean",
    "std",
    "min",
    "max",
    "range",
    "median",
    "iqr",
    "first_last",
    "linear_slope",
)


def extract_temporal_features(
    df: pd.DataFrame,
    *,
    continuous_features: Iterable[str],
    state_features: Iterable[str],
    timestamp_column: str = "timestamp",
    window_size: int = 60,
    stride: int = 6,
    max_gap_seconds: float | None = 60.0,
    failure_windows: Iterable[dict[str, str] | tuple[str, str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract causal, in-window temporal features and aligned timestamps."""
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")

    continuous = [column for column in continuous_features if column in df]
    states = [column for column in state_features if column in df]
    if timestamp_column not in df:
        raise ValueError(f"Missing timestamp column: {timestamp_column}")
    if not continuous and not states:
        raise ValueError("At least one continuous or state feature is required")

    starts = valid_window_start_indices(
        df,
        timestamp_column=timestamp_column,
        window_size=window_size,
        stride=stride,
        max_gap_seconds=max_gap_seconds,
        failure_windows=failure_windows,
    )
    if not starts:
        return (
            pd.DataFrame(),
            pd.DataFrame(columns=["window_start", "window_end"]),
        )

    timestamps = pd.to_datetime(df[timestamp_column], errors="raise")
    feature_columns: dict[str, np.ndarray] = {}
    positions = np.arange(window_size, dtype=float)
    position_centered = positions - positions.mean()
    position_denominator = float(
        np.dot(position_centered, position_centered)
    )

    for column in continuous:
        values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
        if np.isnan(values).any():
            raise ValueError(
                f"Continuous feature {column} contains missing values"
            )
        windows = np.lib.stride_tricks.sliding_window_view(
            values,
            window_size,
        )[np.asarray(starts, dtype=int)]
        mean = windows.mean(axis=1)
        std = windows.std(axis=1, ddof=0)
        minimum = windows.min(axis=1)
        maximum = windows.max(axis=1)
        median = np.median(windows, axis=1)
        q25, q75 = np.quantile(windows, [0.25, 0.75], axis=1)
        value_centered = windows - windows.mean(axis=1, keepdims=True)
        if position_denominator > 0:
            slope = (
                np.dot(
                    value_centered,
                    position_centered,
                )
                / position_denominator
            )
        else:
            slope = np.zeros(len(windows), dtype=float)
        feature_columns.update({
            f"{column}__mean": mean,
            f"{column}__std": std,
            f"{column}__min": minimum,
            f"{column}__max": maximum,
            f"{column}__range": maximum - minimum,
            f"{column}__median": median,
            f"{column}__iqr": q75 - q25,
            f"{column}__first_last": windows[:, -1] - windows[:, 0],
            f"{column}__linear_slope": slope,
        })

    for column in states:
        values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
        if np.isnan(values).any():
            raise ValueError(
                f"State feature {column} contains missing values"
            )
        windows = np.lib.stride_tricks.sliding_window_view(
            values,
            window_size,
        )[np.asarray(starts, dtype=int)]
        feature_columns[f"{column}__on_fraction"] = np.mean(
            windows > 0.5,
            axis=1,
        )
        feature_columns[f"{column}__transition_count"] = np.count_nonzero(
            windows[:, 1:] != windows[:, :-1],
            axis=1,
        ).astype(float)

    features = pd.DataFrame(feature_columns)
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Temporal feature extraction produced non-finite values")

    ends = np.asarray(starts, dtype=int) + window_size - 1
    timestamps_frame = pd.DataFrame({
        "window_start": timestamps.iloc[np.asarray(starts, dtype=int)].reset_index(
            drop=True
        ),
        "window_end": timestamps.iloc[ends].reset_index(drop=True),
    })
    return features, timestamps_frame


__all__ = [
    "CONTINUOUS_WINDOW_STATS",
    "extract_temporal_features",
]
