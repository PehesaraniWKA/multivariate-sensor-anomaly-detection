"""Lazy dataset that yields sliding windows without materializing all sequences.

This avoids building a giant (n_windows, window_size, n_features) numpy array
in memory by indexing into the original time-series on demand.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
import torch


def _normalise_failure_windows(
    failure_windows: Iterable[dict[str, str] | tuple[str, str] | tuple[pd.Timestamp, pd.Timestamp]] | None,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Validate and normalize documented failure windows to timestamp pairs."""
    if failure_windows is None:
        return []

    normalized: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for window in failure_windows:
        if isinstance(window, dict):
            start_value = window.get("start") or window.get("begin")
            end_value = window.get("end") or window.get("stop")
        else:
            start_value, end_value = window

        if start_value is None or end_value is None:
            continue

        start = pd.to_datetime(start_value)
        end = pd.to_datetime(end_value)
        if pd.isna(start) or pd.isna(end):
            continue
        normalized.append((start, end))
    return normalized


def filter_failure_windows(
    df: pd.DataFrame,
    *,
    timestamp_column: str = "timestamp",
    failure_windows: Iterable[dict[str, str] | tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Return a dataframe with any row that falls inside a documented failure interval removed."""
    if failure_windows is None:
        return df.copy()

    if timestamp_column not in df.columns:
        return df.copy()

    ts = pd.to_datetime(df[timestamp_column], errors="coerce")
    valid = pd.Series(True, index=df.index)
    for start, end in _normalise_failure_windows(failure_windows):
        valid &= ~((ts >= start) & (ts <= end))
    return df.loc[valid].reset_index(drop=True)


class WindowDataset(torch.utils.data.Dataset):
    """Torch Dataset that yields sliding windows from a 2D array or DataFrame.

    Each item is a torch.FloatTensor of shape (window_size, n_features).
    """

    def __init__(
        self,
        data: pd.DataFrame | np.ndarray,
        *,
        feature_columns: list[str] | None = None,
        timestamp_column: str = "timestamp",
        window_size: int = 60,
        stride: int = 1,
        dtype=np.float32,
        failure_windows: Iterable[dict[str, str] | tuple[str, str]] | None = None,
    ) -> None:
        if window_size <= 0:
            raise ValueError("window_size must be positive")
        if stride <= 0:
            raise ValueError("stride must be positive")

        if isinstance(data, pd.DataFrame):
            if feature_columns is None:
                feature_columns = [c for c in data.columns if c != timestamp_column]
            self._df = data.copy()
            self._array = self._df[feature_columns].to_numpy(dtype=dtype)
            self.n_features = len(feature_columns)
        elif isinstance(data, np.ndarray):
            if data.ndim != 2:
                raise ValueError("numpy data must be 2D: (n_samples, n_features)")
            self._df = None
            self._array = data.astype(dtype)
            self.n_features = self._array.shape[1]
        else:
            raise TypeError("data must be a pandas.DataFrame or a 2D numpy.ndarray")

        self.window_size = int(window_size)
        self.stride = int(stride)
        self.failure_windows = _normalise_failure_windows(failure_windows)
        self.timestamp_column = timestamp_column
        self.n_samples = self._array.shape[0]
        self._valid_start_indices = self._compute_valid_start_indices()
        self.n_windows = len(self._valid_start_indices)

    def _compute_valid_start_indices(self) -> list[int]:
        if self.failure_windows and self._df is not None and self.timestamp_column in self._df.columns:
            timestamps = pd.to_datetime(self._df[self.timestamp_column], errors="coerce")
            valid_starts: list[int] = []
            for start in range(0, max(0, self.n_samples - self.window_size + 1), self.stride):
                window_ts = timestamps.iloc[start : start + self.window_size]
                if window_ts.empty:
                    continue
                if any((window_ts.iloc[0] <= end) and (window_ts.iloc[-1] >= start_ts) for start_ts, end in self.failure_windows):
                    continue
                valid_starts.append(start)
            return valid_starts
        return list(range(0, max(0, self.n_samples - self.window_size + 1), self.stride))

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int) -> torch.Tensor:
        if idx < 0:
            idx = self.n_windows + idx
        if idx < 0 or idx >= self.n_windows:
            raise IndexError("index out of range")
        start = self._valid_start_indices[idx]
        end = start + self.window_size
        window = self._array[start:end]
        return torch.from_numpy(window.astype(np.float32))


__all__ = ["WindowDataset", "filter_failure_windows"]
