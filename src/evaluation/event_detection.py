"""Anomaly event grouping and failure-warning utilities."""

from __future__ import annotations

from typing import Iterable

import numpy as np


def group_anomaly_events(
    labels: Iterable[int] | Iterable[bool] | np.ndarray,
    *,
    min_length: int = 1,
    merge_gap: int = 0,
) -> list[tuple[int, int]]:
    """Group consecutive anomaly labels into contiguous warning events.

    Args:
        labels: Sequence of 0/1 or bool values.
        min_length: Minimum consecutive anomaly length to keep.
        merge_gap: Merge events separated by at most this many normal points.
    """
    arr = np.asarray(labels, dtype=int)
    arr = arr.reshape(-1)
    if min_length < 1:
        raise ValueError("min_length must be >= 1")
    if merge_gap < 0:
        raise ValueError("merge_gap must be >= 0")

    events: list[tuple[int, int]] = []
    start: int | None = None
    for idx, value in enumerate(arr):
        if value and start is None:
            start = idx
        elif (not value or idx == len(arr) - 1) and start is not None:
            end = idx - 1 if not value else idx
            if end - start + 1 >= min_length:
                events.append((start, end))
            start = None

    if start is not None and len(arr) - start >= min_length:
        events.append((start, len(arr) - 1))

    if merge_gap > 0 and len(events) > 1:
        merged: list[tuple[int, int]] = [events[0]]
        for start_idx, end_idx in events[1:]:
            last_start, last_end = merged[-1]
            if start_idx <= last_end + merge_gap + 1:
                merged[-1] = (last_start, max(last_end, end_idx))
            else:
                merged.append((start_idx, end_idx))
        events = merged

    return events


__all__ = ["group_anomaly_events"]
