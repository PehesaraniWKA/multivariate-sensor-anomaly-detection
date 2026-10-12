"""Timestamp-aware anomaly event grouping and conservative failure matching.

The project evaluates industrial anomaly alerts as events rather than as isolated
observation spikes. A detection is considered valid only when it overlaps a known
failure window; early-warning behavior is not treated as a direct match unless the
caller explicitly opts into a non-zero pre-window.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd


def _as_timedelta(value: str | int | float | pd.Timedelta | None, *, default: pd.Timedelta) -> pd.Timedelta:
    if value is None:
        return default
    if isinstance(value, pd.Timedelta):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return pd.to_timedelta(float(value), unit="s")
    if isinstance(value, str):
        return pd.to_timedelta(value)
    raise TypeError(f"Unsupported time-like value: {value!r}")


def _normalise_failure_windows(
    failure_windows: Iterable[tuple[Any, Any] | dict[str, Any]],
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    normalized: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for window in failure_windows:
        if isinstance(window, dict):
            start_value = window.get("start") or window.get("begin")
            end_value = window.get("end") or window.get("stop")
        else:
            start_value, end_value = window

        start = pd.to_datetime(start_value)
        end = pd.to_datetime(end_value)
        if pd.isna(start) or pd.isna(end):
            continue
        if end < start:
            start, end = end, start
        normalized.append((start, end))
    return normalized


def group_anomaly_events(
    labels: Iterable[int] | Iterable[bool] | np.ndarray,
    *,
    min_length: int = 1,
    merge_gap: int = 0,
) -> list[tuple[int, int]]:
    """Group consecutive anomaly labels into contiguous runs.

    This helper preserves the historical project behavior for label-based grouping,
    and it can also be used by the timestamp-aware detector before merging by time.
    """
    arr = np.asarray(labels, dtype=int).reshape(-1)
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


def detect_anomaly_events(
    timestamps: Sequence[Any] | pd.Series | pd.DatetimeIndex,
    *,
    predictions: Sequence[int | bool] | np.ndarray | None = None,
    anomaly_scores: Sequence[float] | np.ndarray | None = None,
    max_gap: str | int | float | pd.Timedelta = "60s",
    min_duration: str | int | float | pd.Timedelta = "0s",
    min_anomaly_count: int = 1,
    model: str = "unknown",
) -> pd.DataFrame:
    """Convert a timestamped anomaly series into a structured anomaly-event table.

    A conservative rule is used for event matching: only anomaly events that
    overlap a documented failure interval count as a detection. Early warnings are
    not treated as detections unless the caller explicitly uses a dedicated failure
    matching helper with a non-zero pre-window.

    Args:
        timestamps: Timestamp series aligned to the input observations.
        predictions: Binary anomaly decisions aligned to timestamps.
        anomaly_scores: Optional raw anomaly scores aligned to timestamps.
        max_gap: Maximum time gap between two anomalous observations that still
            belong to the same event. This value is interpreted as a timedelta.
        min_duration: Minimum duration for a kept event. Events shorter than this
            are discarded.
        min_anomaly_count: Minimum number of anomalous observations required in an
            event before it is retained.
        model: Model name to store in the output table.

    Returns:
        A DataFrame with columns:
        event_id, start_time, end_time, duration, anomaly_count, max_score,
        mean_score, model.
    """
    ts = pd.to_datetime(pd.Series(timestamps), errors="raise")
    if predictions is None:
        if anomaly_scores is None:
            raise ValueError("Either predictions or anomaly_scores must be provided")
        predictions = np.asarray(anomaly_scores, dtype=float) > 0
    pred = np.asarray(predictions, dtype=int).reshape(-1)
    if ts.shape[0] != pred.shape[0]:
        raise ValueError("timestamps and predictions must have the same length")

    if anomaly_scores is None:
        scores = np.zeros_like(pred, dtype=float)
    else:
        scores = np.asarray(anomaly_scores, dtype=float).reshape(-1)
        if scores.shape[0] != pred.shape[0]:
            raise ValueError("anomaly_scores and predictions must have the same length")

    max_gap_td = _as_timedelta(max_gap, default=pd.Timedelta("0s"))
    min_duration_td = _as_timedelta(min_duration, default=pd.Timedelta("0s"))
    if min_anomaly_count < 1:
        raise ValueError("min_anomaly_count must be >= 1")

    raw_events: list[tuple[int, int]] = []
    start_idx: int | None = None
    for idx, value in enumerate(pred):
        if value and start_idx is None:
            start_idx = idx
        elif (not value) and start_idx is not None:
            raw_events.append((start_idx, idx - 1))
            start_idx = None
    if start_idx is not None:
        raw_events.append((start_idx, len(pred) - 1))

    if not raw_events:
        return pd.DataFrame(
            columns=[
                "event_id",
                "start_time",
                "end_time",
                "duration",
                "anomaly_count",
                "max_score",
                "mean_score",
                "model",
            ],
            dtype=object,
        )

    merged_events: list[list[int]] = [[raw_events[0][0], raw_events[0][1]]]
    for start_idx, end_idx in raw_events[1:]:
        last_start, last_end = merged_events[-1]
        gap = ts.iloc[start_idx] - ts.iloc[last_end]
        if gap <= max_gap_td and gap >= pd.Timedelta(0):
            merged_events[-1][1] = end_idx
        else:
            merged_events.append([start_idx, end_idx])

    rows: list[dict[str, Any]] = []
    for event_id, (start_idx, end_idx) in enumerate(merged_events, start=1):
        start_time = ts.iloc[start_idx]
        end_time = ts.iloc[end_idx]
        duration = end_time - start_time
        anomaly_slice = pred[start_idx : end_idx + 1]
        score_slice = scores[start_idx : end_idx + 1]
        anomaly_count = int(np.sum(anomaly_slice > 0))
        if anomaly_count < min_anomaly_count:
            continue
        if duration < min_duration_td:
            continue

        rows.append(
            {
                "event_id": event_id,
                "start_time": start_time,
                "end_time": end_time,
                "duration": duration,
                "anomaly_count": anomaly_count,
                "max_score": float(np.max(score_slice)),
                "mean_score": float(np.mean(score_slice)),
                "model": model,
            }
        )

    return pd.DataFrame(rows, columns=[
        "event_id",
        "start_time",
        "end_time",
        "duration",
        "anomaly_count",
        "max_score",
        "mean_score",
        "model",
    ])


def match_events_to_failures(
    events: pd.DataFrame,
    failure_windows: Iterable[tuple[Any, Any] | dict[str, Any]],
    *,
    match_rule: str = "overlap",
    pre_window: str | int | float | pd.Timedelta = "0s",
    post_window: str | int | float | pd.Timedelta = "0s",
) -> pd.DataFrame:
    """Match event rows to known failure windows.

    Conservative rule: default `match_rule="overlap"` counts an event as detected
    only when it overlaps a failure interval. The implementation also supports
    pre- and post-window checks for explicit early-warning or trailing-window
    analysis, but these are disabled by default and should not be used to claim an
    early warning without a documented evaluation policy.
    """
    if events.empty:
        out = events.copy()
        out["matched_failure_id"] = pd.Series(dtype="Int64")
        out["detected"] = pd.Series(dtype=bool)
        return out

    failure_windows = _normalise_failure_windows(failure_windows)
    pre_td = _as_timedelta(pre_window, default=pd.Timedelta("0s"))
    post_td = _as_timedelta(post_window, default=pd.Timedelta("0s"))
    match_rule = match_rule.lower()

    if match_rule not in {"overlap", "before", "after", "overlap_or_before", "overlap_or_after"}:
        raise ValueError(f"Unsupported match_rule: {match_rule!r}")

    out = events.copy()
    out["matched_failure_id"] = -1
    out["detected"] = False

    for event_idx, row in out.iterrows():
        event_start = pd.Timestamp(row["start_time"])
        event_end = pd.Timestamp(row["end_time"])
        for failure_id, (failure_start, failure_end) in enumerate(failure_windows):
            event_overlaps = event_start <= failure_end and event_end >= failure_start
            event_before = event_end <= failure_start and (failure_start - event_end) <= pre_td
            event_after = event_start >= failure_start and (event_start - failure_start) <= post_td

            match = False
            if match_rule == "overlap":
                match = event_overlaps
            elif match_rule == "before":
                match = event_before
            elif match_rule == "after":
                match = event_after
            elif match_rule == "overlap_or_before":
                match = event_overlaps or event_before
            elif match_rule == "overlap_or_after":
                match = event_overlaps or event_after

            if match:
                out.at[event_idx, "matched_failure_id"] = failure_id
                out.at[event_idx, "detected"] = True
                break

    return out


def save_event_table(
    events: pd.DataFrame,
    *,
    output_dir: str | Path = "results/predictions/events",
    model: str | None = None,
) -> Path:
    """Persist an event DataFrame to the repository's predictions/event output folder."""
    dir_path = Path(output_dir)
    dir_path.mkdir(parents=True, exist_ok=True)
    if model is not None and "model" not in events.columns:
        events = events.copy()
        events["model"] = model
    filename = dir_path / f"{(model or 'events')}.csv"
    events.to_csv(filename, index=False)
    return filename


__all__ = [
    "detect_anomaly_events",
    "group_anomaly_events",
    "match_events_to_failures",
    "save_event_table",
]
