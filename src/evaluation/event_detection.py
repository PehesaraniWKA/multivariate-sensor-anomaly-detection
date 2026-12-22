"""Timestamp-aware anomaly event grouping and conservative failure matching.

The project evaluates industrial anomaly alerts as events rather than as isolated
observation spikes. A detection is considered valid only when it overlaps a known
failure window; early-warning behavior is not treated as a direct match unless the
caller explicitly opts into a non-zero pre-window.

Sensor-level interpretability is intentionally framed as reconstruction-error
analysis rather than causal fault attribution. In other words, the model indicates
which sensors exhibited the largest reconstruction error during the event, and we
report that as a diagnostic signal rather than proof of root cause.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import torch



def _as_timedelta(
    value: str | int | float | pd.Timedelta | None,
    *,
    default: pd.Timedelta
) -> pd.Timedelta:
    if value is None:
        return default

    if isinstance(value, pd.Timedelta):
        return value

    if isinstance(value, (int, float, np.integer, np.floating)):
        nanoseconds = int(round(float(value) * 1_000_000_000))
        return pd.Timedelta(np.timedelta64(nanoseconds, "ns"))

    if isinstance(value, str):
        match = re.fullmatch(
            r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*"
            r"(ns|us|ms|s|sec|secs|second|seconds|min|mins|minute|minutes|"
            r"m|h|hr|hrs|hour|hours|d|day|days)\s*",
            value,
            flags=re.IGNORECASE,
        )
        if match:
            magnitude = float(match.group(1))
            unit = match.group(2).lower()
            seconds_per_unit = {
                "ns": 1e-9,
                "us": 1e-6,
                "ms": 1e-3,
                "s": 1.0,
                "sec": 1.0,
                "secs": 1.0,
                "second": 1.0,
                "seconds": 1.0,
                "m": 60.0,
                "min": 60.0,
                "mins": 60.0,
                "minute": 60.0,
                "minutes": 60.0,
                "h": 3600.0,
                "hr": 3600.0,
                "hrs": 3600.0,
                "hour": 3600.0,
                "hours": 3600.0,
                "d": 86400.0,
                "day": 86400.0,
                "days": 86400.0,
            }
            nanoseconds = int(
                round(magnitude * seconds_per_unit[unit] * 1_000_000_000)
            )
            return pd.Timedelta(np.timedelta64(nanoseconds, "ns"))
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

    zero_duration = pd.Timedelta(np.timedelta64(0, "s"))
    max_gap_td = _as_timedelta(max_gap, default=zero_duration)
    min_duration_td = _as_timedelta(min_duration, default=zero_duration)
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
        if gap <= max_gap_td and gap >= zero_duration:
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
    zero_duration = pd.Timedelta(np.timedelta64(0, "s"))
    pre_td = _as_timedelta(pre_window, default=zero_duration)
    post_td = _as_timedelta(post_window, default=zero_duration)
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


def failure_window_detection_flags(
    timestamps: Sequence[Any] | pd.Series | pd.DatetimeIndex,
    predictions: Sequence[int | bool] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    failure_windows: Iterable[dict[str, Any]],
) -> dict[str, bool | None]:
    """Return event-overlap flags for failure windows represented by timestamps."""
    ts = pd.to_datetime(pd.Series(timestamps), errors="raise")
    if ts.empty:
        return {
            f"failure_{window.get('id', index + 1)}_detected": None
            for index, window in enumerate(failure_windows)
        }

    events = detect_anomaly_events(
        ts,
        predictions=predictions,
        anomaly_scores=scores,
        max_gap="60s",
        min_duration="0s",
        min_anomaly_count=1,
        model="evaluation",
    )
    matched = match_events_to_failures(events, failure_windows, match_rule="overlap")
    detected_ids = set(
        matched.loc[matched["detected"], "matched_failure_id"].astype(int).tolist()
    )
    range_start = ts.min()
    range_end = ts.max()
    flags: dict[str, bool | None] = {}
    for index, window in enumerate(failure_windows):
        start = pd.Timestamp(window["start"])
        end = pd.Timestamp(window["end"])
        window_id = window.get("id", index + 1)
        in_range = start <= range_end and end >= range_start
        flags[f"failure_{window_id}_detected"] = (
            index in detected_ids if in_range else None
        )
    return flags


def evaluate_failure_warnings(
    events: pd.DataFrame,
    failure_windows: Iterable[dict[str, Any]],
    *,
    warning_horizon_minutes: float = 30.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Classify issued notifications against documented failure windows.

    Returns (failure_evaluation, unmatched_alarm_events). An unmatched alarm
    means it is outside the configured documented-failure match; it is not
    automatically a confirmed false alarm.
    """
    if warning_horizon_minutes < 0:
        raise ValueError("warning_horizon_minutes must be non-negative")

    notifications = events.copy()
    if "notification_issued" in notifications:
        notifications = notifications.loc[
            notifications["notification_issued"].fillna(True).astype(bool)
        ].copy()
    if "notification_time" in notifications:
        notifications["first_alert_time"] = notifications["notification_time"]
    elif "first_alert_time" not in notifications:
        if "start_time" not in notifications:
            raise ValueError(
                "Alarm events require first_alert_time or start_time"
            )
        notifications["first_alert_time"] = notifications["start_time"]
    notifications["first_alert_time"] = pd.to_datetime(
        notifications["first_alert_time"],
        errors="coerce",
    )
    notifications = notifications.loc[
        notifications["first_alert_time"].notna()
    ].copy()

    horizon_nanoseconds = int(
        round(float(warning_horizon_minutes) * 60 * 1_000_000_000)
    )
    horizon = pd.Timedelta(np.timedelta64(horizon_nanoseconds, "ns"))
    failure_rows: list[dict[str, Any]] = []
    matched_event_ids: set[Any] = set()

    for index, window in enumerate(failure_windows):
        failure_id = window.get("id", index + 1)
        failure_start = pd.Timestamp(window["start"])
        failure_end = pd.Timestamp(window["end"])
        candidates = notifications.loc[
            notifications["first_alert_time"].between(
                failure_start - horizon,
                failure_end,
                inclusive="both",
            )
        ].copy()

        if candidates.empty:
            status = "missed"
            notification_time = pd.NaT
            event_id = None
            signed_minutes = None
        else:
            candidates = candidates.sort_values("first_alert_time")
            candidate = candidates.iloc[0]
            notification_time = pd.Timestamp(candidate["first_alert_time"])
            event_id = candidate.get("event_id")
            if event_id is not None:
                matched_event_ids.add(event_id)
            signed_minutes = (
                notification_time - failure_start
            ).total_seconds() / 60.0
            if notification_time < failure_start - horizon:
                status = "outside_warning_horizon"
            elif notification_time < failure_start:
                status = "valid_early_warning"
            elif notification_time <= failure_end:
                status = "detection_during_failure"
            else:
                status = "outside_warning_horizon"

        failure_rows.append({
            "failure_id": failure_id,
            "failure_start": failure_start,
            "failure_end": failure_end,
            "warning_horizon_minutes": warning_horizon_minutes,
            "status": status,
            "notification_time": notification_time,
            "event_id": event_id,
            "signed_warning_lead_or_detection_delay_minutes": signed_minutes,
        })

    if "event_id" in events:
        unmatched = events.loc[
            ~events["event_id"].isin(matched_event_ids)
        ].copy()
        unmatched["classification"] = "outside-documented-failure alarm"
    else:
        unmatched = pd.DataFrame(
            columns=[*events.columns, "classification"],
        )

    failure_evaluation = pd.DataFrame(failure_rows)
    return failure_evaluation, unmatched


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


def _event_window_mask(
    timestamps: pd.Series,
    event_start: pd.Timestamp,
    event_end: pd.Timestamp,
    *,
    window_size: int,
    stride: int = 1,
) -> list[int]:
    start_indices: list[int] = []
    for start in range(0, max(0, len(timestamps) - window_size + 1), stride):
        window_ts = timestamps.iloc[start : start + window_size]
        if window_ts.empty:
            continue
        if (window_ts.iloc[0] <= event_end) and (window_ts.iloc[-1] >= event_start):
            start_indices.append(start)
    return start_indices


def compute_lstm_sensor_contributions(
    model: Any,
    df: pd.DataFrame,
    events: pd.DataFrame,
    *,
    feature_columns: Sequence[str],
    timestamp_column: str = "timestamp",
    window_size: int = 60,
    stride: int = 1,
    top_n: int | None = None,
) -> pd.DataFrame:
    """Compute per-sensor reconstruction-error contributions for each event.

    This is intended for LSTM autoencoders, where the reconstruction error is a
    direct and interpretable quantity. A larger error indicates that the model
    reconstructed a sensor poorly during that event. We do not interpret this as
    causal proof of a fault source; we frame it as the sensor that exhibited the
    largest reconstruction error during the anomaly window.
    """
    if events.empty:
        return pd.DataFrame(columns=["event_id", "sensor", "average_error", "maximum_error", "rank"])

    ts = pd.to_datetime(df[timestamp_column], errors="coerce")
    device = getattr(model, "device", torch.device("cpu"))
    rows: list[dict[str, Any]] = []

    for _, event_row in events.iterrows():
        event_id = int(event_row.get("event_id", 0))
        event_start = pd.Timestamp(event_row["start_time"])
        event_end = pd.Timestamp(event_row["end_time"])
        start_indices = _event_window_mask(ts, event_start, event_end, window_size=window_size, stride=stride)
        if not start_indices:
            continue

        aggregated = np.zeros((len(feature_columns), 2), dtype=float)
        for start_idx in start_indices:
            window_df = df.iloc[start_idx : start_idx + window_size][list(feature_columns)]
            window_values = window_df.to_numpy(dtype=np.float32)
            batch = torch.from_numpy(window_values).unsqueeze(0).to(device)
            with torch.no_grad():
                reconstruction = model.model(batch)
                error = (batch - reconstruction).pow(2)
            sensor_error = error.mean(dim=1).cpu().numpy()  # [window_size, n_features]
            aggregated[:, 0] += sensor_error.mean(axis=0)
            aggregated[:, 1] = np.maximum(aggregated[:, 1], sensor_error.max(axis=0))

        nm = len(start_indices)
        avg_by_sensor = aggregated[:, 0] / max(nm, 1)
        max_by_sensor = aggregated[:, 1]

        ranking = pd.Series(avg_by_sensor, index=feature_columns).sort_values(ascending=False)
        if top_n is not None:
            ranking = ranking.head(top_n)

        for rank, (sensor, avg_err) in enumerate(ranking.items(), start=1):
            idx = list(feature_columns).index(sensor)
            rows.append({
                "event_id": event_id,
                "sensor": sensor,
                "average_error": float(avg_err),
                "maximum_error": float(max_by_sensor[idx]),
                "rank": int(rank),
            })

    contributions = pd.DataFrame(rows, columns=["event_id", "sensor", "average_error", "maximum_error", "rank"])
    if contributions.empty:
        return contributions
    return contributions.sort_values(["event_id", "rank"]).reset_index(drop=True)


def save_sensor_contributions(
    contributions: pd.DataFrame,
    *,
    output_path: str | Path = "results/metrics/sensor_contributions.csv",
) -> Path:
    """Persist per-event sensor contribution summaries to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    contributions = contributions.copy()
    if "event_id" not in contributions.columns:
        contributions["event_id"] = 0
    columns = ["event_id", "sensor", "average_error", "maximum_error", "rank"]
    for col in columns:
        if col not in contributions.columns:
            contributions[col] = None
    contributions = contributions[columns]
    contributions.to_csv(path, index=False)
    return path


def isolation_forest_event_limitations() -> str:
    """Return the explicit limitation for Isolation Forest sensor interpretation."""
    return (
        "Isolation Forest does not provide a directly interpretable per-sensor contribution "
        "for the anomaly score used here because the score is based on splitting behaviour "
        "across many trees, not a direct reconstruction error for each variable. We therefore "
        "report only LSTM reconstruction-error attribution and avoid claiming sensor-level "
        "causality from the Isolation Forest score."
    )


__all__ = [
    "detect_anomaly_events",
    "group_anomaly_events",
    "match_events_to_failures",
    "failure_window_detection_flags",
    "evaluate_failure_warnings",
    "compute_lstm_sensor_contributions",
    "isolation_forest_event_limitations",
    "save_event_table",
    "save_sensor_contributions",
]
