"""Anomaly detection evaluation metrics.

This module focuses on the evaluation conventions used in this project:

- Point-wise anomaly metrics are computed on the model's binary decisions.
- Precision-recall analysis uses the model's raw anomaly scores rather than only
  thresholded predictions and therefore stays informative for imbalanced data.
- Event-level evaluation is based on documented failure windows and the first
  contiguous anomaly event that overlaps each known failure.

Detection-delay convention
-------------------------
We define a detection as the time stamp of the first anomaly alert in the first
contiguous anomaly event that overlaps a known failure window. The delay is
computed as detection_time - failure_start_time. A negative delay indicates that
an alert began before the documented failure window (i.e., the model flagged the
signal early). This convention is used consistently for all event-level reporting.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix


def _as_1d_int_array(values: Iterable[int] | np.ndarray | list[bool] | list[int], *, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=int)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array")
    return arr


def _compute_confusion_counts(
    y_true: np.ndarray | list[int] | list[bool],
    y_pred: np.ndarray | list[int] | list[bool],
    *,
    pos_label: int = 1,
) -> dict[str, int]:
    y_true = _as_1d_int_array(y_true, name="y_true")
    y_pred = _as_1d_int_array(y_pred, name="y_pred")
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    tp = int(np.sum((y_true == pos_label) & (y_pred == pos_label)))
    fp = int(np.sum((y_true != pos_label) & (y_pred == pos_label)))
    fn = int(np.sum((y_true == pos_label) & (y_pred != pos_label)))
    tn = int(np.sum((y_true != pos_label) & (y_pred != pos_label)))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def compute_confusion_matrix(
    y_true: np.ndarray | list[int] | list[bool],
    y_pred: np.ndarray | list[int] | list[bool],
    *,
    pos_label: int = 1,
) -> dict[str, int]:
    """Return a confusion-matrix summary for binary anomaly labels."""
    counts = _compute_confusion_counts(y_true, y_pred, pos_label=pos_label)
    counts["support_positive"] = int(np.sum(np.asarray(y_true, dtype=int) == pos_label))
    counts["support_negative"] = int(np.sum(np.asarray(y_true, dtype=int) != pos_label))
    return counts


def false_positive_rate(
    y_true: np.ndarray | list[int] | list[bool],
    y_pred: np.ndarray | list[int] | list[bool],
    *,
    pos_label: int = 1,
    zero_division: float = 0.0,
) -> float:
    """Compute false-positive rate FPR = FP / (FP + TN)."""
    counts = _compute_confusion_counts(y_true, y_pred, pos_label=pos_label)
    denom = counts["fp"] + counts["tn"]
    if denom == 0:
        return float(zero_division)
    return float(counts["fp"] / denom)


def compute_metrics(
    y_true: np.ndarray | list[int] | list[bool],
    y_pred: np.ndarray | list[int] | list[bool],
    *,
    pos_label: int = 1,
    zero_division: int = 0,
) -> dict[str, float | int]:
    """Compute standard point-wise classification metrics for anomaly detection."""
    y_true = _as_1d_int_array(y_true, name="y_true")
    y_pred = _as_1d_int_array(y_pred, name="y_pred")
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    counts = _compute_confusion_counts(y_true, y_pred, pos_label=pos_label)
    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]
    tn = counts["tn"]

    precision = tp / (tp + fp) if (tp + fp) else float(zero_division)
    recall = tp / (tp + fn) if (tp + fn) else float(zero_division)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else float(zero_division)
    accuracy = (tp + tn) / y_true.size if y_true.size else float(zero_division)

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy),
        "false_positive_rate": false_positive_rate(y_true, y_pred, pos_label=pos_label, zero_division=float(zero_division)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "support": int(np.sum(y_true == pos_label)),
    }


def compute_pr_auc(
    y_true: np.ndarray | list[int] | list[bool],
    y_score: np.ndarray | list[float],
    *,
    pos_label: int = 1,
) -> float:
    """Compute the PR-AUC (average precision) for a binary anomaly task."""
    y_true = _as_1d_int_array(y_true, name="y_true")
    y_score = np.asarray(y_score, dtype=float)
    if y_score.ndim != 1:
        raise ValueError("y_score must be a 1D array")
    if y_true.shape[0] != y_score.shape[0]:
        raise ValueError("y_true and y_score must have the same length")
    if np.unique(y_true).size < 2:
        return 0.0
    return float(average_precision_score(y_true == pos_label, y_score))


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
    """Group consecutive anomalous labels into contiguous events."""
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
        elif ((not value) or idx == len(arr) - 1) and start is not None:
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


def compute_detection_delay(
    detection_timestamps: pd.Series | np.ndarray | list[pd.Timestamp],
    failure_start: pd.Timestamp | str,
    failure_end: pd.Timestamp | str,
    *,
    timestamps: pd.Series | np.ndarray | list[pd.Timestamp] | None = None,
) -> float | None:
    """Return delay in seconds between a detection and the failure start.

    Conventions: delay = detection_time - failure_start_time. Negative values mean
    the alert started before the failure window.
    """
    failure_start = pd.Timestamp(failure_start)
    failure_end = pd.Timestamp(failure_end)
    if isinstance(detection_timestamps, pd.Series):
        candidates = pd.to_datetime(detection_timestamps)
    else:
        candidates = pd.to_datetime(np.asarray(detection_timestamps, dtype=object))

    if len(candidates) == 0:
        return None

    valid = candidates[(candidates <= failure_end) | (candidates >= failure_start)]
    if len(valid) == 0:
        return None
    detection = pd.Timestamp(valid.min())
    return float((detection - failure_start).total_seconds())


def compute_event_detection_metrics(
    timestamps: pd.Series | np.ndarray | list[pd.Timestamp],
    predictions: np.ndarray | list[int] | list[bool],
    failure_windows: Iterable[tuple[Any, Any] | dict[str, Any]],
    *,
    min_event_length: int = 1,
    merge_gap: int = 0,
) -> dict[str, Any]:
    """Summarize event-level anomaly detection against known failure windows.

    A detection is the first timestamp in the first contiguous anomaly event that
    overlaps a known failure window. The reported delay is detection_time -
    failure_start_time. Negative values correspond to early warnings.
    """
    timestamps = pd.to_datetime(np.asarray(timestamps, dtype=object))
    preds = np.asarray(predictions, dtype=int).reshape(-1)
    if len(timestamps) != len(preds):
        raise ValueError("timestamps and predictions must have the same length")

    event_ranges = group_anomaly_events(preds, min_length=min_event_length, merge_gap=merge_gap)
    event_timestamps: list[tuple[pd.Timestamp, pd.Timestamp]] = [
        (timestamps[start], timestamps[end]) for start, end in event_ranges
    ]
    normalized_windows = _normalise_failure_windows(failure_windows)
    detection_delays: list[float] = []
    detected_failures: list[dict[str, Any]] = []
    missed_failures: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    for failure_start, failure_end in normalized_windows:
        matched_event: tuple[pd.Timestamp, pd.Timestamp] | None = None
        for event_start, event_end in event_timestamps:
            if event_start <= failure_end and event_end >= failure_start:
                matched_event = (event_start, event_end)
                break
        if matched_event is None:
            missed_failures.append((failure_start, failure_end))
            continue

        detection_ts = matched_event[0]
        detection_delays.append(float((detection_ts - failure_start).total_seconds()))
        detected_failures.append({
            "failure_start": failure_start,
            "failure_end": failure_end,
            "detection_ts": detection_ts,
            "delay_seconds": float((detection_ts - failure_start).total_seconds()),
        })

    total_known = len(normalized_windows)
    detected = len(detected_failures)
    return {
        "number_of_detected_events": detected,
        "number_of_missed_known_events": len(missed_failures),
        "event_detection_rate": float(detected / total_known) if total_known else 0.0,
        "mean_detection_delay_seconds": float(np.mean(detection_delays)) if detection_delays else np.nan,
        "detection_delays_seconds": detection_delays,
        "detected_failures": detected_failures,
        "missed_failures": missed_failures,
        "n_known_failures": total_known,
    }


__all__ = [
    "compute_confusion_matrix",
    "compute_detection_delay",
    "compute_event_detection_metrics",
    "compute_metrics",
    "compute_pr_auc",
    "false_positive_rate",
    "group_anomaly_events",
]
