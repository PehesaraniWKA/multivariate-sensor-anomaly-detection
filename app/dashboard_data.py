"""Data loading and frozen-policy helpers for the offline dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SENSOR_FEATURES = (
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
)

FROZEN_POLICIES: dict[str, dict[str, Any]] = {
    "Isolation Forest": {
        "file_prefix": "isolation_forest",
        "score_column": "anomaly_score",
        "percentile": 99.0,
        "threshold": 0.6030859059061168,
        "min_anomalous_windows": 1,
        "bridge_normal_windows": 1,
        "cooldown_minutes": 5.0,
        "recording_gap_break_seconds": 360.0,
    },
    "LSTM Autoencoder": {
        "file_prefix": "lstm",
        "score_column": "reconstruction_error",
        "percentile": 99.0,
        "threshold": 0.2357730214999996,
        "min_anomalous_windows": 1,
        "bridge_normal_windows": 1,
        "cooldown_minutes": 0.0,
        "recording_gap_break_seconds": 360.0,
    },
}


def load_score_frame(path: str | Path, score_column: str) -> pd.DataFrame:
    """Load a persisted score timeline and validate its plotting columns."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Score timeline not found: {path}")

    scores = pd.read_csv(path)
    required = {"window_start", "window_end", score_column}
    missing = required.difference(scores.columns)
    if missing:
        raise ValueError(f"{path} is missing score columns: {sorted(missing)}")

    for column in ("window_start", "window_end"):
        scores[column] = pd.to_datetime(scores[column], errors="coerce")
    scores[score_column] = pd.to_numeric(scores[score_column], errors="coerce")
    if scores[["window_start", "window_end", score_column]].isna().any().any():
        raise ValueError(f"{path} contains invalid timestamps or scores.")

    return scores.sort_values("window_start").reset_index(drop=True)


def load_policy_events(path: str | Path, policy: dict[str, Any]) -> pd.DataFrame:
    """Select all candidate events for the documented frozen policy."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Alarm-event file not found: {path}")

    events = pd.read_csv(path)
    policy_columns = {
        "normal_validation_percentile": policy["percentile"],
        "min_anomalous_windows": policy["min_anomalous_windows"],
        "bridge_normal_windows": policy["bridge_normal_windows"],
        "cooldown_minutes": policy["cooldown_minutes"],
    }
    missing = set(policy_columns).difference(events.columns)
    if missing:
        raise ValueError(f"{path} is missing policy columns: {sorted(missing)}")

    selected = pd.Series(True, index=events.index)
    for column, expected in policy_columns.items():
        values = pd.to_numeric(events[column], errors="coerce")
        selected &= np.isclose(values, expected, rtol=0.0, atol=1e-9)

    events = events.loc[selected].copy()
    if events.empty:
        raise ValueError(f"No alarm events match the frozen policy in {path}.")

    datetime_columns = (
        "start_time",
        "first_alert_time",
        "end_time",
        "alarm_clear_time",
    )
    for column in datetime_columns:
        if column in events:
            events[column] = pd.to_datetime(events[column], errors="coerce")

    return events.sort_values(
        ["first_alert_time", "start_time"], na_position="last"
    ).reset_index(drop=True)


def add_alarm_clear_status(
    events: pd.DataFrame,
    scores: pd.DataFrame,
    *,
    gap_break_seconds: float,
) -> pd.DataFrame:
    """Explain whether an unconfirmed alarm ended at a score-stream gap."""
    result = events.copy()
    score_starts = pd.to_datetime(scores["window_start"])
    score_ends = pd.to_datetime(scores["window_end"])
    statuses: list[str] = []
    gaps: list[float | None] = []

    for _, event in result.iterrows():
        clear_observed = _as_bool(event.get("alarm_clear_observed", False))
        if clear_observed:
            statuses.append("Clear observed")
            gaps.append(None)
            continue

        event_end = pd.Timestamp(event["end_time"])
        matching = score_starts.loc[score_ends.eq(event_end)]
        if matching.empty:
            preceding = score_starts.loc[score_ends.le(event_end)]
            if preceding.empty:
                statuses.append("Clear unobserved")
                gaps.append(None)
                continue
            last_score_start = preceding.max()
        else:
            last_score_start = matching.max()

        next_starts = score_starts.loc[score_starts.gt(last_score_start)]
        if next_starts.empty:
            statuses.append("Clear unobserved at split end")
            gaps.append(None)
            continue

        gap_seconds = float((next_starts.min() - last_score_start).total_seconds())
        gaps.append(gap_seconds)
        if gap_seconds > gap_break_seconds:
            statuses.append("Recording gap; clear unobserved")
        else:
            statuses.append("Clear unobserved")

    result["clear_status"] = statuses
    result["next_score_gap_seconds"] = gaps
    return result


def load_raw_window(
    path: str | Path,
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    features: tuple[str, ...] | list[str],
    chunk_size: int = 100_000,
) -> pd.DataFrame:
    """Read only selected raw sensors and timestamps from a bounded interval."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Raw sensor CSV not found: {path}")
    if start > end:
        raise ValueError("Raw sensor window start must not be after its end.")
    if not features:
        raise ValueError("Select at least one sensor feature.")

    columns = ["timestamp", *features]
    available = set(pd.read_csv(path, nrows=0).columns)
    missing = set(columns).difference(available)
    if missing:
        raise ValueError(f"{path} is missing raw sensor columns: {sorted(missing)}")

    chunks: list[pd.DataFrame] = []
    previous_last: pd.Timestamp | None = None
    ordered = True
    for chunk in pd.read_csv(path, usecols=columns, chunksize=chunk_size):
        timestamps = pd.to_datetime(chunk["timestamp"], errors="coerce")
        if timestamps.isna().any():
            raise ValueError(f"{path} contains invalid raw timestamps.")

        if previous_last is not None and timestamps.iloc[0] < previous_last:
            ordered = False
        if ordered and timestamps.min() > end:
            break
        previous_last = timestamps.iloc[-1]

        in_window = timestamps.between(start, end)
        if in_window.any():
            selected = chunk.loc[in_window].copy()
            selected["timestamp"] = timestamps.loc[in_window]
            chunks.append(selected)

    if not chunks:
        raise ValueError(f"No raw sensor observations found between {start} and {end}.")

    result = pd.concat(chunks, ignore_index=True)
    return result.sort_values("timestamp").reset_index(drop=True)


def _as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if pd.isna(value):
        return False
    return str(value).strip().lower() in {"true", "1", "yes"}
