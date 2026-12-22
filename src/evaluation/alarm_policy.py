"""Centralized alarm-policy configuration for validation and comparison scripts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from typing import Iterable

import numpy as np
import pandas as pd


def build_alarm_events(
    scores: pd.DataFrame,
    predictions: np.ndarray,
    *,
    min_anomalous_windows: int,
    bridge_normal_windows: int,
    cooldown_minutes: float,
    max_start_gap_seconds: float,
    score_column: str = "reconstruction_error",
) -> tuple[pd.DataFrame, np.ndarray]:
    """Cluster threshold hits using the repository's shared alarm policy."""
    if len(scores) != len(predictions):
        raise ValueError("Scores and predictions must have equal lengths.")
    if min_anomalous_windows < 1:
        raise ValueError("min_anomalous_windows must be >= 1.")
    if bridge_normal_windows < 0:
        raise ValueError("bridge_normal_windows must be >= 0.")
    if cooldown_minutes < 0:
        raise ValueError("cooldown_minutes must be >= 0.")

    starts = pd.to_datetime(scores["window_start"]).reset_index(drop=True)
    ends = pd.to_datetime(scores["window_end"]).reset_index(drop=True)
    if score_column not in scores:
        raise ValueError(f"Missing score column: {score_column}")
    values = scores[score_column].to_numpy(dtype=float)
    anomalous = np.asarray(predictions, dtype=bool)

    raw_clusters: list[tuple[list[int], list[int], list[int], int | None]] = []
    active_anomalies: list[int] = []
    active_bridged: list[int] = []
    pending_normal: list[int] = []

    def finish_cluster(clear_index: int | None = None) -> None:
        nonlocal active_anomalies, active_bridged, pending_normal
        if active_anomalies:
            raw_clusters.append((
                active_anomalies,
                active_bridged,
                pending_normal,
                clear_index,
            ))
        active_anomalies = []
        active_bridged = []
        pending_normal = []

    for index, is_anomaly in enumerate(anomalous):
        if index > 0:
            elapsed = (starts.iloc[index] - starts.iloc[index - 1]).total_seconds()
            if elapsed > max_start_gap_seconds:
                finish_cluster()

        if is_anomaly:
            if active_anomalies:
                active_bridged.extend(pending_normal)
                pending_normal = []
            active_anomalies.append(index)
        elif active_anomalies:
            pending_normal.append(index)
            if len(pending_normal) > bridge_normal_windows:
                finish_cluster(clear_index=index)
    finish_cluster()

    candidates: list[dict[str, object]] = []
    for anomaly_indices, bridged_indices, pending_normal_indices, clear_index in raw_clusters:
        if len(anomaly_indices) < min_anomalous_windows:
            continue
        first_anomaly = anomaly_indices[0]
        last_anomaly = anomaly_indices[-1]
        trigger_index = anomaly_indices[min_anomalous_windows - 1]
        active_end_index = (
            clear_index
            if clear_index is not None
            else (
                pending_normal_indices[-1]
                if pending_normal_indices
                else last_anomaly
            )
        )
        clear_time = ends.iloc[active_end_index]
        active_indices = list(range(trigger_index, active_end_index + 1))
        candidates.append({
            "start_time": starts.iloc[first_anomaly],
            "first_window_end_time": ends.iloc[first_anomaly],
            "threshold_exceedance_time": ends.iloc[first_anomaly],
            "persistence_confirmation_time": ends.iloc[trigger_index],
            "first_alert_time": ends.iloc[trigger_index],
            "notification_time": ends.iloc[trigger_index],
            "notification_timing": "simulated_at_window_end_latency_excluded",
            "end_time": ends.iloc[last_anomaly],
            "alarm_clear_time": clear_time,
            "alarm_clear_observed": clear_index is not None,
            "last_anomaly_start": starts.iloc[last_anomaly],
            "anomalous_windows": len(anomaly_indices),
            "bridged_normal_windows": len(bridged_indices),
            "max_score": float(values[anomaly_indices].max()),
            "mean_anomaly_score": float(values[anomaly_indices].mean()),
            "active_indices": sorted(active_indices),
            "first_anomaly_index": first_anomaly,
            "last_anomaly_index": last_anomaly,
        })

    events: list[dict[str, object]] = []
    last_notification_time: pd.Timestamp | None = None
    last_notification_index: int | None = None
    for candidate in candidates:
        first_index = int(candidate["first_anomaly_index"])
        if last_notification_index is not None:
            gap_series = starts.diff().dt.total_seconds().to_numpy()
            recording_gap = bool(
                np.any(
                    gap_series[last_notification_index + 1:first_index + 1]
                    > max_start_gap_seconds
                )
            )
            if recording_gap:
                last_notification_time = None
                last_notification_index = None

        notification_issued = (
            last_notification_time is None
            or (
                pd.Timestamp(candidate["first_alert_time"]) - last_notification_time
            ).total_seconds() >= cooldown_minutes * 60.0
        )
        candidate["notification_issued"] = notification_issued
        events.append(candidate)
        if notification_issued:
            last_notification_time = pd.Timestamp(candidate["first_alert_time"])
            last_notification_index = int(candidate["last_anomaly_index"])

    effective_predictions = np.zeros(len(scores), dtype=bool)
    event_rows: list[dict[str, object]] = []
    for event_id, event in enumerate(events, start=1):
        active_indices = list(event["active_indices"])
        if event["notification_issued"]:
            effective_predictions[active_indices] = True
        event_rows.append({
            "event_id": event_id,
            "start_time": event["start_time"],
            "first_window_end_time": event["first_window_end_time"],
            "threshold_exceedance_time": event["threshold_exceedance_time"],
            "persistence_confirmation_time": event["persistence_confirmation_time"],
            "first_alert_time": event["first_alert_time"],
            "notification_time": event["notification_time"],
            "notification_timing": event["notification_timing"],
            "end_time": event["end_time"],
            "alarm_clear_time": event["alarm_clear_time"],
            "alarm_clear_observed": event["alarm_clear_observed"],
            "notification_issued": event["notification_issued"],
            "alarm_duration_minutes": max(
                0.0,
                (
                    pd.Timestamp(event["alarm_clear_time"])
                    - pd.Timestamp(event["first_alert_time"])
                ).total_seconds() / 60.0,
            ),
            "anomalous_windows": event["anomalous_windows"],
            "bridged_normal_windows": event["bridged_normal_windows"],
            "max_score": event["max_score"],
            "mean_anomaly_score": event["mean_anomaly_score"],
        })

    event_columns = [
        "event_id",
        "start_time",
        "first_window_end_time",
        "threshold_exceedance_time",
        "persistence_confirmation_time",
        "first_alert_time",
        "notification_time",
        "notification_timing",
        "end_time",
        "alarm_clear_time",
        "alarm_clear_observed",
        "notification_issued",
        "alarm_duration_minutes",
        "anomalous_windows",
        "bridged_normal_windows",
        "max_score",
        "mean_anomaly_score",
    ]
    return pd.DataFrame(event_rows, columns=event_columns), effective_predictions


@dataclass(frozen=True)
class AlarmPolicyConfig:
    validation_unmatched_alarm_budget_per_24h: float
    calibration_percentiles: tuple[float, ...]
    persistence_options: tuple[int, ...]
    bridge_normal_window_options: tuple[int, ...]
    cooldown_minutes_options: tuple[float, ...]
    matched_comparison: dict[str, float | int]
    provisional_lstm: dict[str, float | int]
    warning_horizon_minutes: float

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "AlarmPolicyConfig":
        alarm = config.get("alarm_policy") or {}
        if not isinstance(alarm, dict):
            raise ValueError("alarm_policy configuration must be a mapping")

        budget = float(alarm.get(
            "validation_unmatched_alarm_budget_per_24h",
            alarm.get("validation_false_alarm_budget_per_24h", 5.0),
        ))
        if budget < 0:
            raise ValueError(
                "validation_unmatched_alarm_budget_per_24h must be non-negative"
            )

        percentiles = tuple(
            float(value)
            for value in alarm.get(
                "calibration_percentiles",
                [95.0, 97.0, 99.0],
            )
        )
        persistence = tuple(
            int(value)
            for value in alarm.get("persistence_options", [1, 2, 3])
        )
        bridges = tuple(
            int(value)
            for value in alarm.get(
                "bridge_normal_window_options",
                [0, 1],
            )
        )
        cooldowns = tuple(
            float(value)
            for value in alarm.get(
                "cooldown_minutes_options",
                [0.0, 5.0],
            )
        )

        if any(value < 1 for value in persistence):
            raise ValueError("Persistence options must be at least 1")
        if any(value < 0 for value in bridges):
            raise ValueError("Bridge options must be non-negative")
        if any(value < 0 for value in cooldowns):
            raise ValueError("Cooldown options must be non-negative")
        if any(value <= 0 or value >= 100 for value in percentiles):
            raise ValueError("Calibration percentiles must be between 0 and 100")

        matched_comparison = {
            "normal_validation_percentile": 99.0,
            "window_size": 60,
            "stride": 6,
            "recording_gap_break_seconds": 60.0,
            "min_anomalous_windows": 1,
            "bridge_normal_windows": 1,
            "cooldown_minutes": 5.0,
        }
        configured_matched = alarm.get("matched_comparison")
        if configured_matched is not None:
            if not isinstance(configured_matched, dict):
                raise ValueError("alarm_policy.matched_comparison must be a mapping")
            matched_comparison.update(configured_matched)
        if not 0 < float(matched_comparison["normal_validation_percentile"]) < 100:
            raise ValueError(
                "matched comparison percentile must be between 0 and 100"
            )
        if int(matched_comparison["window_size"]) < 1:
            raise ValueError("matched comparison window_size must be positive")
        if int(matched_comparison["stride"]) < 1:
            raise ValueError("matched comparison stride must be positive")
        if float(matched_comparison["recording_gap_break_seconds"]) <= 0:
            raise ValueError(
                "matched comparison recording_gap_break_seconds must be positive"
            )
        if int(matched_comparison["min_anomalous_windows"]) < 1:
            raise ValueError(
                "matched comparison min_anomalous_windows must be at least one"
            )
        if int(matched_comparison["bridge_normal_windows"]) < 0:
            raise ValueError(
                "matched comparison bridge_normal_windows must be non-negative"
            )
        if float(matched_comparison["cooldown_minutes"]) < 0:
            raise ValueError(
                "matched comparison cooldown_minutes must be non-negative"
            )
        warning_horizon = float(alarm.get("warning_horizon_minutes", 30))
        if warning_horizon < 0:
            raise ValueError("warning_horizon_minutes must be non-negative")

        return cls(
            validation_unmatched_alarm_budget_per_24h=budget,
            calibration_percentiles=percentiles,
            persistence_options=persistence,
            bridge_normal_window_options=bridges,
            cooldown_minutes_options=cooldowns,
            matched_comparison=matched_comparison,
            provisional_lstm=dict(
                alarm.get(
                    "provisional_lstm",
                    {
                        "normal_validation_percentile": 99.0,
                        "min_anomalous_windows": 1,
                        "bridge_normal_windows": 1,
                        "cooldown_minutes": 0.0,
                    },
                )
            ),
            warning_horizon_minutes=warning_horizon,
        )


__all__ = ["AlarmPolicyConfig"]
