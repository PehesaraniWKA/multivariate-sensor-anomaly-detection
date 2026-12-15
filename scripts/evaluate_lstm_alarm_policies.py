#!/usr/bin/env python3
"""Evaluate persistence, short-gap bridging, and cooldown alarm policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from data.experiment_paths import resolve_experiment_paths
from data.loader import load_config
from data.understanding import DOCUMENTED_FAILURE_REPORTS
from evaluation.alarm_policy import AlarmPolicyConfig
from evaluation.metrics import compute_metrics


PERSISTENCE_OPTIONS = (1, 2, 3)
BRIDGE_OPTIONS = (0, 1)
COOLDOWN_OPTIONS_MINUTES = (0.0, 5.0)


def _failure_overlap_mask(
    scores: pd.DataFrame,
    failure_windows: Iterable[dict[str, str]],
) -> np.ndarray:
    mask = np.zeros(len(scores), dtype=bool)
    starts = pd.to_datetime(scores["window_start"])
    ends = pd.to_datetime(scores["window_end"])
    for failure in failure_windows:
        failure_start = pd.Timestamp(failure["start"])
        failure_end = pd.Timestamp(failure["end"])
        mask |= ((starts <= failure_end) & (ends >= failure_start)).to_numpy()
    return mask


def _observed_normal_hours(
    scores: pd.DataFrame,
    failure_mask: np.ndarray,
    *,
    max_start_gap_seconds: float,
) -> float:
    starts = pd.to_datetime(scores["window_start"])
    gaps = starts.diff().dt.total_seconds().to_numpy()
    normal = ~failure_mask
    valid_intervals = (
        normal[1:]
        & normal[:-1]
        & (gaps[1:] > 0)
        & (gaps[1:] <= max_start_gap_seconds)
    )
    return float(gaps[1:][valid_intervals].sum() / 3600.0)


def _build_alarm_events(
    scores: pd.DataFrame,
    predictions: np.ndarray,
    *,
    min_anomalous_windows: int,
    bridge_normal_windows: int,
    cooldown_minutes: float,
    max_start_gap_seconds: float,
    score_column: str = "reconstruction_error",
) -> tuple[pd.DataFrame, np.ndarray]:
    """Cluster hits, clear after tolerated normal windows, and suppress repeat notifications."""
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
    for (
        anomaly_indices,
        bridged_indices,
        pending_normal_indices,
        clear_index,
    ) in raw_clusters:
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
            "first_alert_time": ends.iloc[trigger_index],
            "end_time": ends.iloc[last_anomaly],
            "alarm_clear_time": clear_time,
            "alarm_clear_observed": clear_index is not None,
            "last_anomaly_start": starts.iloc[last_anomaly],
            "anomalous_windows": len(anomaly_indices),
            "bridged_normal_windows": len(bridged_indices),
            "max_score": float(values[anomaly_indices].max()),
            "mean_anomaly_score": float(values[anomaly_indices].mean()),
            "anomaly_indices": anomaly_indices,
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
                    gap_series[last_notification_index + 1 : first_index + 1]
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
            "first_alert_time": event["first_alert_time"],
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
        "first_alert_time",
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


def _failure_event_metrics(
    events: pd.DataFrame,
    scores: pd.DataFrame,
    failure_windows: list[dict[str, str]],
    *,
    max_start_gap_seconds: float,
) -> tuple[dict[str, object], pd.DataFrame]:
    starts = pd.to_datetime(scores["window_start"])
    ends = pd.to_datetime(scores["window_end"])
    observed_failures = [
        failure for failure in failure_windows
        if (
            pd.Timestamp(failure["start"]) <= ends.max()
            and pd.Timestamp(failure["end"]) >= starts.min()
        )
    ]

    event_failure_ids: list[str | None] = []
    for _, event in events.iterrows():
        matched = next(
            (
                failure["id"]
                for failure in observed_failures
                if (
                    event["first_alert_time"] <= pd.Timestamp(failure["end"])
                    and event["alarm_clear_time"] >= pd.Timestamp(failure["start"])
                )
            ),
            None,
        )
        event_failure_ids.append(matched)
    events = events.copy()
    events["matched_failure_id"] = event_failure_ids
    events["false_alarm"] = events["matched_failure_id"].isna()
    events["suppressed_by_cooldown"] = ~events["notification_issued"]

    notifications = events.loc[events["notification_issued"]]
    matched_ids = set(notifications["matched_failure_id"].dropna().astype(str))
    matched_events = int(notifications["matched_failure_id"].notna().sum())
    false_alarm_events = int(notifications["false_alarm"].sum())
    detected_failures = sum(
        str(failure["id"]) in matched_ids for failure in observed_failures
    )
    precision = matched_events / len(notifications) if len(notifications) else 0.0
    recall = detected_failures / len(observed_failures) if observed_failures else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    delay_fields: dict[str, float | None] = {}
    for failure in observed_failures:
        matching = notifications.loc[
            notifications["matched_failure_id"] == failure["id"]
        ]
        field = f"failure_{failure['id']}_detection_delay_minutes"
        if matching.empty:
            delay_fields[field] = None
        else:
            first_alert = matching.sort_values("first_alert_time").iloc[0]["first_alert_time"]
            delay_fields[field] = float(
                (
                    pd.Timestamp(first_alert) - pd.Timestamp(failure["start"])
                ).total_seconds()
                / 60.0
            )

    failure_mask = _failure_overlap_mask(scores, failure_windows)
    normal_hours = _observed_normal_hours(
        scores,
        failure_mask,
        max_start_gap_seconds=max_start_gap_seconds,
    )
    metrics: dict[str, object] = {
        "candidate_alarm_events": len(events),
        "alarm_events": len(notifications),
        "suppressed_alarm_events": int((~events["notification_issued"]).sum()),
        "matched_alarm_events": matched_events,
        "false_alarm_events": false_alarm_events,
        "observed_failure_events": len(observed_failures),
        "detected_failure_events": detected_failures,
        "event_precision": float(precision),
        "event_recall": float(recall),
        "event_f1": float(f1),
        "observed_normal_hours": normal_hours,
        "false_alarm_events_per_24h": (
            float(false_alarm_events * 24.0 / normal_hours)
            if normal_hours > 0
            else None
        ),
        **delay_fields,
    }
    return metrics, events


def _evaluate_split(
    scores: pd.DataFrame,
    *,
    threshold: float,
    failure_windows: list[dict[str, str]],
    min_anomalous_windows: int,
    bridge_normal_windows: int,
    cooldown_minutes: float,
    max_start_gap_seconds: float,
    score_column: str = "reconstruction_error",
) -> tuple[dict[str, object], pd.DataFrame]:
    raw_predictions = (
        scores[score_column].to_numpy(dtype=float) >= threshold
    )
    events, alarm_active = _build_alarm_events(
        scores,
        raw_predictions,
        min_anomalous_windows=min_anomalous_windows,
        bridge_normal_windows=bridge_normal_windows,
        cooldown_minutes=cooldown_minutes,
        max_start_gap_seconds=max_start_gap_seconds,
        score_column=score_column,
    )
    labels = _failure_overlap_mask(scores, failure_windows).astype(int)
    point_metrics = compute_metrics(labels, alarm_active.astype(int))
    event_metrics, events = _failure_event_metrics(
        events,
        scores,
        failure_windows,
        max_start_gap_seconds=max_start_gap_seconds,
    )
    return {**point_metrics, **event_metrics}, events


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate predeclared LSTM persistence and cooldown policies."
    )
    parser.add_argument("--run-name", default="mixed_scaling")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "config.yaml")
    alarm_policy = AlarmPolicyConfig.from_config(config)
    global PERSISTENCE_OPTIONS
    global BRIDGE_OPTIONS
    global COOLDOWN_OPTIONS_MINUTES
    PERSISTENCE_OPTIONS = alarm_policy.persistence_options
    BRIDGE_OPTIONS = alarm_policy.bridge_normal_window_options
    COOLDOWN_OPTIONS_MINUTES = alarm_policy.cooldown_minutes_options
    paths = resolve_experiment_paths(
        root,
        args.run_name,
        baseline_processed_dir=config.get("data", {}).get(
            "processed_dir",
            "data/processed",
        ),
    )
    validation_scores = pd.read_csv(
        paths.metrics_dir / "lstm_validation_scores.csv",
        parse_dates=["window_start", "window_end"],
    )
    test_scores = pd.read_csv(
        paths.metrics_dir / "lstm_test_scores.csv",
        parse_dates=["window_start", "window_end"],
    )
    calibrated = pd.read_csv(paths.metrics_dir / "lstm_threshold_calibration.csv")
    model_config = json.loads(
        (paths.model_dir / "config.json").read_text(encoding="utf-8")
    )
    max_start_gap_seconds = (
        float(model_config.get("stride", 1))
        * float(model_config.get("max_gap_seconds", 60))
    )
    thresholds = calibrated[
        ["normal_validation_percentile", "threshold"]
    ].drop_duplicates()
    metric_rows: list[dict[str, object]] = []
    validation_event_frames: list[pd.DataFrame] = []
    test_event_frames: list[pd.DataFrame] = []
    for _, threshold_row in thresholds.iterrows():
        percentile = float(threshold_row["normal_validation_percentile"])
        threshold = float(threshold_row["threshold"])
        for persistence in PERSISTENCE_OPTIONS:
            for bridge in BRIDGE_OPTIONS:
                for cooldown in COOLDOWN_OPTIONS_MINUTES:
                    policy = {
                        "normal_validation_percentile": percentile,
                        "threshold": threshold,
                        "min_anomalous_windows": persistence,
                        "bridge_normal_windows": bridge,
                        "cooldown_minutes": cooldown,
                        "recording_gap_break_seconds": max_start_gap_seconds,
                    }
                    validation_metrics, validation_events = _evaluate_split(
                        validation_scores,
                        threshold=threshold,
                        failure_windows=DOCUMENTED_FAILURE_REPORTS,
                        min_anomalous_windows=persistence,
                        bridge_normal_windows=bridge,
                        cooldown_minutes=cooldown,
                        max_start_gap_seconds=max_start_gap_seconds,
                    )
                    validation_events.insert(0, "cooldown_minutes", cooldown)
                    validation_events.insert(0, "bridge_normal_windows", bridge)
                    validation_events.insert(0, "min_anomalous_windows", persistence)
                    validation_events.insert(0, "threshold", threshold)
                    validation_events.insert(
                        0,
                        "normal_validation_percentile",
                        percentile,
                    )
                    validation_event_frames.append(validation_events)
                    test_metrics, test_events = _evaluate_split(
                        test_scores,
                        threshold=threshold,
                        failure_windows=DOCUMENTED_FAILURE_REPORTS,
                        min_anomalous_windows=persistence,
                        bridge_normal_windows=bridge,
                        cooldown_minutes=cooldown,
                        max_start_gap_seconds=max_start_gap_seconds,
                    )
                    metric_rows.append({
                        **policy,
                        "validation_normal_false_alarm_events_per_24h":
                            validation_metrics["false_alarm_events_per_24h"],
                        "validation_point_precision": validation_metrics["precision"],
                        "validation_point_recall": validation_metrics["recall"],
                        "validation_point_f1": validation_metrics["f1"],
                        "validation_point_false_positive_rate":
                            validation_metrics["false_positive_rate"],
                        "validation_failure_3_detected":
                            validation_metrics.get("failure_3_detection_delay_minutes")
                            is not None,
                        "validation_failure_3_detection_delay_minutes":
                            validation_metrics.get(
                                "failure_3_detection_delay_minutes"
                            ),
                        "validation_event_recall": validation_metrics["event_recall"],
                        "validation_event_f1": validation_metrics["event_f1"],
                        "validation_alarm_events": validation_metrics["alarm_events"],
                        "validation_false_alarm_events":
                            validation_metrics["false_alarm_events"],
                        **{f"test_{key}": value for key, value in test_metrics.items()},
                    })
                    test_events.insert(0, "cooldown_minutes", cooldown)
                    test_events.insert(0, "bridge_normal_windows", bridge)
                    test_events.insert(0, "min_anomalous_windows", persistence)
                    test_events.insert(0, "threshold", threshold)
                    test_events.insert(0, "normal_validation_percentile", percentile)
                    test_event_frames.append(test_events)

    metrics = pd.DataFrame(metric_rows)
    validation_events = pd.concat(validation_event_frames, ignore_index=True)
    event_frames = pd.concat(test_event_frames, ignore_index=True)
    metrics_path = paths.metrics_dir / "lstm_alarm_policy_comparison.csv"
    validation_events_path = (
        paths.metrics_dir / "lstm_validation_alarm_events.csv"
    )
    events_path = paths.metrics_dir / "lstm_test_alarm_events.csv"
    metrics.to_csv(metrics_path, index=False)
    validation_events.to_csv(validation_events_path, index=False)
    event_frames.to_csv(events_path, index=False)

    display_columns = [
        "normal_validation_percentile",
        "min_anomalous_windows",
        "bridge_normal_windows",
        "cooldown_minutes",
        "validation_normal_false_alarm_events_per_24h",
        "validation_point_recall",
        "validation_failure_3_detected",
        "validation_event_recall",
        "test_false_alarm_events_per_24h",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_detected_failure_events",
        "test_failure_4_detection_delay_minutes",
    ]
    print(metrics[display_columns].to_string(index=False))
    print(f"Saved policy comparison: {metrics_path}")
    print(f"Saved validation alarm events: {validation_events_path}")
    print(f"Saved test alarm events: {events_path}")
    print(
        "Thresholds came from normal validation percentiles. Test labels were used "
        "only for reporting, not policy selection."
    )


if __name__ == "__main__":
    main()
