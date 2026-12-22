#!/usr/bin/env python3
"""Calibrate LSTM thresholds on normal validation scores and report test results."""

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


DEFAULT_PERCENTILES = (95.0, 97.0, 99.0)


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


def _normal_validation_thresholds(
    validation_scores: pd.DataFrame,
    *,
    percentiles: Iterable[float] = DEFAULT_PERCENTILES,
    failure_windows: Iterable[dict[str, str]] = DOCUMENTED_FAILURE_REPORTS,
    score_column: str = "reconstruction_error",
) -> tuple[dict[float, float], np.ndarray]:
    if score_column not in validation_scores.columns:
        raise ValueError(f"Missing validation score column: {score_column}")
    failure_mask = _failure_overlap_mask(validation_scores, failure_windows)
    normal_scores = validation_scores.loc[
        ~failure_mask,
        score_column,
    ].to_numpy(dtype=float)
    if not normal_scores.size:
        raise ValueError("No failure-free validation windows are available.")
    if not np.isfinite(normal_scores).all():
        raise ValueError("Normal validation scores contain non-finite values.")

    thresholds: dict[float, float] = {}
    for percentile in percentiles:
        if not 0 < percentile < 100:
            raise ValueError("Calibration percentiles must be between 0 and 100.")
        thresholds[float(percentile)] = float(np.percentile(normal_scores, percentile))
    return thresholds, failure_mask


def _group_threshold_events(
    scores: pd.DataFrame,
    predictions: np.ndarray,
    *,
    max_start_gap_seconds: float,
) -> pd.DataFrame:
    if len(scores) != len(predictions):
        raise ValueError("Scores and predictions must have equal lengths.")

    timestamps = pd.to_datetime(scores["window_start"]).reset_index(drop=True)
    window_ends = pd.to_datetime(scores["window_end"]).reset_index(drop=True)
    values = scores["reconstruction_error"].to_numpy(dtype=float)
    predicted = np.asarray(predictions, dtype=bool)
    event_rows: list[dict[str, object]] = []

    start_index: int | None = None
    previous_index: int | None = None
    for index, is_anomaly in enumerate(predicted):
        gap_break = (
            previous_index is not None
            and (timestamps.iloc[index] - timestamps.iloc[previous_index]).total_seconds()
            > max_start_gap_seconds
        )
        if start_index is not None and (not is_anomaly or gap_break):
            end_index = previous_index
            assert end_index is not None
            event_rows.append({
                "event_id": len(event_rows) + 1,
                "start_time": timestamps.iloc[start_index],
                "first_alert_time": window_ends.iloc[start_index],
                "end_time": window_ends.iloc[end_index],
                "anomalous_windows": int(predicted[start_index : end_index + 1].sum()),
                "max_score": float(values[start_index : end_index + 1].max()),
                "mean_score": float(values[start_index : end_index + 1].mean()),
            })
            start_index = None

        if is_anomaly and start_index is None:
            start_index = index
        previous_index = index

    if start_index is not None:
        end_index = len(predicted) - 1
        event_rows.append({
            "event_id": len(event_rows) + 1,
            "start_time": timestamps.iloc[start_index],
            "first_alert_time": window_ends.iloc[start_index],
            "end_time": window_ends.iloc[end_index],
            "anomalous_windows": int(predicted[start_index : end_index + 1].sum()),
            "max_score": float(values[start_index : end_index + 1].max()),
            "mean_score": float(values[start_index : end_index + 1].mean()),
        })

    return pd.DataFrame(
        event_rows,
        columns=[
            "event_id",
            "start_time",
            "first_alert_time",
            "end_time",
            "anomalous_windows",
            "max_score",
            "mean_score",
        ],
    )


def _observed_normal_hours(
    scores: pd.DataFrame,
    failure_mask: np.ndarray,
    *,
    max_start_gap_seconds: float,
) -> float:
    starts = pd.to_datetime(scores["window_start"])
    gaps = starts.diff().dt.total_seconds().to_numpy()
    normal = ~failure_mask
    observed_intervals = (
        normal[1:]
        & normal[:-1]
        & (gaps[1:] > 0)
        & (gaps[1:] <= max_start_gap_seconds)
    )
    return float(gaps[1:][observed_intervals].sum() / 3600.0)


def _evaluate_events(
    scores: pd.DataFrame,
    predictions: np.ndarray,
    *,
    failure_windows: list[dict[str, str]],
    max_start_gap_seconds: float,
) -> tuple[dict[str, object], pd.DataFrame]:
    events = _group_threshold_events(
        scores,
        predictions,
        max_start_gap_seconds=max_start_gap_seconds,
    )
    observed_failures = [
        failure for failure in failure_windows
        if (
            pd.Timestamp(failure["start"]) <= pd.to_datetime(scores["window_end"]).max()
            and pd.Timestamp(failure["end"]) >= pd.to_datetime(scores["window_start"]).min()
        )
    ]

    event_failure_ids: list[str | None] = []
    for _, event in events.iterrows():
        match = next(
            (
                failure["id"]
                for failure in observed_failures
                if (
                    event["start_time"] <= pd.Timestamp(failure["end"])
                    and event["end_time"] >= pd.Timestamp(failure["start"])
                )
            ),
            None,
        )
        event_failure_ids.append(match)
    events["matched_failure_id"] = event_failure_ids
    events["unmatched_to_documented_failure"] = (
        events["matched_failure_id"].isna()
    )

    matched_ids = set(events["matched_failure_id"].dropna().astype(str))
    total_events = len(events)
    matched_events = (
        int((~events["unmatched_to_documented_failure"]).sum())
        if total_events
        else 0
    )
    unmatched_alarm_events = total_events - matched_events
    detected_failures = sum(
        str(failure["id"]) in matched_ids for failure in observed_failures
    )
    event_precision = matched_events / total_events if total_events else 0.0
    event_recall = (
        detected_failures / len(observed_failures) if observed_failures else 0.0
    )
    event_f1 = (
        2 * event_precision * event_recall / (event_precision + event_recall)
        if event_precision + event_recall
        else 0.0
    )

    delays: dict[str, float | None] = {}
    for failure in observed_failures:
        matching = events.loc[events["matched_failure_id"] == failure["id"]]
        if matching.empty:
            delays[f"failure_{failure['id']}_detection_delay_minutes"] = None
        else:
            first_alert = matching.sort_values("first_alert_time").iloc[0]["first_alert_time"]
            delay_minutes = (
                pd.Timestamp(first_alert) - pd.Timestamp(failure["start"])
            ).total_seconds() / 60.0
            delays[f"failure_{failure['id']}_detection_delay_minutes"] = float(
                delay_minutes
            )

    failure_mask = _failure_overlap_mask(scores, failure_windows)
    normal_hours = _observed_normal_hours(
        scores,
        failure_mask,
        max_start_gap_seconds=max_start_gap_seconds,
    )
    metrics: dict[str, object] = {
        "test_alarm_events": total_events,
        "test_matched_alarm_events": matched_events,
        "test_unmatched_alarm_events": unmatched_alarm_events,
        "test_observed_failures": len(observed_failures),
        "test_detected_failures": detected_failures,
        "test_event_precision": float(event_precision),
        "test_event_recall": float(event_recall),
        "test_event_f1": float(event_f1),
        "test_observed_normal_hours": normal_hours,
        "test_unmatched_alarm_events_per_24h": (
            float(unmatched_alarm_events * 24.0 / normal_hours)
            if normal_hours > 0
            else None
        ),
        **delays,
    }
    return metrics, events


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate percentiles on normal validation scores; report test metrics."
    )
    parser.add_argument("--run-name", default="mixed_scaling")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "config.yaml")
    alarm_policy = AlarmPolicyConfig.from_config(config)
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
    for name, scores in (("validation", validation_scores), ("test", test_scores)):
        if scores.empty or not scores["window_start"].is_monotonic_increasing:
            raise ValueError(f"{name} scores must be non-empty and time-sorted.")
        if scores[["window_start", "window_end", "reconstruction_error"]].isna().any().any():
            raise ValueError(f"{name} scores contain missing values.")

    model_config = json.loads(
        (paths.model_dir / "config.json").read_text(encoding="utf-8")
    )
    max_start_gap_seconds = float(
        alarm_policy.matched_comparison["recording_gap_break_seconds"]
    )
    thresholds, validation_failure_mask = _normal_validation_thresholds(
        validation_scores,
        percentiles=alarm_policy.calibration_percentiles,
    )
    test_failure_mask = _failure_overlap_mask(
        test_scores,
        DOCUMENTED_FAILURE_REPORTS,
    )
    test_labels = test_failure_mask.astype(int)
    if not test_failure_mask.any() or test_failure_mask.all():
        raise ValueError("Test scores must include both documented failure and normal windows.")

    calibration_rows: list[dict[str, object]] = []
    event_frames: list[pd.DataFrame] = []
    for percentile, threshold in thresholds.items():
        validation_predictions = (
            validation_scores["reconstruction_error"].to_numpy(dtype=float) >= threshold
        )
        test_predictions = (
            test_scores["reconstruction_error"].to_numpy(dtype=float) >= threshold
        )
        point_metrics = compute_metrics(test_labels, test_predictions.astype(int))
        event_metrics, events = _evaluate_events(
            test_scores,
            test_predictions,
            failure_windows=DOCUMENTED_FAILURE_REPORTS,
            max_start_gap_seconds=max_start_gap_seconds,
        )
        events.insert(0, "normal_validation_percentile", percentile)
        events.insert(1, "threshold", threshold)
        event_frames.append(events)
        calibration_rows.append({
            "normal_validation_percentile": percentile,
            "threshold": threshold,
            "normal_validation_windows": int((~validation_failure_mask).sum()),
            "validation_normal_alert_rate": float(
                validation_predictions[~validation_failure_mask].mean()
            ),
            "test_precision": point_metrics["precision"],
            "test_recall": point_metrics["recall"],
            "test_f1": point_metrics["f1"],
            "test_false_positive_rate": point_metrics["false_positive_rate"],
            "test_true_positives": point_metrics["tp"],
            "test_false_positives": point_metrics["fp"],
            "test_false_negatives": point_metrics["fn"],
            "test_true_negatives": point_metrics["tn"],
            **event_metrics,
        })

    summary = pd.DataFrame(calibration_rows)
    events = pd.concat(event_frames, ignore_index=True)
    summary_path = paths.metrics_dir / "lstm_threshold_calibration.csv"
    events_path = paths.metrics_dir / "lstm_test_events_by_threshold.csv"
    summary.to_csv(summary_path, index=False)
    events.to_csv(events_path, index=False)

    legacy_threshold_path = paths.metrics_dir / "thresholds" / "lstm_threshold.json"
    if legacy_threshold_path.is_file():
        legacy = json.loads(legacy_threshold_path.read_text(encoding="utf-8"))
        print(
            "Existing threshold: "
            f"{legacy['threshold']:.12f}, strategy={legacy['strategy']}, "
            f"validation metrics={legacy['validation_metrics']}, "
            f"config={legacy['config']}"
        )
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"Saved calibration summary: {summary_path}")
    print(f"Saved thresholded test events: {events_path}")
    print("Percentile thresholds were derived from failure-free validation scores only.")
    print("Test metrics are reporting only; test scores did not select thresholds.")


if __name__ == "__main__":
    main()
