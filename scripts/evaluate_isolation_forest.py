#!/usr/bin/env python3
"""Train and evaluate Isolation Forest with the LSTM's temporal protocol."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.experiment_paths import resolve_experiment_paths
from data.loader import load_config
from data.understanding import DOCUMENTED_FAILURE_REPORTS
from data.window_dataset import filter_failure_windows, valid_window_start_indices
from models.isolation_forest import IsolationForestBaseline
from scripts.calibrate_lstm_thresholds import _normal_validation_thresholds
from evaluation.experiment_registry import (
    save_experiment_registry,
    save_selected_policy,
)
from evaluation.alarm_policy import AlarmPolicyConfig
from scripts.evaluate_lstm_alarm_policies import (
    BRIDGE_OPTIONS,
    COOLDOWN_OPTIONS_MINUTES,
    PERSISTENCE_OPTIONS,
    _evaluate_split,
)


VALIDATION_UNMATCHED_ALARM_BUDGET = 5.0
CALIBRATION_PERCENTILES = (95.0, 97.0, 99.0)
PROVISIONAL_LSTM_POLICY = {
    "normal_validation_percentile": 99.0,
    "min_anomalous_windows": 1,
    "bridge_normal_windows": 1,
    "cooldown_minutes": 0.0,
}
MATCHED_COMPARISON_POLICY = {
    "normal_validation_percentile": 99.0,
    "min_anomalous_windows": 1,
    "bridge_normal_windows": 1,
    "cooldown_minutes": 5.0,
}


def _window_score_frame(
    data: pd.DataFrame,
    row_scores: np.ndarray,
    *,
    window_size: int,
    stride: int,
    max_gap_seconds: float,
) -> pd.DataFrame:
    if len(data) != len(row_scores):
        raise ValueError("Data rows and Isolation Forest scores must have equal lengths.")
    starts = valid_window_start_indices(
        data,
        timestamp_column="timestamp",
        window_size=window_size,
        stride=stride,
        max_gap_seconds=max_gap_seconds,
    )
    if not starts:
        raise ValueError("No valid temporal windows are available for scoring.")

    timestamps = pd.to_datetime(data["timestamp"])
    row_scores = np.asarray(row_scores, dtype=float)
    window_values = np.lib.stride_tricks.sliding_window_view(
        row_scores,
        window_size,
    )[starts].mean(axis=1)
    ends = np.asarray(starts, dtype=np.int64) + window_size - 1
    return pd.DataFrame({
        "window_start": timestamps.iloc[starts].reset_index(drop=True),
        "window_end": timestamps.iloc[ends].reset_index(drop=True),
        "anomaly_score": window_values,
    })


def _score_rows(
    model: IsolationForestBaseline,
    data: pd.DataFrame,
    feature_columns: list[str],
    *,
    window_size: int,
    stride: int,
    max_gap_seconds: float,
) -> tuple[pd.DataFrame, float]:
    started = time.perf_counter()
    row_scores = model.anomaly_score(data[feature_columns])
    elapsed = time.perf_counter() - started
    return (
        _window_score_frame(
            data,
            row_scores,
            window_size=window_size,
            stride=stride,
            max_gap_seconds=max_gap_seconds,
        ),
        elapsed,
    )


def _assert_matches_lstm_windows(
    model_scores: pd.DataFrame,
    lstm_scores: pd.DataFrame,
    *,
    split_name: str,
) -> None:
    for column in ("window_start", "window_end"):
        if not pd.to_datetime(model_scores[column]).reset_index(drop=True).equals(
            pd.to_datetime(lstm_scores[column]).reset_index(drop=True)
        ):
            raise RuntimeError(
                f"Isolation Forest {split_name} windows do not align with LSTM."
            )


def _select_validation_policy(
    policies: pd.DataFrame,
    *,
    unmatched_alarm_budget: float,
) -> pd.Series:
    eligible = policies.loc[
        (
            policies["validation_normal_unmatched_alarm_events_per_24h"]
            <= unmatched_alarm_budget
        )
        & policies["validation_failure_3_detected"]
    ]
    if eligible.empty:
        raise ValueError(
            "No Isolation Forest policy met the validation unmatched-alarm budget "
            "and detected validation failure #3."
        )
    return eligible.sort_values(
        [
            "validation_point_recall",
            "validation_event_recall",
            "validation_normal_unmatched_alarm_events_per_24h",
            "normal_validation_percentile",
            "min_anomalous_windows",
        ],
        ascending=[False, False, True, False, False],
        kind="stable",
    ).iloc[0]


def _find_policy_row(
    policies: pd.DataFrame,
    policy: dict[str, float | int],
    *,
    model_name: str,
) -> pd.Series:
    matches = policies
    for column, value in policy.items():
        matches = matches.loc[matches[column] == value]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one {model_name} row for policy {policy}; "
            f"found {len(matches)}."
        )
    return matches.iloc[0]


def _hydrate_lstm_policy_metadata(
    policies: pd.DataFrame,
    model_config: dict[str, object],
    *,
    fallback_gap_seconds: float,
) -> tuple[pd.DataFrame, float]:
    normalized = policies.copy()
    for column in ("window_size", "stride"):
        if column not in normalized:
            normalized[column] = int(model_config[column])

    if "recording_gap_break_seconds" not in normalized:
        return normalized, fallback_gap_seconds

    gap_values = pd.to_numeric(
        normalized["recording_gap_break_seconds"],
        errors="coerce",
    ).dropna().unique()
    if len(gap_values) != 1:
        raise ValueError(
            "LSTM policy rows must use one recording-gap break value to "
            "support a matched comparison."
        )
    return normalized, float(gap_values[0])


def _matched_policy_comparison_row(
    model_name: str,
    policy_row: pd.Series,
) -> dict[str, object]:
    metric_columns = (
        "threshold",
        "validation_normal_unmatched_alarm_events_per_24h",
        "validation_point_precision",
        "validation_point_recall",
        "validation_point_f1",
        "validation_point_false_positive_rate",
        "validation_failure_3_detection_delay_minutes",
        "validation_event_recall",
        "validation_event_f1",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_false_positive_rate",
        "test_unmatched_alarm_events_per_24h",
        "test_event_precision",
        "test_event_recall",
        "test_event_f1",
        "test_failure_4_detection_delay_minutes",
    )
    return {
        "model": model_name,
        **MATCHED_COMPARISON_POLICY,
        **{column: policy_row[column] for column in metric_columns},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Fit Isolation Forest on normal training rows, calibrate on normal "
            "validation scores, and report held-out test performance."
        )
    )
    parser.add_argument("--run-name", default="mixed_scaling")
    args = parser.parse_args()

    root = REPO_ROOT
    config = load_config(root / "configs" / "config.yaml")
    alarm_policy = AlarmPolicyConfig.from_config(config)
    global VALIDATION_UNMATCHED_ALARM_BUDGET
    global CALIBRATION_PERCENTILES
    global PROVISIONAL_LSTM_POLICY
    global MATCHED_COMPARISON_POLICY
    VALIDATION_UNMATCHED_ALARM_BUDGET = (
        alarm_policy.validation_unmatched_alarm_budget_per_24h
    )
    CALIBRATION_PERCENTILES = alarm_policy.calibration_percentiles
    PROVISIONAL_LSTM_POLICY = alarm_policy.provisional_lstm
    MATCHED_COMPARISON_POLICY = alarm_policy.matched_comparison
    paths = resolve_experiment_paths(
        root,
        args.run_name,
        baseline_processed_dir=config.get("data", {}).get(
            "processed_dir",
            "data/processed",
        ),
    )
    summary_path = paths.metrics_dir / "preprocessing_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    feature_columns = list(summary["selected_numeric_features"])
    lstm_config = json.loads(
        (paths.model_dir / "config.json").read_text(encoding="utf-8")
    )
    window_size = int(lstm_config["window_size"])
    stride = int(lstm_config["stride"])
    max_gap_seconds = float(lstm_config["max_gap_seconds"])
    lstm_policies = pd.read_csv(
        paths.metrics_dir / "lstm_alarm_policy_comparison.csv"
    )
    lstm_policies, matched_gap_seconds = _hydrate_lstm_policy_metadata(
        lstm_policies,
        lstm_config,
        fallback_gap_seconds=float(
            alarm_policy.matched_comparison["recording_gap_break_seconds"]
        ),
    )
    MATCHED_COMPARISON_POLICY = {
        **MATCHED_COMPARISON_POLICY,
        "recording_gap_break_seconds": matched_gap_seconds,
    }
    max_start_gap_seconds = float(
        MATCHED_COMPARISON_POLICY["recording_gap_break_seconds"]
    )

    splits = {
        name: pd.read_csv(
            paths.processed_dir / f"{name}.csv",
            parse_dates=["timestamp"],
        )
        for name in ("train", "validation", "test")
    }
    for name, data in splits.items():
        missing_columns = set(feature_columns + ["timestamp"]) - set(data.columns)
        if missing_columns:
            raise ValueError(
                f"{name} split is missing columns: {sorted(missing_columns)}"
            )
        if not data["timestamp"].is_monotonic_increasing:
            raise ValueError(f"{name} timestamps must be in chronological order.")
        if data[feature_columns].isna().any().any():
            raise ValueError(f"{name} sensor features contain missing values.")

    normal_train = filter_failure_windows(
        splits["train"],
        timestamp_column="timestamp",
        failure_windows=DOCUMENTED_FAILURE_REPORTS,
    )
    if normal_train.empty:
        raise ValueError("No normal training rows remain after failure exclusion.")

    model_config = {
        "isolation_forest": {
            "n_estimators": 200,
            "contamination": "auto",
            "max_samples": "auto",
            "random_state": 42,
            "n_jobs": -1,
        }
    }
    model = IsolationForestBaseline(model_config)
    fit_started = time.perf_counter()
    model.fit(normal_train[feature_columns])
    fit_seconds = time.perf_counter() - fit_started

    model_dir = root / "models" / f"isolation_forest_{args.run_name}"
    model.save(model_dir)
    validation_scores, validation_scoring_seconds = _score_rows(
        model,
        splits["validation"],
        feature_columns,
        window_size=window_size,
        stride=stride,
        max_gap_seconds=max_gap_seconds,
    )
    test_scores, test_scoring_seconds = _score_rows(
        model,
        splits["test"],
        feature_columns,
        window_size=window_size,
        stride=stride,
        max_gap_seconds=max_gap_seconds,
    )

    lstm_validation_scores = pd.read_csv(
        paths.metrics_dir / "lstm_validation_scores.csv",
        parse_dates=["window_start", "window_end"],
    )
    lstm_test_scores = pd.read_csv(
        paths.metrics_dir / "lstm_test_scores.csv",
        parse_dates=["window_start", "window_end"],
    )
    _assert_matches_lstm_windows(
        validation_scores,
        lstm_validation_scores,
        split_name="validation",
    )
    _assert_matches_lstm_windows(test_scores, lstm_test_scores, split_name="test")

    thresholds, failure_mask = _normal_validation_thresholds(
        validation_scores,
        percentiles=CALIBRATION_PERCENTILES,
        score_column="anomaly_score",
    )
    validation_score_path = paths.metrics_dir / "isolation_forest_validation_scores.csv"
    test_score_path = paths.metrics_dir / "isolation_forest_test_scores.csv"
    validation_scores.to_csv(validation_score_path, index=False)
    test_scores.to_csv(test_score_path, index=False)

    metrics_rows: list[dict[str, object]] = []
    validation_event_frames: list[pd.DataFrame] = []
    test_event_frames: list[pd.DataFrame] = []
    for percentile, threshold in thresholds.items():
        for persistence in PERSISTENCE_OPTIONS:
            for bridge in BRIDGE_OPTIONS:
                for cooldown in COOLDOWN_OPTIONS_MINUTES:
                    validation_metrics, validation_events = _evaluate_split(
                        validation_scores,
                        threshold=threshold,
                        failure_windows=DOCUMENTED_FAILURE_REPORTS,
                        min_anomalous_windows=persistence,
                        bridge_normal_windows=bridge,
                        cooldown_minutes=cooldown,
                        max_start_gap_seconds=max_start_gap_seconds,
                        score_column="anomaly_score",
                    )
                    test_metrics, test_events = _evaluate_split(
                        test_scores,
                        threshold=threshold,
                        failure_windows=DOCUMENTED_FAILURE_REPORTS,
                        min_anomalous_windows=persistence,
                        bridge_normal_windows=bridge,
                        cooldown_minutes=cooldown,
                        max_start_gap_seconds=max_start_gap_seconds,
                        score_column="anomaly_score",
                    )
                    policy = {
                        "normal_validation_percentile": percentile,
                        "threshold": threshold,
                        "window_size": window_size,
                        "stride": stride,
                        "min_anomalous_windows": persistence,
                        "bridge_normal_windows": bridge,
                        "cooldown_minutes": cooldown,
                        "recording_gap_break_seconds": max_start_gap_seconds,
                    }
                    metrics_rows.append({
                        **policy,
                        "validation_normal_unmatched_alarm_events_per_24h":
                            validation_metrics["unmatched_alarm_events_per_24h"],
                        "validation_point_precision": validation_metrics["precision"],
                        "validation_point_recall": validation_metrics["recall"],
                        "validation_point_f1": validation_metrics["f1"],
                        "validation_point_false_positive_rate":
                            validation_metrics["false_positive_rate"],
                        "validation_failure_3_detected":
                            validation_metrics.get(
                                "failure_3_detection_delay_minutes"
                            ) is not None,
                        "validation_failure_3_detection_delay_minutes":
                            validation_metrics.get(
                                "failure_3_detection_delay_minutes"
                            ),
                        "validation_event_recall": validation_metrics["event_recall"],
                        "validation_event_f1": validation_metrics["event_f1"],
                        "validation_alarm_events": validation_metrics["alarm_events"],
                        "validation_unmatched_alarm_events":
                            validation_metrics["unmatched_alarm_events"],
                        **{f"test_{key}": value for key, value in test_metrics.items()},
                    })
                    for events, frames in (
                        (validation_events, validation_event_frames),
                        (test_events, test_event_frames),
                    ):
                        for key, value in reversed(list(policy.items())):
                            events.insert(0, key, value)
                        frames.append(events)

    metrics = pd.DataFrame(metrics_rows)
    selected_if = _select_validation_policy(
        metrics,
        unmatched_alarm_budget=VALIDATION_UNMATCHED_ALARM_BUDGET,
    )
    metrics["selected_by_validation"] = False
    selected_index = metrics.index[
        (metrics["normal_validation_percentile"]
         == selected_if["normal_validation_percentile"])
        & (metrics["min_anomalous_windows"] == selected_if["min_anomalous_windows"])
        & (metrics["bridge_normal_windows"] == selected_if["bridge_normal_windows"])
        & (metrics["cooldown_minutes"] == selected_if["cooldown_minutes"])
    ][0]
    metrics.loc[selected_index, "selected_by_validation"] = True

    comparison_path = paths.metrics_dir / "lstm_isolation_forest_comparison.csv"
    matched_comparison_path = (
        paths.metrics_dir / "lstm_isolation_forest_matched_policy_comparison.csv"
    )
    selected_lstm = _find_policy_row(
        lstm_policies,
        PROVISIONAL_LSTM_POLICY,
        model_name="provisional LSTM",
    )
    comparison_rows = [
        {
            "model": "LSTM Autoencoder",
            "selected_by_validation": True,
            "normal_validation_percentile":
                PROVISIONAL_LSTM_POLICY["normal_validation_percentile"],
            "min_anomalous_windows": PROVISIONAL_LSTM_POLICY["min_anomalous_windows"],
            "bridge_normal_windows": PROVISIONAL_LSTM_POLICY["bridge_normal_windows"],
            "cooldown_minutes": PROVISIONAL_LSTM_POLICY["cooldown_minutes"],
            **selected_lstm.to_dict(),
        },
        {
            "model": "Isolation Forest",
            "selected_by_validation": True,
            "training_rows": len(normal_train),
            "fit_seconds": fit_seconds,
            "validation_scoring_seconds": validation_scoring_seconds,
            "test_scoring_seconds": test_scoring_seconds,
            **selected_if.to_dict(),
        },
    ]
    comparison = pd.DataFrame(comparison_rows)
    matched_lstm = _find_policy_row(
        lstm_policies,
        MATCHED_COMPARISON_POLICY,
        model_name="matched-policy LSTM",
    )
    matched_if = _find_policy_row(
        metrics,
        MATCHED_COMPARISON_POLICY,
        model_name="matched-policy Isolation Forest",
    )
    matched_comparison = pd.DataFrame([
        _matched_policy_comparison_row("LSTM Autoencoder", matched_lstm),
        _matched_policy_comparison_row("Isolation Forest", matched_if),
    ])

    calibration = pd.DataFrame([
        {
            "normal_validation_percentile": percentile,
            "threshold": threshold,
            "normal_validation_windows": int((~failure_mask).sum()),
            "threshold_source": "normal-only validation window scores",
        }
        for percentile, threshold in thresholds.items()
    ])
    validation_events = pd.concat(validation_event_frames, ignore_index=True)
    test_events = pd.concat(test_event_frames, ignore_index=True)
    calibration.to_csv(
        paths.metrics_dir / "isolation_forest_threshold_calibration.csv",
        index=False,
    )
    metrics.to_csv(
        paths.metrics_dir / "isolation_forest_alarm_policy_comparison.csv",
        index=False,
    )
    validation_events.to_csv(
        paths.metrics_dir / "isolation_forest_validation_alarm_events.csv",
        index=False,
    )
    test_events.to_csv(
        paths.metrics_dir / "isolation_forest_test_alarm_events.csv",
        index=False,
    )
    comparison.to_csv(comparison_path, index=False)
    matched_comparison.to_csv(matched_comparison_path, index=False)
    selected_policy = {
        "normal_validation_percentile": float(
            selected_if["normal_validation_percentile"]
        ),
        "threshold": float(selected_if["threshold"]),
        "min_anomalous_windows": int(selected_if["min_anomalous_windows"]),
        "bridge_normal_windows": int(selected_if["bridge_normal_windows"]),
        "cooldown_minutes": float(selected_if["cooldown_minutes"]),
    }
    metadata = {
        "run_name": args.run_name,
        "feature_columns": feature_columns,
        "compute_resources": {
            "device": "cpu",
            "cpu_count": os.cpu_count(),
            "platform": platform.platform(),
        },
        "scaling_method": summary["preprocessing"]["scaling_method"],
        "training_rows_total": len(splits["train"]),
        "training_rows_normal": len(normal_train),
        "documented_failure_rows_excluded_from_fit": (
            len(splits["train"]) - len(normal_train)
        ),
        "window_size": window_size,
        "stride": stride,
        "max_gap_seconds": max_gap_seconds,
        "window_score_aggregation": "mean row anomaly score",
        "normal_validation_percentiles": list(CALIBRATION_PERCENTILES),
        "validation_unmatched_alarm_budget_per_24h":
            VALIDATION_UNMATCHED_ALARM_BUDGET,
        "selected_policy": selected_policy,
        "test_used_for_policy_selection": False,
        "fit_seconds": fit_seconds,
        "validation_scoring_seconds": validation_scoring_seconds,
        "test_scoring_seconds": test_scoring_seconds,
    }
    (model_dir / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    save_selected_policy(
        model_dir,
        model_name="Isolation Forest",
        policy=selected_policy,
        test_used_for_policy_selection=False,
    )
    save_experiment_registry(
        model_dir,
        experiment_id=f"{args.run_name}-isolation-forest",
        repo_root=root,
        manifest={
            "execution_time_utc": datetime.now(timezone.utc).isoformat(),
            "run_name": args.run_name,
            "dataset_split": summary.get("split_timestamps"),
            "preprocessing": summary.get("preprocessing"),
            "model": "Isolation Forest",
            "model_config": model_config,
            "selected_policy": selected_policy,
            "test_used_for_policy_selection": False,
            "result_locations": {
                "comparison": str(comparison_path),
                "matched_comparison": str(matched_comparison_path),
                "validation_events": str(
                    paths.metrics_dir / "isolation_forest_validation_alarm_events.csv"
                ),
                "test_events": str(
                    paths.metrics_dir / "isolation_forest_test_alarm_events.csv"
                ),
            },
        },
    )

    print("Selected Isolation Forest policy (validation only):")
    print(selected_if.to_string())
    print("\nProvisional LSTM vs Isolation Forest:")
    print(comparison[
        [
            "model",
            "normal_validation_percentile",
            "min_anomalous_windows",
            "bridge_normal_windows",
            "cooldown_minutes",
            "validation_normal_unmatched_alarm_events_per_24h",
            "validation_point_recall",
            "validation_event_recall",
            "test_unmatched_alarm_events_per_24h",
            "test_recall",
            "test_event_recall",
        ]
    ].to_string(index=False))
    print("\nMatched policy (p99, 1 hit, bridge 1, cooldown 5 minutes):")
    print(matched_comparison.to_string(index=False))
    print(f"\nSaved model: {model_dir}")
    print(f"Saved comparison: {comparison_path}")
    print(f"Saved matched-policy comparison: {matched_comparison_path}")
    print("Test metrics are report-only and did not select either policy.")


if __name__ == "__main__":
    main()
