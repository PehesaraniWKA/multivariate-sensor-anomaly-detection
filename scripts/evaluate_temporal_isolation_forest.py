#!/usr/bin/env python3
"""Train and evaluate a separate temporal-window Isolation Forest."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.experiment_paths import resolve_experiment_paths
from data.loader import load_config
from data.understanding import DOCUMENTED_FAILURE_REPORTS
from evaluation.alarm_policy import AlarmPolicyConfig
from evaluation.experiment_registry import (
    save_experiment_registry,
    save_selected_policy,
)
from features.temporal_features import extract_temporal_features
from models.isolation_forest import IsolationForestBaseline
from scripts.evaluate_lstm_alarm_policies import _evaluate_split


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate temporal-feature Isolation Forest in a separate run."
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

    summary = json.loads(
        (paths.metrics_dir / "preprocessing_summary.json").read_text(
            encoding="utf-8"
        )
    )
    preprocessing = summary["preprocessing"]
    continuous_features = list(preprocessing["scaled_features"])
    state_features = list(preprocessing["state_features"])
    policy = dict(alarm_policy.matched_comparison)
    window_size = int(policy["window_size"])
    stride = int(policy["stride"])
    max_gap_seconds = float(
        preprocessing.get("max_contiguous_gap_seconds", 60)
    )
    splits = {
        name: pd.read_csv(
            paths.processed_dir / f"{name}.csv",
            parse_dates=["timestamp"],
        )
        for name in ("train", "validation", "test")
    }

    training_feature_started = time.perf_counter()
    train_features, train_timestamps = extract_temporal_features(
        splits["train"],
        continuous_features=continuous_features,
        state_features=state_features,
        window_size=window_size,
        stride=stride,
        max_gap_seconds=max_gap_seconds,
        failure_windows=DOCUMENTED_FAILURE_REPORTS,
    )
    if train_features.empty:
        raise ValueError("No normal temporal training windows remain")
    training_feature_seconds = time.perf_counter() - training_feature_started

    validation_feature_started = time.perf_counter()
    validation_features, validation_timestamps = extract_temporal_features(
        splits["validation"],
        continuous_features=continuous_features,
        state_features=state_features,
        window_size=window_size,
        stride=stride,
        max_gap_seconds=max_gap_seconds,
    )
    validation_feature_seconds = time.perf_counter() - validation_feature_started
    test_feature_started = time.perf_counter()
    test_features, test_timestamps = extract_temporal_features(
        splits["test"],
        continuous_features=continuous_features,
        state_features=state_features,
        window_size=window_size,
        stride=stride,
        max_gap_seconds=max_gap_seconds,
    )
    test_feature_seconds = time.perf_counter() - test_feature_started

    scaler = StandardScaler()
    scaler_started = time.perf_counter()
    train_matrix = scaler.fit_transform(train_features.to_numpy(dtype=float))
    scaler_fit_seconds = time.perf_counter() - scaler_started
    validation_matrix = scaler.transform(
        validation_features.to_numpy(dtype=float)
    )
    test_matrix = scaler.transform(test_features.to_numpy(dtype=float))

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
    model.fit(
        pd.DataFrame(
            train_matrix,
            columns=train_features.columns,
        )
    )
    fit_seconds = time.perf_counter() - fit_started
    train_features = train_features

    validation_scoring_started = time.perf_counter()
    validation_scores = model.anomaly_score(
        pd.DataFrame(validation_matrix, columns=validation_features.columns)
    )
    validation_scoring_seconds = (
        time.perf_counter() - validation_scoring_started
    )
    test_scoring_started = time.perf_counter()
    test_scores = model.anomaly_score(
        pd.DataFrame(test_matrix, columns=test_features.columns)
    )
    test_scoring_seconds = time.perf_counter() - test_scoring_started

    normal_mask = np.ones(len(validation_scores), dtype=bool)
    starts = pd.to_datetime(validation_timestamps["window_start"])
    ends = pd.to_datetime(validation_timestamps["window_end"])
    for failure in DOCUMENTED_FAILURE_REPORTS:
        failure_start = pd.Timestamp(failure["start"])
        failure_end = pd.Timestamp(failure["end"])
        normal_mask &= ~(
            (starts <= failure_end) & (ends >= failure_start)
        )
    normal_scores = validation_scores[normal_mask]
    if len(normal_scores) == 0:
        raise ValueError("No normal-validation temporal windows remain")

    percentile = float(policy["normal_validation_percentile"])
    if percentile <= 0 or percentile >= 100:
        raise ValueError("normal_validation_percentile must be between 0 and 100")
    threshold = float(np.percentile(normal_scores, percentile))
    policy["normal_validation_percentile"] = percentile
    policy["threshold"] = threshold
    policy["recording_gap_break_seconds"] = float(
        policy["recording_gap_break_seconds"]
    )

    validation_score_frame = validation_timestamps.copy()
    validation_score_frame["anomaly_score"] = validation_scores
    test_score_frame = test_timestamps.copy()
    test_score_frame["anomaly_score"] = test_scores

    max_start_gap_seconds = float(policy["recording_gap_break_seconds"])
    validation_metrics, validation_events = _evaluate_split(
        validation_score_frame,
        threshold=threshold,
        failure_windows=DOCUMENTED_FAILURE_REPORTS,
        min_anomalous_windows=int(policy["min_anomalous_windows"]),
        bridge_normal_windows=int(policy["bridge_normal_windows"]),
        cooldown_minutes=float(policy["cooldown_minutes"]),
        max_start_gap_seconds=max_start_gap_seconds,
        score_column="anomaly_score",
    )
    test_metrics, test_events = _evaluate_split(
        test_score_frame,
        threshold=threshold,
        failure_windows=DOCUMENTED_FAILURE_REPORTS,
        min_anomalous_windows=int(policy["min_anomalous_windows"]),
        bridge_normal_windows=int(policy["bridge_normal_windows"]),
        cooldown_minutes=float(policy["cooldown_minutes"]),
        max_start_gap_seconds=max_start_gap_seconds,
        score_column="anomaly_score",
    )

    model_dir = root / "models" / f"temporal_isolation_forest_{args.run_name}"
    model.save(model_dir)
    joblib.dump(
        {
            "scaler": scaler,
            "feature_names": list(train_features.columns),
        },
        model_dir / "temporal_feature_scaler.joblib",
    )
    validation_score_frame.to_csv(
        paths.metrics_dir
        / "temporal_isolation_forest_validation_scores.csv",
        index=False,
    )
    test_score_frame.to_csv(
        paths.metrics_dir / "temporal_isolation_forest_test_scores.csv",
        index=False,
    )
    validation_events.to_csv(
        paths.metrics_dir
        / "temporal_isolation_forest_validation_alarm_events.csv",
        index=False,
    )
    test_events.to_csv(
        paths.metrics_dir / "temporal_isolation_forest_test_alarm_events.csv",
        index=False,
    )

    selected_policy = {
        "normal_validation_percentile": percentile,
        "threshold": threshold,
        "min_anomalous_windows": int(policy["min_anomalous_windows"]),
        "bridge_normal_windows": int(policy["bridge_normal_windows"]),
        "cooldown_minutes": float(policy["cooldown_minutes"]),
    }
    save_selected_policy(
        model_dir,
        model_name="Temporal Isolation Forest",
        policy=selected_policy,
        test_used_for_policy_selection=False,
    )
    save_experiment_registry(
        model_dir,
        experiment_id=f"{args.run_name}-temporal-isolation-forest",
        repo_root=root,
        manifest={
            "execution_time_utc": datetime.now(timezone.utc).isoformat(),
            "model": "Temporal Isolation Forest",
            "window_size": window_size,
            "stride": stride,
            "max_gap_seconds": max_gap_seconds,
            "normal_training_windows": len(train_features),
            "validation_windows": len(validation_features),
            "test_windows": len(test_features),
            "temporal_feature_count": len(train_features.columns),
            "selected_policy": selected_policy,
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "test_used_for_policy_selection": False,
            "fit_seconds": fit_seconds,
            "training_feature_extraction_seconds": training_feature_seconds,
            "scaler_fit_seconds": scaler_fit_seconds,
            "validation_feature_extraction_seconds": validation_feature_seconds,
            "test_feature_extraction_seconds": test_feature_seconds,
            "validation_scoring_seconds": validation_scoring_seconds,
            "test_scoring_seconds": test_scoring_seconds,
            "validation_inference_seconds": (
                validation_feature_seconds + validation_scoring_seconds
            ),
            "test_inference_seconds": (
                test_feature_seconds + test_scoring_seconds
            ),
            "compute_resources": {
                "device": "cpu",
                "cpu_count": os.cpu_count(),
                "platform": platform.platform(),
                "scikit_learn_version": __import__("sklearn").__version__,
            },
        },
    )

    print(
        json.dumps(
            {
                "model": "Temporal Isolation Forest",
                "threshold": threshold,
                "validation_normal_unmatched_alarm_events_per_24h":
                    validation_metrics["unmatched_alarm_events_per_24h"],
                "validation_point_recall": validation_metrics["recall"],
                "test_point_recall": test_metrics["recall"],
                "test_unmatched_alarm_events_per_24h":
                    test_metrics["unmatched_alarm_events_per_24h"],
            },
            indent=2,
        )
    )
    print(f"Saved Temporal Isolation Forest: {model_dir}")


if __name__ == "__main__":
    main()
