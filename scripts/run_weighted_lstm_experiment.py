#!/usr/bin/env python3
"""Train and evaluate one training-derived weighted causal LSTM ablation."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from data.loader import load_config
from data.understanding import DOCUMENTED_FAILURE_REPORTS
from data.window_dataset import WindowDataset
from evaluation.alarm_policy import AlarmPolicyConfig
from evaluation.event_detection import evaluate_failure_warnings
from evaluation.metrics import compute_metrics
from models.lstm_autoencoder import LSTMAutoencoder
from scripts.evaluate_lstm_alarm_policies import (
    _evaluate_split,
    _failure_overlap_mask,
)
from scripts.summarize_causal_experiment import _observed_hours


CAUSAL_DATA = ROOT / "data" / "processed_causal_v1"
BASELINE_MODEL = ROOT / "models" / "lstm_autoencoder_causal_v1"
WEIGHTED_MODEL = ROOT / "models" / "lstm_autoencoder_causal_weighted_v1"
BASELINE_METRICS = ROOT / "results" / "metrics" / "causal_v1"
ANALYSIS_METRICS = ROOT / "results" / "metrics" / "model_explainability_v1"
OUTPUT_METRICS = ROOT / "results" / "metrics" / "lstm_weighted_causal_v1"
OUTPUT_FIGURES = ROOT / "results" / "figures" / "lstm_weighted_causal_v1"
WEIGHT_MIN = 0.5
WEIGHT_MAX = 2.0


def _summarize_saved_ablation() -> pd.DataFrame:
    OUTPUT_METRICS.mkdir(parents=True, exist_ok=True)
    OUTPUT_FIGURES.mkdir(parents=True, exist_ok=True)
    policy = json.loads(
        (BASELINE_METRICS / "causal_alarm_policy_config.json").read_text(
            encoding="utf-8"
        )
    )
    baseline_threshold = float(
        policy["threshold_calibration"]["numerical_thresholds_by_model"][
            "LSTM Autoencoder"
        ]
    )
    weighted_threshold = float(
        json.loads(
            (WEIGHTED_MODEL / "selected_threshold.json").read_text(
                encoding="utf-8"
            )
        )["threshold"]
    )
    comparisons: list[tuple[str, pd.DataFrame, float]] = [
        (
            "original_causal_lstm",
            pd.read_csv(
                BASELINE_METRICS / "lstm_test_scores.csv",
                parse_dates=["window_start", "window_end"],
            ),
            baseline_threshold,
        ),
        (
            "training_error_weighted_causal_lstm",
            pd.read_csv(
                OUTPUT_METRICS / "weighted_lstm_test_scores.csv",
                parse_dates=["window_start", "window_end"],
            ),
            weighted_threshold,
        ),
    ]
    if not comparisons[0][1][["window_start", "window_end"]].equals(
        comparisons[1][1][["window_start", "window_end"]]
    ):
        raise ValueError("Weighted and baseline LSTM test timestamps differ.")

    rows: list[dict[str, object]] = []
    for model_name, scores, threshold in comparisons:
        metrics, warnings, _ = _evaluate(
            scores,
            threshold=threshold,
            policy=policy,
        )
        labels = _failure_overlap_mask(
            scores,
            DOCUMENTED_FAILURE_REPORTS,
        ).astype(int)
        raw_metrics = compute_metrics(
            labels,
            (scores["reconstruction_error"].to_numpy(dtype=float) >= threshold).astype(int),
        )
        observed_hours = _observed_hours(
            scores,
            recording_gap_break_seconds=float(
                policy["recording_gap_break_seconds"]
            ),
        )
        failure_four = warnings.loc[
            warnings["failure_id"].astype(str) == "4"
        ].iloc[0]
        rows.append({
            "model": model_name,
            "evaluation_status": (
                "retrospective exploratory; previously inspected test period"
            ),
            "threshold_source": "eligible failure-free validation p99",
            "threshold": threshold,
            "test_windows": len(scores),
            "window_precision_at_raw_threshold": raw_metrics["precision"],
            "window_recall_at_raw_threshold": raw_metrics["recall"],
            "window_f1_at_raw_threshold": raw_metrics["f1"],
            "average_precision": average_precision_score(
                labels,
                scores["reconstruction_error"].to_numpy(dtype=float),
            ),
            "window_f1_at_alarm_policy": metrics["f1"],
            "event_precision": metrics["event_precision"],
            "event_recall": metrics["event_recall"],
            "event_f1": metrics["event_f1"],
            "unmatched_alarm_events": metrics["unmatched_alarm_events"],
            "unmatched_alarm_events_per_observed_day": (
                float(metrics["unmatched_alarm_events"] * 24 / observed_hours)
                if observed_hours > 0
                else None
            ),
            "observed_hours": observed_hours,
            "alarm_state_occupancy": float(
                metrics["tp"] + metrics["fp"]
            ) / max(1, len(scores)),
            "failure_4_warning_status": failure_four["status"],
            "failure_4_notification_time": failure_four["notification_time"],
            "failure_4_lead_or_delay_minutes": failure_four[
                "signed_warning_lead_or_detection_delay_minutes"
            ],
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT_METRICS / "lstm_weighted_ablation.csv", index=False)
    summary.set_index("model")[
        [
            "window_f1_at_alarm_policy",
            "average_precision",
            "unmatched_alarm_events_per_observed_day",
        ]
    ].plot(
        kind="bar",
        subplots=True,
        layout=(1, 3),
        figsize=(14, 4),
        legend=False,
        rot=25,
    )
    plt.suptitle("Causal LSTM weighted-loss ablation (exploratory test)")
    plt.tight_layout()
    plt.savefig(OUTPUT_FIGURES / "lstm_weighted_ablation.png", dpi=180)
    plt.close()
    metadata_path = OUTPUT_METRICS / "weighted_lstm_experiment_metadata.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        weighted_row = summary.loc[
            summary["model"] == "training_error_weighted_causal_lstm"
        ].iloc[0]
        metadata["test_total_observed_hours"] = float(
            weighted_row["observed_hours"]
        )
        metadata["test_unmatched_alarm_events_per_observed_day"] = float(
            weighted_row["unmatched_alarm_events_per_observed_day"]
        )
        metadata["test_alarm_rate_denominator_convention"] = (
            "Total observed monitored hours, including documented failure intervals."
        )
        metadata_path.write_text(
            json.dumps(metadata, indent=2, default=str),
            encoding="utf-8",
        )
    return summary


def _bounded_mean_one_weights(
    feature_errors: np.ndarray,
    *,
    minimum: float = WEIGHT_MIN,
    maximum: float = WEIGHT_MAX,
) -> np.ndarray:
    errors = np.asarray(feature_errors, dtype=float)
    if errors.ndim != 1 or not np.isfinite(errors).all() or np.any(errors <= 0):
        raise ValueError("Training feature errors must be a finite positive vector.")
    if minimum <= 0 or maximum < 1 or minimum > 1:
        raise ValueError("Weight bounds must be positive and contain 1.")
    relative_errors = errors.mean() / errors
    low, high = 0.0, maximum / relative_errors.min()
    for _ in range(100):
        scale = (low + high) / 2.0
        candidate = np.clip(relative_errors * scale, minimum, maximum)
        if candidate.mean() < 1.0:
            low = scale
        else:
            high = scale
    weights = np.clip(relative_errors * ((low + high) / 2.0), minimum, maximum)
    if not np.isclose(weights.mean(), 1.0, atol=1e-8):
        raise RuntimeError("Could not normalize bounded feature weights to mean one.")
    return weights


def _score_dataset(
    model: LSTMAutoencoder,
    frame: pd.DataFrame,
    *,
    config: dict[str, object],
) -> tuple[pd.DataFrame, float]:
    dataset = WindowDataset(
        frame,
        feature_columns=list(config["feature_columns"]),
        timestamp_column="timestamp",
        window_size=int(config["window_size"]),
        stride=int(config["stride"]),
        max_gap_seconds=float(config["max_gap_seconds"]),
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=0,
    )
    scored: list[np.ndarray] = []
    started = time.perf_counter()
    model.model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(model.device)
            scored.append(model.compute_reconstruction_error(batch))
    seconds = time.perf_counter() - started
    values = np.concatenate(scored) if scored else np.empty(0, dtype=float)
    timestamps = dataset.get_window_timestamps()
    if len(timestamps) != len(values):
        raise RuntimeError("Weighted-LSTM scores do not align with eligible windows.")
    timestamps["reconstruction_error"] = values
    return timestamps, seconds


def _evaluate(
    scores: pd.DataFrame,
    *,
    threshold: float,
    policy: dict[str, object],
    score_column: str = "reconstruction_error",
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    metrics, events = _evaluate_split(
        scores,
        threshold=threshold,
        failure_windows=DOCUMENTED_FAILURE_REPORTS,
        min_anomalous_windows=int(policy["persistence_consecutive_anomalous_windows"]),
        bridge_normal_windows=int(policy["bridge_normal_windows"]),
        cooldown_minutes=float(policy["cooldown_minutes"]),
        max_start_gap_seconds=float(policy["recording_gap_break_seconds"]),
        score_column=score_column,
    )
    failure_results, unmatched = evaluate_failure_warnings(
        events,
        DOCUMENTED_FAILURE_REPORTS,
        warning_horizon_minutes=float(policy["warning_horizon_minutes"]),
    )
    return metrics, failure_results, unmatched


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Regenerate the matched ablation summary from saved scores without retraining.",
    )
    if parser.parse_args().summarize_only:
        print(_summarize_saved_ablation().to_string(index=False))
        return
    OUTPUT_METRICS.mkdir(parents=True, exist_ok=True)
    OUTPUT_FIGURES.mkdir(parents=True, exist_ok=True)
    analysis_reference_path = ANALYSIS_METRICS / "lstm_training_sensor_error_reference.csv"
    if not analysis_reference_path.is_file():
        raise FileNotFoundError(
            "Run scripts/analyze_model_explainability.py before this experiment."
        )
    reference = pd.read_csv(analysis_reference_path)
    baseline_config = json.loads(
        (BASELINE_MODEL / "config.json").read_text(encoding="utf-8")
    )
    policy = json.loads(
        (BASELINE_METRICS / "causal_alarm_policy_config.json").read_text(
            encoding="utf-8"
        )
    )
    project_config = load_config(ROOT / "configs" / "config.yaml")
    configured_policy = AlarmPolicyConfig.from_config(project_config)
    matched_policy = configured_policy.matched_comparison
    policy_pairs = (
        (
            float(matched_policy["normal_validation_percentile"]),
            float(policy["threshold_calibration"]["reference_percentile"]),
        ),
        (int(matched_policy["window_size"]), int(policy["window_size_observations"])),
        (int(matched_policy["stride"]), int(policy["stride_observations"])),
        (
            float(matched_policy["recording_gap_break_seconds"]),
            float(policy["recording_gap_break_seconds"]),
        ),
        (
            int(matched_policy["min_anomalous_windows"]),
            int(policy["persistence_consecutive_anomalous_windows"]),
        ),
        (
            int(matched_policy["bridge_normal_windows"]),
            int(policy["bridge_normal_windows"]),
        ),
        (
            float(matched_policy["cooldown_minutes"]),
            float(policy["cooldown_minutes"]),
        ),
        (
            float(configured_policy.warning_horizon_minutes),
            float(policy["warning_horizon_minutes"]),
        ),
    )
    if any(not np.isclose(configured, saved) for configured, saved in policy_pairs):
        raise ValueError("Saved causal policy differs from centralized configuration.")

    ordered_reference = reference.set_index("sensor").reindex(
        baseline_config["feature_columns"]
    )
    if ordered_reference["eligible_training_window_mean_mse"].isna().any():
        raise ValueError("Training-only sensor error reference lacks an input feature.")
    feature_errors = ordered_reference[
        "eligible_training_window_mean_mse"
    ].to_numpy(dtype=float)
    weights = _bounded_mean_one_weights(feature_errors)
    dataset_summary = pd.read_csv(BASELINE_METRICS / "causal_dataset_summary.csv")
    eligible_training_rows = dataset_summary.loc[
        (dataset_summary["run_name"] == "causal_v1")
        & (dataset_summary["split"] == "train"),
        "eligible_training_windows",
    ]
    if len(eligible_training_rows) != 1:
        raise ValueError("Expected one causal eligible-training-window summary.")
    expected_training_windows = int(eligible_training_rows.iloc[0])

    train_frame = pd.read_csv(CAUSAL_DATA / "train.csv", parse_dates=["timestamp"])
    validation_frame = pd.read_csv(
        CAUSAL_DATA / "validation.csv",
        parse_dates=["timestamp"],
    )
    test_frame = pd.read_csv(CAUSAL_DATA / "test.csv", parse_dates=["timestamp"])
    train_dataset = WindowDataset(
        train_frame,
        feature_columns=list(baseline_config["feature_columns"]),
        timestamp_column="timestamp",
        window_size=int(baseline_config["window_size"]),
        stride=int(baseline_config["stride"]),
        failure_windows=DOCUMENTED_FAILURE_REPORTS,
        max_gap_seconds=float(baseline_config["max_gap_seconds"]),
    )
    normal_validation_dataset = WindowDataset(
        validation_frame,
        feature_columns=list(baseline_config["feature_columns"]),
        timestamp_column="timestamp",
        window_size=int(baseline_config["window_size"]),
        stride=int(baseline_config["stride"]),
        failure_windows=DOCUMENTED_FAILURE_REPORTS,
        max_gap_seconds=float(baseline_config["max_gap_seconds"]),
    )
    if len(train_dataset) != expected_training_windows:
        raise ValueError("Training reference was derived from a different eligible window set.")
    if not len(normal_validation_dataset):
        raise ValueError("No failure-free validation windows remain for early stopping.")
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=int(baseline_config["batch_size"]),
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    normal_validation_loader = torch.utils.data.DataLoader(
        normal_validation_dataset,
        batch_size=int(baseline_config["batch_size"]),
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    weighted_config = dict(baseline_config)
    for key in (
        "best_epoch",
        "best_validation_loss",
        "final_training_loss",
        "training_seconds",
        "compute_resources",
    ):
        weighted_config.pop(key, None)
    weighted_config.update({
        "run_name": "causal_weighted_v1",
        "loss": "bounded_training_error_weighted_mse",
        "feature_weights": weights.tolist(),
        "feature_weight_formula": (
            "Inverse eligible-training mean squared residual per sensor, normalized "
            "to the across-sensor mean, then proportionally scaled and clipped to "
            "[0.5, 2.0] so weights have mean exactly one."
        ),
        "feature_weight_source": (
            "Original causal LSTM residuals on failure-excluded eligible training windows only."
        ),
        "feature_weight_min": WEIGHT_MIN,
        "feature_weight_max": WEIGHT_MAX,
        "checkpoint_path": str(WEIGHTED_MODEL),
        "tensorboard_logdir": None,
        "save_all_checkpoints": False,
    })
    model = LSTMAutoencoder(config=weighted_config)
    training_started = time.perf_counter()
    model.fit(
        train_loader,
        validation_sequences=normal_validation_loader,
        early_stopping=True,
    )
    training_seconds = time.perf_counter() - training_started
    model.config.update({
        "best_epoch": model.best_epoch,
        "best_validation_loss": (
            float(min(model.history["validation_loss"]))
            if model.history["validation_loss"]
            else None
        ),
        "final_training_loss": (
            float(model.history["train_loss"][-1])
            if model.history["train_loss"]
            else None
        ),
        "training_seconds": float(training_seconds),
        "compute_resources": {
            "device": str(model.device),
            "cuda_available": bool(torch.cuda.is_available()),
            "cpu_count": os.cpu_count(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
        },
        "eligible_training_windows": len(train_dataset),
        "eligible_failure_free_validation_windows": len(normal_validation_dataset),
    })
    model.save(WEIGHTED_MODEL)
    model.save_training_plot(OUTPUT_FIGURES / "weighted_lstm_training_loss.png")

    validation_scores, validation_seconds = _score_dataset(
        model,
        validation_frame,
        config=baseline_config,
    )
    test_scores, test_seconds = _score_dataset(
        model,
        test_frame,
        config=baseline_config,
    )
    validation_scores.to_csv(
        OUTPUT_METRICS / "weighted_lstm_validation_scores.csv",
        index=False,
    )
    test_scores.to_csv(
        OUTPUT_METRICS / "weighted_lstm_test_scores.csv",
        index=False,
    )
    percentile = float(policy["threshold_calibration"]["reference_percentile"])
    validation_labels = _failure_overlap_mask(
        validation_scores,
        DOCUMENTED_FAILURE_REPORTS,
    )
    failure_free_validation = validation_scores.loc[~validation_labels, "reconstruction_error"]
    threshold = float(np.percentile(failure_free_validation, percentile))
    (WEIGHTED_MODEL / "selected_threshold.json").write_text(
        json.dumps({
            "threshold": threshold,
            "percentile": percentile,
            "source": "failure-free eligible validation scores only",
            "test_scores_used": False,
        }, indent=2),
        encoding="utf-8",
    )

    validation_metrics, validation_failure_results, validation_unmatched = _evaluate(
        validation_scores,
        threshold=threshold,
        policy=policy,
    )
    test_metrics, test_failure_results, test_unmatched = _evaluate(
        test_scores,
        threshold=threshold,
        policy=policy,
    )
    validation_failure_results.to_csv(
        OUTPUT_METRICS / "weighted_lstm_validation_failure_warnings.csv",
        index=False,
    )
    test_failure_results.to_csv(
        OUTPUT_METRICS / "weighted_lstm_test_failure_warnings.csv",
        index=False,
    )
    validation_unmatched.to_csv(
        OUTPUT_METRICS / "weighted_lstm_validation_unmatched_alarms.csv",
        index=False,
    )
    test_unmatched.to_csv(
        OUTPUT_METRICS / "weighted_lstm_test_unmatched_alarms.csv",
        index=False,
    )
    test_alarm_metrics, test_events = _evaluate_split(
        test_scores,
        threshold=threshold,
        failure_windows=DOCUMENTED_FAILURE_REPORTS,
        min_anomalous_windows=int(policy["persistence_consecutive_anomalous_windows"]),
        bridge_normal_windows=int(policy["bridge_normal_windows"]),
        cooldown_minutes=float(policy["cooldown_minutes"]),
        max_start_gap_seconds=float(policy["recording_gap_break_seconds"]),
    )
    test_events.to_csv(OUTPUT_METRICS / "weighted_lstm_test_alarm_events.csv", index=False)
    labels = _failure_overlap_mask(test_scores, DOCUMENTED_FAILURE_REPORTS).astype(int)
    raw_metrics = compute_metrics(
        labels,
        (test_scores["reconstruction_error"].to_numpy(dtype=float) >= threshold).astype(int),
    )
    baseline_scores = pd.read_csv(
        BASELINE_METRICS / "lstm_test_scores.csv",
        parse_dates=["window_start", "window_end"],
    )
    if not baseline_scores[["window_start", "window_end"]].equals(
        test_scores[["window_start", "window_end"]]
    ):
        raise ValueError("Weighted and baseline LSTM test windows are not equivalent.")
    baseline_threshold = float(
        policy["threshold_calibration"]["numerical_thresholds_by_model"]["LSTM Autoencoder"]
    )
    baseline_test_metrics, baseline_failure_results, _ = _evaluate(
        baseline_scores,
        threshold=baseline_threshold,
        policy=policy,
    )
    baseline_failure_results.to_csv(
        OUTPUT_METRICS / "baseline_lstm_test_failure_warnings.csv",
        index=False,
    )
    summary_rows: list[dict[str, object]] = []
    for name, score, model_threshold, metrics, warning_results in (
        (
            "original_causal_lstm",
            baseline_scores,
            baseline_threshold,
            baseline_test_metrics,
            baseline_failure_results,
        ),
        (
            "training_error_weighted_causal_lstm",
            test_scores,
            threshold,
            test_metrics,
            test_failure_results,
        ),
    ):
        score_labels = _failure_overlap_mask(score, DOCUMENTED_FAILURE_REPORTS).astype(int)
        raw_predictions = (
            score["reconstruction_error"].to_numpy(dtype=float) >= model_threshold
        ).astype(int)
        raw_window_metrics = compute_metrics(score_labels, raw_predictions)
        observed_hours = _observed_hours(
            score,
            recording_gap_break_seconds=float(
                policy["recording_gap_break_seconds"]
            ),
        )
        warning = warning_results.loc[
            warning_results["failure_id"].astype(str) == "4"
        ].iloc[0]
        summary_rows.append({
            "model": name,
            "evaluation_status": "retrospective exploratory; previously inspected test period",
            "threshold_source": "eligible failure-free validation p99",
            "threshold": model_threshold,
            "test_windows": len(score),
            "window_precision_at_raw_threshold": raw_window_metrics["precision"],
            "window_recall_at_raw_threshold": raw_window_metrics["recall"],
            "window_f1_at_raw_threshold": raw_window_metrics["f1"],
            "window_f1_at_alarm_policy": metrics["f1"],
            "average_precision": average_precision_score(
                score_labels,
                score["reconstruction_error"].to_numpy(dtype=float),
            ),
            "event_precision": metrics["event_precision"],
            "event_recall": metrics["event_recall"],
            "event_f1": metrics["event_f1"],
            "unmatched_alarm_events": metrics["unmatched_alarm_events"],
            "unmatched_alarm_events_per_observed_day": (
                float(metrics["unmatched_alarm_events"] * 24.0 / observed_hours)
                if observed_hours > 0
                else None
            ),
            "observed_hours": observed_hours,
            "alarm_state_occupancy": float(
                metrics["tp"] + metrics["fp"]
            ) / max(1, len(score)),
            "failure_4_warning_status": warning["status"],
            "failure_4_notification_time": warning["notification_time"],
            "failure_4_lead_or_delay_minutes": warning[
                "signed_warning_lead_or_detection_delay_minutes"
            ],
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT_METRICS / "lstm_weighted_ablation.csv", index=False)
    columns = [
        "window_f1_at_alarm_policy",
        "average_precision",
        "unmatched_alarm_events_per_observed_day",
    ]
    summary.set_index("model")[columns].plot(
        kind="bar",
        subplots=True,
        layout=(1, 3),
        figsize=(14, 4),
        legend=False,
        rot=25,
    )
    plt.suptitle("Causal LSTM weighted-loss ablation (exploratory test)")
    plt.tight_layout()
    plt.savefig(OUTPUT_FIGURES / "lstm_weighted_ablation.png", dpi=180)
    plt.close()

    experiment_metadata = {
        "experiment_version": "lstm_weighted_causal_v1",
        "baseline_model": str(BASELINE_MODEL.relative_to(ROOT)),
        "weighted_model": str(WEIGHTED_MODEL.relative_to(ROOT)),
        "data": str(CAUSAL_DATA.relative_to(ROOT)),
        "features_in_original_order": baseline_config["feature_columns"],
        "weighting": {
            "formula": weighted_config["feature_weight_formula"],
            "source": weighted_config["feature_weight_source"],
            "min": WEIGHT_MIN,
            "max": WEIGHT_MAX,
            "mean": float(weights.mean()),
            "per_feature": dict(zip(baseline_config["feature_columns"], weights.tolist())),
            "test_data_used": False,
            "validation_data_used_for_weight_derivation": False,
        },
        "training": {
            "seconds": training_seconds,
            "best_epoch": model.best_epoch,
            "best_validation_loss": model.config["best_validation_loss"],
            "device": str(model.device),
            "resources": model.config["compute_resources"],
            "eligible_training_windows": len(train_dataset),
            "early_stopping_validation_windows": len(normal_validation_dataset),
        },
        "inference_seconds": {
            "validation": validation_seconds,
            "test": test_seconds,
        },
        "threshold": {
            "percentile": percentile,
            "value": threshold,
            "source": "failure-free validation scores",
            "test_scores_used": False,
        },
        "matched_policy": policy,
        "test_period_status": "retrospective exploratory; prior inspection disqualifies independent holdout claims",
        "test_raw_threshold_metrics": raw_metrics,
        "test_matched_alarm_metrics": test_alarm_metrics,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "unmatched_alarm_caveat": (
            "Unmatched alarms are not confirmed false alarms; labels are documented event intervals."
        ),
        "comparison_is_controlled": (
            "Same causal splits, feature order, window parameters, architecture, seed, optimizer, "
            "batch size, patience, validation calibration percentile, and alarm policy; loss differs."
        ),
    }
    (OUTPUT_METRICS / "weighted_lstm_experiment_metadata.json").write_text(
        json.dumps(experiment_metadata, indent=2, default=str),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print(f"Training seconds: {training_seconds:.2f}")
    print(f"Validation/test inference seconds: {validation_seconds:.2f}/{test_seconds:.2f}")


if __name__ == "__main__":
    main()
