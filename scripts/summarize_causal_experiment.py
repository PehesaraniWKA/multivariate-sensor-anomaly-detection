#!/usr/bin/env python3
"""Summarize executed causal and retrospective experiments and make figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for import_root in (ROOT, ROOT / "src"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from data.experiment_paths import resolve_experiment_paths
from data.loader import load_config
from data.understanding import DOCUMENTED_FAILURE_REPORTS
from data.window_dataset import filter_failure_windows, valid_window_start_indices
from evaluation.event_detection import evaluate_failure_warnings
from evaluation.metrics import compute_metrics, compute_pr_auc
from scripts.evaluate_lstm_alarm_policies import (
    _evaluate_split,
    _failure_overlap_mask,
)


MODEL_SPECS = {
    "Isolation Forest": {
        "slug": "isolation_forest",
        "score_prefix": "isolation_forest",
        "score_column": "anomaly_score",
        "calibration_file": "isolation_forest_threshold_calibration.csv",
        "artifact_prefix": "isolation_forest",
    },
    "Temporal Isolation Forest": {
        "slug": "temporal_isolation_forest",
        "score_prefix": "temporal_isolation_forest",
        "score_column": "anomaly_score",
        "calibration_file": None,
        "artifact_prefix": "temporal_isolation_forest",
    },
    "LSTM Autoencoder": {
        "slug": "lstm_autoencoder",
        "score_prefix": "lstm",
        "score_column": "reconstruction_error",
        "calibration_file": "lstm_threshold_calibration.csv",
        "artifact_prefix": "lstm_autoencoder",
    },
}

SPLITS = ("validation", "test")
METRICS = (
    "window_precision",
    "window_recall",
    "window_f1",
    "pr_auc",
    "event_precision",
    "event_recall",
    "event_f1",
    "unmatched_alarm_events",
    "unmatched_alarm_events_per_observed_day",
    "alarm_state_occupancy",
    "observed_normal_hours",
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _score_path(metrics_dir: Path, model: str, split: str) -> Path:
    spec = MODEL_SPECS[model]
    return metrics_dir / f"{spec['score_prefix']}_{split}_scores.csv"


def _load_scores(metrics_dir: Path, model: str, split: str) -> pd.DataFrame:
    path = _score_path(metrics_dir, model, split)
    if not path.is_file():
        raise FileNotFoundError(f"Missing executed score artifact: {path}")
    scores = pd.read_csv(
        path,
        parse_dates=["window_start", "window_end"],
    )
    score_column = MODEL_SPECS[model]["score_column"]
    required = {"window_start", "window_end", score_column}
    if not required.issubset(scores.columns):
        raise ValueError(f"{path} lacks score columns: {sorted(required - set(scores))}")
    if scores.empty or scores[["window_start", "window_end", score_column]].isna().any().any():
        raise ValueError(f"{path} is empty or contains missing scores/timestamps")
    if not scores["window_start"].is_monotonic_increasing:
        raise ValueError(f"{path} is not time-sorted")
    return scores


def _load_threshold(
    metrics_dir: Path,
    model_dir: Path,
    model: str,
    percentile: float,
) -> float:
    if model == "Temporal Isolation Forest":
        threshold = float(_read_json(model_dir / "selected_policy.json")["threshold"])
    else:
        calibration = pd.read_csv(
            metrics_dir / MODEL_SPECS[model]["calibration_file"]
        )
        selected = calibration.loc[
            calibration["normal_validation_percentile"].astype(float)
            == float(percentile),
            "threshold",
        ]
        if len(selected) != 1:
            raise ValueError(
                f"Expected one p{percentile:g} threshold for {model}; found {len(selected)}"
            )
        threshold = float(selected.iloc[0])
    return threshold


def _timestamp_keys(scores: pd.DataFrame) -> set[tuple[pd.Timestamp, pd.Timestamp]]:
    return set(zip(scores["window_start"], scores["window_end"]))


def _select_keys(
    scores: pd.DataFrame,
    keys: set[tuple[pd.Timestamp, pd.Timestamp]],
) -> pd.DataFrame:
    selected = scores.loc[
        pd.MultiIndex.from_frame(scores[["window_start", "window_end"]]).isin(keys)
    ].copy()
    return selected.reset_index(drop=True)


def _observed_hours(
    scores: pd.DataFrame,
    *,
    recording_gap_break_seconds: float,
) -> float:
    starts = pd.to_datetime(scores["window_start"])
    differences = starts.diff().dt.total_seconds().to_numpy()
    valid = differences[1:][
        (differences[1:] > 0)
        & (differences[1:] <= recording_gap_break_seconds)
    ]
    segment_count = 1 + int(
        np.sum(differences[1:] > recording_gap_break_seconds)
    )
    cadence_seconds = (
        float(np.median(valid)) if len(valid) else recording_gap_break_seconds
    )
    return float((valid.sum() + segment_count * cadence_seconds) / 3600.0)


def _evaluate(
    scores: pd.DataFrame,
    *,
    threshold: float,
    score_column: str,
    policy: dict[str, float | int],
    failure_windows: list[dict[str, str]],
) -> tuple[dict[str, Any], pd.DataFrame]:
    labels = _failure_overlap_mask(scores, failure_windows).astype(int)
    raw_predictions = (
        scores[score_column].to_numpy(dtype=float) >= threshold
    ).astype(int)
    raw_metrics = compute_metrics(labels, raw_predictions)
    alarm_metrics, events = _evaluate_split(
        scores,
        threshold=threshold,
        failure_windows=failure_windows,
        min_anomalous_windows=int(policy["min_anomalous_windows"]),
        bridge_normal_windows=int(policy["bridge_normal_windows"]),
        cooldown_minutes=float(policy["cooldown_minutes"]),
        max_start_gap_seconds=float(policy["recording_gap_break_seconds"]),
        score_column=score_column,
    )
    observed_hours = _observed_hours(
        scores,
        recording_gap_break_seconds=float(policy["recording_gap_break_seconds"]),
    )
    unmatched = int(alarm_metrics["unmatched_alarm_events"])
    result = {
        **alarm_metrics,
        "window_precision": raw_metrics["precision"],
        "window_recall": raw_metrics["recall"],
        "window_f1": raw_metrics["f1"],
        "pr_auc": compute_pr_auc(labels, scores[score_column].to_numpy(dtype=float)),
        "unmatched_alarm_events_per_observed_day": (
            float(unmatched * 24.0 / observed_hours)
            if observed_hours > 0
            else None
        ),
        "alarm_state_occupancy": float(
            (alarm_metrics["tp"] + alarm_metrics["fp"]) / len(scores)
        ),
        "observed_hours": observed_hours,
        "eligible_windows": int(len(scores)),
    }
    return result, events


def _load_runtime(root: Path, run_name: str, model: str) -> dict[str, Any]:
    spec = MODEL_SPECS[model]
    model_dir = root / "models" / f"{spec['artifact_prefix']}_{run_name}"
    if model == "LSTM Autoencoder":
        model_config = _read_json(model_dir / "config.json")
        evaluation_path = root / "results" / "metrics" / run_name / "lstm_evaluation_metrics.json"
        evaluation = _read_json(evaluation_path) if evaluation_path.exists() else {}
        return {
            "training_seconds": model_config.get("training_seconds"),
            "validation_inference_seconds": evaluation.get("validation_scoring_seconds"),
            "test_inference_seconds": evaluation.get("test_scoring_seconds"),
            "compute_resources": model_config.get("compute_resources"),
            "model_configuration": model_config,
        }
    if model == "Isolation Forest":
        metadata_path = model_dir / "experiment_metadata.json"
        if not metadata_path.exists():
            return {}
        metadata = _read_json(metadata_path)
        return {
            "training_seconds": metadata.get("fit_seconds"),
            "validation_inference_seconds": metadata.get("validation_scoring_seconds"),
            "test_inference_seconds": metadata.get("test_scoring_seconds"),
            "compute_resources": metadata.get("compute_resources"),
            "model_configuration": _read_json(model_dir / "config.json"),
        }

    registry = _read_json(model_dir / "experiment_registry.json")
    return {
        "training_seconds": sum(
            float(registry.get(key) or 0.0)
            for key in (
                "training_feature_extraction_seconds",
                "scaler_fit_seconds",
                "fit_seconds",
            )
        ),
        "validation_inference_seconds": registry.get("validation_inference_seconds"),
        "test_inference_seconds": registry.get("test_inference_seconds"),
        "compute_resources": registry.get("compute_resources"),
        "model_configuration": {
            "window_size": registry.get("window_size"),
            "stride": registry.get("stride"),
            "max_gap_seconds": registry.get("max_gap_seconds"),
            "temporal_feature_count": registry.get("temporal_feature_count"),
            "isolation_forest": registry.get("model_config"),
        },
    }


def _dataset_summary(
    root: Path,
    run_name: str,
    baseline_run_name: str,
    policy: dict[str, float | int],
    max_gap_seconds: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    causal_run = _read_json(
        root / "results" / "metrics" / run_name / "preprocessing_summary.json"
    )
    retrospective_run = _read_json(
        root / "results" / "metrics" / baseline_run_name / "preprocessing_summary.json"
    )
    causal_raw_stats = causal_run.get("causal_statistics", {})
    for mode, name, summary in (
        ("causal", run_name, causal_run),
        ("retrospective", baseline_run_name, retrospective_run),
    ):
        processed_dir = resolve_experiment_paths(
            root,
            name,
            baseline_processed_dir="data/processed",
        ).processed_dir
        for split in ("train", "validation", "test"):
            frame = pd.read_csv(
                processed_dir / f"{split}.csv",
                parse_dates=["timestamp"],
            )
            timestamps = pd.to_datetime(frame["timestamp"])
            gap_seconds = timestamps.diff().dt.total_seconds().dropna()
            score_starts = valid_window_start_indices(
                frame,
                timestamp_column="timestamp",
                window_size=int(policy["window_size"]),
                stride=int(policy["stride"]),
                max_gap_seconds=max_gap_seconds,
            )
            train_starts = (
                valid_window_start_indices(
                    frame,
                    timestamp_column="timestamp",
                    window_size=int(policy["window_size"]),
                    stride=int(policy["stride"]),
                    max_gap_seconds=max_gap_seconds,
                    failure_windows=DOCUMENTED_FAILURE_REPORTS,
                )
                if split == "train"
                else None
            )
            candidate_windows = max(
                0,
                (len(frame) - int(policy["window_size"]))
                // int(policy["stride"])
                + 1,
            )
            total_span_seconds = (
                (timestamps.iloc[-1] - timestamps.iloc[0]).total_seconds()
                if len(timestamps) > 1
                else 0.0
            )
            interval_coverage = (
                float(gap_seconds.loc[gap_seconds <= max_gap_seconds].sum()
                      / total_span_seconds)
                if total_span_seconds > 0
                else None
            )
            raw_rows = int(summary["raw_split_sizes"][split])
            fail_excluded = (
                len(frame)
                - len(filter_failure_windows(
                    frame,
                    timestamp_column="timestamp",
                    failure_windows=DOCUMENTED_FAILURE_REPORTS,
                ))
                if split == "train"
                else 0
            )
            causal_stats = summary.get("causal_statistics", {}).get(split, {})
            raw_stats = causal_raw_stats.get(split, {})
            scaler_parameters = (
                summary.get("preprocessing", {}).get("scaler_parameters", {})
            )
            rows.append({
                "preprocessing_mode": mode,
                "run_name": name,
                "split": split,
                "original_raw_observations": raw_rows,
                "processed_observations": int(len(frame)),
                "date_start": str(timestamps.min()),
                "date_end": str(timestamps.max()),
                "raw_missing_cells": int(
                    sum(summary.get("missing_values", {}).values())
                ),
                "missing_expected_observations_within_recordings": (
                    raw_stats.get(
                        "missing_expected_observations_within_recordings"
                    )
                ),
                "recording_gaps_over_threshold": int(
                    (gap_seconds > max_gap_seconds).sum()
                ),
                "forward_carried_grid_rows": causal_stats.get(
                    "forward_carried_grid_rows"
                ),
                "training_observations_excluded": int(fail_excluded),
                "eligible_training_windows": (
                    int(len(train_starts)) if train_starts is not None else None
                ),
                "eligible_score_windows": int(len(score_starts)),
                "candidate_windows": int(candidate_windows),
                "eligible_window_coverage": (
                    float(len(score_starts) / candidate_windows)
                    if candidate_windows
                    else 0.0
                ),
                "observed_interval_coverage": interval_coverage,
                "scaler_parameters_json": json.dumps(
                    scaler_parameters,
                    sort_keys=True,
                ),
                "retrospective_imputation_provenance_available": (
                    mode == "causal"
                ),
            })
    return pd.DataFrame(rows)


def _reconcile_causal_metadata(
    root: Path,
    run_name: str,
    dataset_summary: pd.DataFrame,
) -> None:
    metrics_dir = root / "results" / "metrics" / run_name
    metadata_path = metrics_dir / "causal_preprocessing_metadata.json"
    summary_path = metrics_dir / "preprocessing_summary.json"
    model_config_path = root / "models" / f"lstm_autoencoder_{run_name}" / "config.json"
    metadata = _read_json(metadata_path)
    summary = _read_json(summary_path)
    preprocessing = summary["preprocessing"]
    configured_strategy = preprocessing.get(
        "configured_missing_value_strategy",
        preprocessing.get("missing_value_strategy", "interpolate"),
    )
    preprocessing["configured_missing_value_strategy"] = configured_strategy
    preprocessing["missing_value_strategy"] = (
        "forward_fill_within_recording_segment"
        if configured_strategy != "error"
        else "error"
    )

    causal_rows = dataset_summary.loc[
        (dataset_summary["preprocessing_mode"] == "causal")
    ].set_index("split")
    split_statistics = metadata["split_statistics"]
    for split in ("train", "validation", "test"):
        row = causal_rows.loc[split]
        stats = split_statistics[split]
        stats["training_observations_excluded_for_documented_failures"] = int(
            row["training_observations_excluded"]
        )
        stats["eligible_windows"] = int(
            row["eligible_training_windows"]
            if split == "train"
            else row["eligible_score_windows"]
        )
        stats["eligible_score_windows"] = int(row["eligible_score_windows"])
        stats["candidate_windows"] = int(row["candidate_windows"])
        stats["eligible_window_coverage"] = float(
            row["eligible_window_coverage"]
        )
        stats["observed_interval_coverage"] = row[
            "observed_interval_coverage"
        ]
        if split == "train":
            stats["eligible_training_windows"] = int(
                row["eligible_training_windows"]
            )
            stats["eligible_training_window_coverage"] = float(
                row["eligible_training_windows"] / row["candidate_windows"]
            )

    summary["causal_statistics"] = split_statistics
    summary["preprocessing"] = preprocessing
    metadata["split_statistics"] = split_statistics
    metadata["scaling"] = preprocessing
    metadata["window_policy"] = summary["matched_window_policy"]
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if model_config_path.exists():
        model_config = _read_json(model_config_path)
        model_config["preprocessing_settings"] = preprocessing
        model_config_path.write_text(
            json.dumps(model_config, indent=2),
            encoding="utf-8",
        )


def _draw_figures(
    output_dir: Path,
    comparison: pd.DataFrame,
    alarm_events: pd.DataFrame,
    dataset_summary: pd.DataFrame,
    causal_scores: dict[tuple[str, str], pd.DataFrame],
    retrospective_scores: dict[tuple[str, str], pd.DataFrame],
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures: list[Path] = []

    test_common = comparison.loc[
        (comparison["split"] == "test")
        & (comparison["evaluation_scope"] == "common_timestamps")
    ]
    models = list(MODEL_SPECS)
    metric_names = ["window_f1", "event_f1", "event_recall"]
    x = np.arange(len(models))
    width = 0.36
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for axis, metric in zip(axes, metric_names):
        causal_values = [
            float(test_common.loc[test_common["model"] == model, f"causal_{metric}"].iloc[0])
            for model in models
        ]
        retrospective_values = [
            float(test_common.loc[
                test_common["model"] == model,
                f"retrospective_{metric}",
            ].iloc[0])
            for model in models
        ]
        axis.bar(x - width / 2, retrospective_values, width, label="Retrospective")
        axis.bar(x + width / 2, causal_values, width, label="Causal")
        axis.set_title(metric.replace("_", " ").title())
        axis.set_xticks(x, ["IF", "Temporal IF", "LSTM"], rotation=15)
        axis.set_ylim(0, 1)
        axis.grid(axis="y", alpha=0.25)
    axes[0].legend()
    fig.suptitle("Causal vs retrospective test performance (common timestamps)")
    path = output_dir / "causal_vs_retrospective_performance.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    figures.append(path)

    fig, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    causal_burden = [
        float(test_common.loc[test_common["model"] == model,
                              "causal_unmatched_alarm_events_per_observed_day"].iloc[0])
        for model in models
    ]
    retrospective_burden = [
        float(test_common.loc[test_common["model"] == model,
                              "retrospective_unmatched_alarm_events_per_observed_day"].iloc[0])
        for model in models
    ]
    axis.bar(x - width / 2, retrospective_burden, width, label="Retrospective")
    axis.bar(x + width / 2, causal_burden, width, label="Causal")
    axis.set_xticks(x, ["IF", "Temporal IF", "LSTM"])
    axis.set_ylabel("Unmatched alarms per observed day")
    axis.set_title("Alarm burden (unmatched is not a confirmed false alarm)")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    path = output_dir / "alarm_burden_comparison.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    figures.append(path)

    modes = ("retrospective", "causal")
    mode_labels = {"retrospective": "retro", "causal": "causal"}
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), constrained_layout=True)
    for axis, split, failure_id in (
        (axes[0], "validation", "3"),
        (axes[1], "test", "4"),
    ):
        failure = next(
            item for item in DOCUMENTED_FAILURE_REPORTS
            if item["id"] == failure_id
        )
        start = pd.Timestamp(failure["start"])
        end = pd.Timestamp(failure["end"])
        axis.axvspan(start, end, color="tomato", alpha=0.2, label="Documented failure")
        tick_positions: list[int] = []
        tick_labels: list[str] = []
        for model_index, model in enumerate(models):
            for mode_index, mode in enumerate(modes):
                position = model_index * len(modes) + mode_index
                tick_positions.append(position)
                tick_labels.append(
                    f"{model} ({mode_labels[mode]})"
                )
                events = alarm_events.loc[
                    (alarm_events["model"] == model)
                    & (alarm_events["split"] == split)
                    & (alarm_events["preprocessing_mode"] == mode)
                    & alarm_events["notification_issued"].astype(bool)
                ]
                notification_times = pd.to_datetime(events["notification_time"])
                relevant = notification_times.between(
                    start - pd.Timedelta(6, unit="h"),
                    end + pd.Timedelta(6, unit="h"),
                )
                axis.scatter(
                    notification_times.loc[relevant],
                    [position] * int(relevant.sum()),
                    marker="|",
                    s=180,
                    zorder=3,
                    label=mode.title() if model_index == 0 else None,
                )
        axis.set_yticks(tick_positions, tick_labels)
        axis.set_title(f"{split.title()} failure #{failure_id}: simulated notification times")
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
        axis.grid(axis="x", alpha=0.25)
        axis.legend(loc="upper left")
    path = output_dir / "failure_event_notification_timelines.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    figures.append(path)

    fig, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    for mode, score_dict, color in (
        ("Retrospective", retrospective_scores, "tab:blue"),
        ("Causal", causal_scores, "tab:orange"),
    ):
        scores = score_dict[("LSTM Autoencoder", "test")]["reconstruction_error"]
        axis.hist(scores, bins=80, density=True, histtype="step", linewidth=1.5,
                  label=mode, color=color)
    axis.set_yscale("log")
    axis.set_xlabel("LSTM reconstruction error")
    axis.set_ylabel("Density (log scale)")
    axis.set_title("Test reconstruction-error distributions (exploratory period)")
    axis.legend()
    path = output_dir / "lstm_reconstruction_error_distributions.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    figures.append(path)

    fig, axes = plt.subplots(3, 1, figsize=(9, 10), constrained_layout=True)
    for axis, model in zip(axes, models):
        score_column = MODEL_SPECS[model]["score_column"]
        for mode, score_dict, color in (
            ("Retrospective", retrospective_scores, "tab:blue"),
            ("Causal", causal_scores, "tab:orange"),
        ):
            scores = score_dict[(model, "test")][score_column]
            axis.hist(scores, bins=80, density=True, histtype="step", linewidth=1.4,
                      label=mode, color=color)
        axis.set_yscale("log")
        axis.set_title(model)
        axis.legend()
    fig.suptitle("Test anomaly-score distributions (exploratory period)")
    path = output_dir / "anomaly_score_distributions.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    figures.append(path)

    coverage = dataset_summary.loc[
        dataset_summary["split"].isin(["validation", "test"])
    ]
    coverage_pivot = coverage.pivot(
        index="split",
        columns="preprocessing_mode",
        values="eligible_window_coverage",
    ).reindex(["validation", "test"])
    fig, axis = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    coverage_pivot.plot(kind="bar", ax=axis)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Eligible score windows / candidate windows")
    axis.set_title("Monitoring-window coverage")
    axis.grid(axis="y", alpha=0.25)
    path = output_dir / "monitoring_coverage.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    figures.append(path)
    return figures


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build provenance-aware comparisons from executed model artifacts."
    )
    parser.add_argument("--run-name", default="causal_v1")
    parser.add_argument("--retrospective-run-name", default="mixed_scaling")
    args = parser.parse_args()

    config = load_config(ROOT / "configs" / "config.yaml")
    alarm = config["alarm_policy"]
    policy = dict(alarm["matched_comparison"])
    percentile = float(policy["normal_validation_percentile"])
    warning_horizon = float(alarm["warning_horizon_minutes"])
    max_gap_seconds = float(
        (config.get("preprocessing") or {}).get(
            "max_contiguous_gap_seconds",
            60,
        )
    )
    causal_paths = resolve_experiment_paths(
        ROOT,
        args.run_name,
        baseline_processed_dir=config.get("data", {}).get(
            "processed_dir",
            "data/processed",
        ),
    )
    baseline_paths = resolve_experiment_paths(
        ROOT,
        args.retrospective_run_name,
        baseline_processed_dir=config.get("data", {}).get(
            "processed_dir",
            "data/processed",
        ),
    )
    if _read_json(causal_paths.metrics_dir / "preprocessing_summary.json")[
        "preprocessing"
    ]["mode"] != "causal":
        raise ValueError("The requested run is not marked as causal preprocessing.")

    thresholds: dict[str, dict[str, float]] = {}
    score_cache: dict[tuple[str, str, str], pd.DataFrame] = {}
    for model, spec in MODEL_SPECS.items():
        model_dir = ROOT / "models" / f"{spec['artifact_prefix']}_{args.run_name}"
        thresholds[model] = {
            "causal": _load_threshold(
                causal_paths.metrics_dir,
                model_dir,
                model,
                percentile,
            )
        }
        retro_model_dir = (
            ROOT / "models" / f"{spec['artifact_prefix']}_{args.retrospective_run_name}"
        )
        thresholds[model]["retrospective"] = _load_threshold(
            baseline_paths.metrics_dir,
            retro_model_dir,
            model,
            percentile,
        )
        for mode, metrics_dir in (
            ("causal", causal_paths.metrics_dir),
            ("retrospective", baseline_paths.metrics_dir),
        ):
            for split in SPLITS:
                score_cache[(mode, model, split)] = _load_scores(
                    metrics_dir,
                    model,
                    split,
                )
        for mode in ("causal", "retrospective"):
            validation = score_cache[(mode, model, "validation")]
            mask = _failure_overlap_mask(
                validation,
                DOCUMENTED_FAILURE_REPORTS,
            )
            normal_scores = validation.loc[
                ~mask,
                spec["score_column"],
            ].to_numpy(dtype=float)
            expected = float(np.percentile(normal_scores, percentile))
            if not np.isclose(expected, thresholds[model][mode], rtol=1e-10, atol=1e-12):
                raise ValueError(
                    f"{mode} {model} threshold is not the failure-free validation "
                    f"p{percentile:g} threshold"
                )

    causal_metric_rows: list[dict[str, Any]] = []
    retrospective_metric_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    alarm_event_frames: list[pd.DataFrame] = []
    timeline_event_frames: list[pd.DataFrame] = []
    common_counts_by_split: dict[str, int] = {}
    for split in SPLITS:
        causal_sets = {
            model: _timestamp_keys(score_cache[("causal", model, split)])
            for model in MODEL_SPECS
        }
        retrospective_sets = {
            model: _timestamp_keys(score_cache[("retrospective", model, split)])
            for model in MODEL_SPECS
        }
        common_causal = set.intersection(*causal_sets.values())
        common_retro = set.intersection(*retrospective_sets.values())
        common_counts_by_split[split] = len(common_causal)
        for model in MODEL_SPECS:
            model_dir = ROOT / "models" / f"{MODEL_SPECS[model]['artifact_prefix']}_{args.run_name}"
            runtime = _load_runtime(ROOT, args.run_name, model)
            for mode, destination, common in (
                ("causal", causal_metric_rows, common_causal),
                ("retrospective", retrospective_metric_rows, common_retro),
            ):
                frame = score_cache[(mode, model, split)]
                scopes = (
                    ("full_coverage", frame),
                    ("common_timestamps", _select_keys(frame, common)),
                )
                for scope_name, scoped_frame in scopes:
                    metric, events = _evaluate(
                        scoped_frame,
                        threshold=thresholds[model][mode],
                        score_column=MODEL_SPECS[model]["score_column"],
                        policy=policy,
                        failure_windows=DOCUMENTED_FAILURE_REPORTS,
                    )
                    row = {
                        "model": model,
                        "split": split,
                        "evaluation_scope": scope_name,
                        "preprocessing_mode": mode,
                        "threshold": thresholds[model][mode],
                        "threshold_percentile": percentile,
                        "window_size": int(policy["window_size"]),
                        "stride": int(policy["stride"]),
                        "recording_gap_break_seconds":
                            float(policy["recording_gap_break_seconds"]),
                        "min_anomalous_windows":
                            int(policy["min_anomalous_windows"]),
                        "bridge_normal_windows":
                            int(policy["bridge_normal_windows"]),
                        "cooldown_minutes": float(policy["cooldown_minutes"]),
                        "warning_horizon_minutes": warning_horizon,
                        "test_evaluation_status": (
                            "retrospective_exploratory"
                            if split == "test"
                            else "validation"
                        ),
                        "training_seconds": runtime.get("training_seconds"),
                        "inference_seconds": runtime.get(
                            f"{split}_inference_seconds"
                        ),
                        "compute_resources_json": json.dumps(
                            runtime.get("compute_resources"),
                            sort_keys=True,
                        ),
                        "model_configuration_json": json.dumps(
                            runtime.get("model_configuration"),
                            sort_keys=True,
                            default=str,
                        ),
                        **{name: metric.get(name) for name in METRICS},
                        "eligible_windows": metric["eligible_windows"],
                        "common_timestamp_count": len(common),
                    }
                    destination.append(row)
                    if scope_name == "full_coverage":
                        events = events.copy()
                        events.insert(0, "preprocessing_mode", mode)
                        events.insert(1, "model", model)
                        events.insert(2, "split", split)
                        events.insert(3, "threshold", thresholds[model][mode])
                        timeline_event_frames.append(events)
                        if mode == "causal":
                            alarm_event_frames.append(events)

                        observed = [
                            failure for failure in DOCUMENTED_FAILURE_REPORTS
                            if (
                                pd.Timestamp(failure["start"])
                                <= pd.to_datetime(scoped_frame["window_end"]).max()
                                and pd.Timestamp(failure["end"])
                                >= pd.to_datetime(scoped_frame["window_start"]).min()
                            )
                        ]
                        warning_results, unmatched = evaluate_failure_warnings(
                            events,
                            observed,
                            warning_horizon_minutes=warning_horizon,
                        )
                        if not warning_results.empty:
                            warning_results.insert(0, "split", split)
                            warning_results.insert(0, "model", model)
                            warning_results.insert(0, "preprocessing_mode", mode)
                            failure_rows.extend(warning_results.to_dict("records"))
                        if not unmatched.empty:
                            for _, event in unmatched.iterrows():
                                failure_rows.append({
                                    "model": model,
                                    "preprocessing_mode": mode,
                                    "split": split,
                                    "failure_id": None,
                                    "status": "unmatched_to_documented_failure",
                                    "notification_time": event.get("notification_time"),
                                    "event_id": event.get("event_id"),
                                    "signed_warning_lead_or_detection_delay_minutes":
                                        None,
                                })

    causal_comparison = pd.DataFrame(causal_metric_rows)
    retrospective_comparison = pd.DataFrame(retrospective_metric_rows)
    comparison_rows: list[dict[str, Any]] = []
    for model in MODEL_SPECS:
        for split in SPLITS:
            for scope in ("full_coverage", "common_timestamps"):
                causal_frame = score_cache[("causal", model, split)]
                retrospective_frame = score_cache[("retrospective", model, split)]
                if scope == "full_coverage":
                    causal_scoped = causal_frame
                    retrospective_scoped = retrospective_frame
                    common_count = None
                else:
                    common_pair = (
                        _timestamp_keys(causal_frame)
                        & _timestamp_keys(retrospective_frame)
                    )
                    common_count = len(common_pair)
                    if not common_pair:
                        raise ValueError(
                            f"No shared {split} timestamps for {model}."
                        )
                    causal_scoped = _select_keys(causal_frame, common_pair)
                    retrospective_scoped = _select_keys(
                        retrospective_frame,
                        common_pair,
                    )
                causal_metrics, _ = _evaluate(
                    causal_scoped,
                    threshold=thresholds[model]["causal"],
                    score_column=MODEL_SPECS[model]["score_column"],
                    policy=policy,
                    failure_windows=DOCUMENTED_FAILURE_REPORTS,
                )
                retrospective_metrics, _ = _evaluate(
                    retrospective_scoped,
                    threshold=thresholds[model]["retrospective"],
                    score_column=MODEL_SPECS[model]["score_column"],
                    policy=policy,
                    failure_windows=DOCUMENTED_FAILURE_REPORTS,
                )
                comparison_rows.append({
                    "model": model,
                    "split": split,
                    "evaluation_scope": scope,
                    "causal_windows": int(causal_metrics["eligible_windows"]),
                    "retrospective_windows": int(
                        retrospective_metrics["eligible_windows"]
                    ),
                    "common_timestamp_count": (
                        int(common_count) if common_count is not None else None
                    ),
                    **{
                        f"causal_{metric}": causal_metrics[metric]
                        for metric in METRICS
                    },
                    **{
                        f"retrospective_{metric}": retrospective_metrics[metric]
                        for metric in METRICS
                    },
                    **{
                        f"change_{metric}": (
                            causal_metrics[metric] - retrospective_metrics[metric]
                            if pd.notna(causal_metrics[metric])
                            and pd.notna(retrospective_metrics[metric])
                            else None
                        )
                        for metric in METRICS
                    },
                    "test_evaluation_status": (
                        "retrospective_exploratory"
                        if split == "test"
                        else "validation"
                    ),
                })

    output_metrics = causal_paths.metrics_dir
    figures_dir = ROOT / "results" / "figures" / args.run_name
    dataset_summary = _dataset_summary(
        ROOT,
        args.run_name,
        args.retrospective_run_name,
        policy,
        max_gap_seconds,
    )
    _reconcile_causal_metadata(
        ROOT,
        args.run_name,
        dataset_summary,
    )
    dataset_summary.to_csv(
        output_metrics / "causal_dataset_summary.csv",
        index=False,
    )
    causal_comparison.to_csv(
        output_metrics / "causal_model_comparison.csv",
        index=False,
    )
    pd.DataFrame(comparison_rows).to_csv(
        output_metrics / "causal_vs_retrospective_comparison.csv",
        index=False,
    )
    failure_analysis = pd.DataFrame(failure_rows)
    failure_analysis.to_csv(
        output_metrics / "causal_failure_event_analysis.csv",
        index=False,
    )
    alarm_events = pd.concat(alarm_event_frames, ignore_index=True)
    timeline_events = pd.concat(timeline_event_frames, ignore_index=True)
    alarm_events.to_csv(
        output_metrics / "causal_alarm_events.csv",
        index=False,
    )
    alarm_policy = {
        "threshold_calibration": {
            "method": "percentile",
            "reference_percentile": percentile,
            "calibration_source": (
                "eligible validation window scores outside documented failure intervals"
            ),
            "test_scores_used_for_calibration": False,
            "numerical_thresholds_by_model": {
                model: thresholds[model]["causal"] for model in MODEL_SPECS
            },
        },
        "window_size_observations": int(policy["window_size"]),
        "stride_observations": int(policy["stride"]),
        "recording_gap_break_seconds": float(
            policy["recording_gap_break_seconds"]
        ),
        "persistence_consecutive_anomalous_windows": int(
            policy["min_anomalous_windows"]
        ),
        "bridge_normal_windows": int(policy["bridge_normal_windows"]),
        "cooldown_minutes": float(policy["cooldown_minutes"]),
        "warning_horizon_minutes": warning_horizon,
        "event_matching": "alarm interval overlap for event metrics",
        "notification_timestamp": (
            "simulated at the window_end/data-availability timestamp of the "
            "persistence-confirming window; computational and transport latency excluded"
        ),
        "notification_not_backdated": True,
        "test_selection_status": "test used only for retrospective exploratory reporting",
    }
    (output_metrics / "causal_alarm_policy_config.json").write_text(
        json.dumps(alarm_policy, indent=2),
        encoding="utf-8",
    )

    causal_scores = {
        (model, split): score_cache[("causal", model, split)]
        for model in MODEL_SPECS
        for split in SPLITS
    }
    retrospective_scores = {
        (model, split): score_cache[("retrospective", model, split)]
        for model in MODEL_SPECS
        for split in SPLITS
    }
    figures = _draw_figures(
        figures_dir,
        pd.DataFrame(comparison_rows),
        timeline_events,
        dataset_summary,
        causal_scores,
        retrospective_scores,
    )
    summary_lines = [
        "# Causal preprocessing and matched model evaluation",
        "",
        "## Protocol",
        "",
        f"- Causal run: `{args.run_name}`; retrospective comparison: `{args.retrospective_run_name}`.",
        f"- Matched policy: {int(policy['window_size'])}-observation windows, "
        f"stride {int(policy['stride'])}, validation p{percentile:g}, "
        f"{int(policy['min_anomalous_windows'])}-window persistence, "
        f"{int(policy['bridge_normal_windows'])} bridged normal window(s), "
        f"{float(policy['cooldown_minutes']):g}-minute cooldown.",
        f"- Warning horizon: {warning_horizon:g} minutes.",
        "- Thresholds were calibrated separately for each model using failure-free validation scores.",
        "- The test period had previously been inspected; all test results are retrospective/exploratory.",
        "- Notification timestamps are simulated at the persistence-confirming window end. Model compute, network, and actuator latency are excluded.",
        "- Unmatched alarms are alarms not matched to the limited documented reports; they are not confirmed false alarms.",
        "",
        "## Causal preprocessing facts",
        "",
    ]
    causal_summary = dataset_summary.loc[
        dataset_summary["preprocessing_mode"] == "causal"
    ]
    for _, row in causal_summary.iterrows():
        training_windows = (
            f"{row['eligible_training_windows']:,.0f} eligible training windows, "
            if row["split"] == "train"
            else ""
        )
        summary_lines.append(
            f"- {row['split']}: {row['original_raw_observations']:,} raw rows, "
            f"{row['processed_observations']:,} processed rows, "
            f"{row['recording_gaps_over_threshold']:,} preserved gaps, "
            f"{training_windows}"
            f"{row['eligible_score_windows']:,} eligible score windows, "
            f"{row['eligible_window_coverage']:.1%} candidate-window coverage."
        )
    summary_lines.extend([
        "",
        "Forward-carried counts are based on generated causal-grid timestamps that do not exactly match a raw observation timestamp. Retrospective imputation provenance was not preserved, so it is reported as unavailable rather than inferred.",
        "",
        "## Causal matched-policy results",
        "",
        "| Model | Split | Window F1 | PR-AUC | Event recall | Event F1 | Unmatched alarms / observed day | Threshold |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    main_rows = causal_comparison.loc[
        causal_comparison["evaluation_scope"] == "full_coverage"
    ]
    for _, row in main_rows.iterrows():
        summary_lines.append(
            f"| {row['model']} | {row['split']} | {row['window_f1']:.4f} | "
            f"{row['pr_auc']:.4f} | {row['event_recall']:.4f} | "
            f"{row['event_f1']:.4f} | "
            f"{row['unmatched_alarm_events_per_observed_day']:.3f} | "
            f"{row['threshold']:.8g} |"
        )
    test_common_comparison = [
        row for row in comparison_rows
        if row["split"] == "test"
        and row["evaluation_scope"] == "common_timestamps"
    ]
    summary_lines.extend([
        "",
        "## Causal vs retrospective",
        "",
        "Test results below are retrospective/exploratory. All models had the same 57,414 eligible test timestamps in both preprocessing modes; common-timestamp results therefore cover all scored test windows.",
        "",
        "| Model | Causal F1 | Retrospective F1 | Change | Causal PR-AUC | Retrospective PR-AUC | Causal unmatched/day | Retrospective unmatched/day |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in test_common_comparison:
        summary_lines.append(
            f"| {row['model']} | {row['causal_window_f1']:.4f} | "
            f"{row['retrospective_window_f1']:.4f} | "
            f"{row['change_window_f1']:+.4f} | "
            f"{row['causal_pr_auc']:.4f} | "
            f"{row['retrospective_pr_auc']:.4f} | "
            f"{row['causal_unmatched_alarm_events_per_observed_day']:.3f} | "
            f"{row['retrospective_unmatched_alarm_events_per_observed_day']:.3f} |"
        )
    test_failure_four = failure_analysis.loc[
        (failure_analysis["split"] == "test")
        & pd.to_numeric(failure_analysis["failure_id"], errors="coerce").eq(4)
        & failure_analysis["status"].isin(
            ["valid_early_warning", "detection_during_failure"]
        )
    ]
    summary_lines.extend([
        "",
        "### Failure #4 actual simulated notification times",
        "",
        "| Preprocessing | Model | Status | Notification time | Lead / delay (minutes) |",
        "|---|---|---|---|---:|",
    ])
    for _, row in test_failure_four.iterrows():
        summary_lines.append(
            f"| {row['preprocessing_mode']} | {row['model']} | {row['status']} | "
            f"{row['notification_time']} | "
            f"{row['signed_warning_lead_or_detection_delay_minutes']:.2f} |"
        )
    summary_lines.extend([
        "",
        "The comparison recomputes metrics from saved score arrays under the same alarm rules; score timestamps are intersected explicitly for common-timestamp rows. `causal_failure_event_analysis.csv` includes notification-based warning/delay results for both preprocessing modes. Event-level precision/recall/F1 use alarm-interval overlap; early-warning classification separately uses the actual simulated notification timestamp.",
        "",
        "## Limitations",
        "",
        "- Failure reports are sparse and the CSV has no row-level ground-truth labels; unmatched alarms cannot be treated as confirmed false positives.",
        "- The test split contains limited documented failures and has prior exposure, so it is not an independent holdout.",
        "- Notification times are simulated; no deployment or end-to-end wall-clock latency was measured.",
        "- Continuous scaling uses eligible training observations only and digital features are preserved as binary 0/1 values. Temporal IF has its own training-only window-feature scaler.",
        "- Causal carry-forward represents the last observed value at the grid availability timestamp; it does not estimate unobserved values from the future.",
        "",
        "## Figures",
        "",
    ])
    summary_lines.extend(
        f"- `{figure.name}`" for figure in figures
    )
    (output_metrics / "causal_experiment_summary.md").write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "models": len(MODEL_SPECS),
                "causal_comparison_rows": len(causal_comparison),
                "retrospective_comparison_rows": len(retrospective_comparison),
                "common_causal_validation_timestamps":
                    common_counts_by_split["validation"],
                "common_causal_test_timestamps": common_counts_by_split["test"],
                "figures": [str(path) for path in figures],
                "summary": str(output_metrics / "causal_experiment_summary.md"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
