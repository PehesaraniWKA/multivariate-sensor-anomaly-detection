#!/usr/bin/env python3
"""Evaluate the trained LSTM autoencoder on validation/test splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data.loader import load_config
from data.experiment_paths import resolve_experiment_paths
from data.understanding import DOCUMENTED_FAILURE_REPORTS
from data.window_dataset import WindowDataset, valid_window_start_indices
from evaluation.metrics import compute_metrics
from evaluation.thresholding import select_threshold
from models.lstm_autoencoder import LSTMAutoencoder
from scripts.calibrate_lstm_thresholds import _normal_validation_thresholds
import time


def build_window_labels(
    df: pd.DataFrame,
    *,
    window_size: int,
    stride: int,
    failure_windows: list[dict[str, str]] | None = None,
    timestamp_column: str = "timestamp",
    max_gap_seconds: float | None = None,
) -> np.ndarray:
    failure_windows = failure_windows or DOCUMENTED_FAILURE_REPORTS
    timestamps = pd.to_datetime(df[timestamp_column], errors="coerce")
    valid_starts = valid_window_start_indices(
        df,
        timestamp_column=timestamp_column,
        window_size=window_size,
        stride=stride,
        max_gap_seconds=max_gap_seconds,
    )
    starts = np.asarray(valid_starts, dtype=int)
    labels = np.zeros(len(starts), dtype=int)
    if not len(starts):
        return labels

    timestamp_values = timestamps.to_numpy()
    start_times = timestamp_values[starts]
    end_times = timestamp_values[starts + window_size - 1]
    for report in failure_windows:
        failure_start = pd.to_datetime(report.get("start"))
        failure_end = pd.to_datetime(report.get("end"))
        if pd.isna(failure_start) or pd.isna(failure_end):
            continue
        labels |= (
            (start_times <= failure_end) & (end_times >= failure_start)
        ).astype(int)
    return labels


def score_split(
    model: LSTMAutoencoder,
    df: pd.DataFrame,
    *,
    feature_columns: list[str],
    window_size: int,
    stride: int,
    batch_size: int = 64,
    max_gap_seconds: float | None = None,
) -> tuple[np.ndarray, WindowDataset]:
    dataset = WindowDataset(
        df,
        feature_columns=feature_columns,
        timestamp_column="timestamp",
        window_size=window_size,
        stride=stride,
        max_gap_seconds=max_gap_seconds,
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model.model.eval()
    scores: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, (list, tuple)):
                batch = batch[0]
            batch = batch.to(model.device)
            error = model.compute_reconstruction_error(batch)
            scores.append(error)
    if not scores:
        return np.empty((0,), dtype=float), dataset
    return np.concatenate(scores, axis=0), dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained LSTM model")
    parser.add_argument("--model-dir", type=str, default=None)
    parser.add_argument("--run-name", type=str, default="baseline")
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "config.yaml")
    paths = resolve_experiment_paths(
        root,
        args.run_name,
        baseline_processed_dir=cfg.get("data", {}).get("processed_dir", "data/processed"),
    )
    summary = json.loads((paths.metrics_dir / "preprocessing_summary.json").read_text(encoding="utf-8"))
    feature_columns = summary["selected_numeric_features"]
    preprocessing_settings = summary.get("preprocessing", {})
    lstm_settings = cfg.get("lstm") or {}
    configured_stride = int(lstm_settings.get("stride", 1))
    max_gap_seconds = (cfg.get("preprocessing") or {}).get(
        "max_contiguous_gap_seconds", 60
    )

    model_dir = Path(args.model_dir) if args.model_dir else paths.model_dir
    if not model_dir.is_absolute():
        model_dir = root / model_dir
    model = LSTMAutoencoder.load(model_dir)
    window_size = int(
        model.config.get(
            "window_size",
            lstm_settings.get(
                "window_size",
                lstm_settings.get("sequence_length", 60),
            ),
        )
    )
    stride = (
        args.stride
        if args.stride is not None
        else int(model.config.get("stride", configured_stride))
    )
    if (
        model.config.get("max_gap_seconds") != max_gap_seconds
        or model.config.get("preprocessing_settings") != preprocessing_settings
    ):
        raise ValueError(
            "The saved LSTM was trained with different preprocessing settings. "
            "Run scripts/train_lstm.py again before evaluation."
        )

    val_df = pd.read_csv(paths.processed_dir / "validation.csv", parse_dates=["timestamp"])
    test_df = pd.read_csv(paths.processed_dir / "test.csv", parse_dates=["timestamp"])

    validation_started = time.perf_counter()
    val_scores, val_dataset = score_split(model, val_df, feature_columns=feature_columns, window_size=window_size, stride=stride, batch_size=args.batch_size, max_gap_seconds=max_gap_seconds)
    validation_scoring_seconds = time.perf_counter() - validation_started
    test_started = time.perf_counter()
    test_scores, test_dataset = score_split(model, test_df, feature_columns=feature_columns, window_size=window_size, stride=stride, batch_size=args.batch_size, max_gap_seconds=max_gap_seconds)
    test_scoring_seconds = time.perf_counter() - test_started

    val_labels = build_window_labels(val_df, window_size=window_size, stride=stride, failure_windows=DOCUMENTED_FAILURE_REPORTS, max_gap_seconds=max_gap_seconds)
    test_labels = build_window_labels(test_df, window_size=window_size, stride=stride, failure_windows=DOCUMENTED_FAILURE_REPORTS, max_gap_seconds=max_gap_seconds)

    if preprocessing_settings.get("mode") == "causal":
        matched_policy = (cfg.get("alarm_policy") or {}).get("matched_comparison") or {}
        percentile = float(matched_policy.get("normal_validation_percentile", 99.0))
        val_score_frame = val_dataset.get_window_timestamps().copy()
        val_score_frame["reconstruction_error"] = val_scores
        thresholds, _ = _normal_validation_thresholds(
            val_score_frame,
            percentiles=[percentile],
        )
        threshold = thresholds[percentile]
        threshold_strategy = f"failure-free validation p{percentile:g}"
    else:
        threshold_dir = paths.metrics_dir / "thresholds"
        threshold_dir.mkdir(parents=True, exist_ok=True)
        threshold_result = select_threshold(
            "lstm",
            val_scores,
            strategy="label_aware",
            strategy_kwargs={"num_candidates": 200},
            validation_labels=val_labels,
            save_dir=threshold_dir,
            metric="f1",
        )
        threshold = threshold_result.threshold
        threshold_strategy = threshold_result.strategy

    val_preds = (val_scores >= threshold).astype(int)
    test_preds = (test_scores >= threshold).astype(int)

    val_metrics = compute_metrics(val_labels, val_preds)
    test_metrics = compute_metrics(test_labels, test_preds)

    metrics_path = paths.metrics_dir / "lstm_evaluation_metrics.json"
    metrics = {
        "threshold": threshold,
        "threshold_strategy": threshold_strategy,
        "threshold_source": (
            "failure-free validation scores only"
            if preprocessing_settings.get("mode") == "causal"
            else "existing label-aware retrospective calibration"
        ),
        "validation": val_metrics,
        "test": test_metrics,
        "validation_scoring_seconds": validation_scoring_seconds,
        "test_scoring_seconds": test_scoring_seconds,
        "inference_device": str(model.device),
        "test_evaluation_status": (
            "retrospective_exploratory"
            if preprocessing_settings.get("mode") == "causal"
            else "existing_evaluation"
        ),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    val_score_frame = val_dataset.get_window_timestamps()
    test_score_frame = test_dataset.get_window_timestamps()
    if len(val_score_frame) != len(val_scores) or len(test_score_frame) != len(test_scores):
        raise RuntimeError("LSTM scores and window timestamps are misaligned.")
    val_score_frame["reconstruction_error"] = val_scores
    test_score_frame["reconstruction_error"] = test_scores
    val_score_frame.to_csv(paths.metrics_dir / "lstm_validation_scores.csv", index=False)
    test_score_frame.to_csv(paths.metrics_dir / "lstm_test_scores.csv", index=False)

    print(f"Validation threshold: {threshold:.6f}")
    print(json.dumps({"validation": val_metrics, "test": test_metrics}, indent=2))


if __name__ == "__main__":
    main()
