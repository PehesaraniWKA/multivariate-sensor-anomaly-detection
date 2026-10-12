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
from data.understanding import DOCUMENTED_FAILURE_REPORTS
from data.window_dataset import WindowDataset
from evaluation.metrics import compute_metrics
from evaluation.thresholding import select_threshold
from features.sequence_generator import compute_default_window_size
from models.lstm_autoencoder import LSTMAutoencoder


def build_window_labels(
    df: pd.DataFrame,
    *,
    window_size: int,
    stride: int,
    failure_windows: list[dict[str, str]] | None = None,
    timestamp_column: str = "timestamp",
) -> np.ndarray:
    failure_windows = failure_windows or DOCUMENTED_FAILURE_REPORTS
    timestamps = pd.to_datetime(df[timestamp_column], errors="coerce")
    labels: list[int] = []
    for start in range(0, max(0, len(df) - window_size + 1), stride):
        window = timestamps.iloc[start : start + window_size]
        if window.empty:
            continue
        overlaps = False
        for report in failure_windows:
            start_ts = pd.to_datetime(report.get("start"))
            end_ts = pd.to_datetime(report.get("end"))
            if pd.isna(start_ts) or pd.isna(end_ts):
                continue
            if (window.iloc[0] <= end_ts) and (window.iloc[-1] >= start_ts):
                overlaps = True
                break
        labels.append(int(overlaps))
    return np.asarray(labels, dtype=int)


def score_split(model: LSTMAutoencoder, df: pd.DataFrame, *, feature_columns: list[str], window_size: int, stride: int, batch_size: int = 64) -> np.ndarray:
    dataset = WindowDataset(
        df,
        feature_columns=feature_columns,
        timestamp_column="timestamp",
        window_size=window_size,
        stride=stride,
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model.model.eval()
    scores: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, (list, tuple)):
                batch = batch[0]
            batch = batch.to(model.device)
            recon = model.model(batch)
            error = ((batch - recon) ** 2).mean(dim=(1, 2)).detach().cpu().numpy()
            scores.append(error)
    if not scores:
        return np.empty((0,), dtype=float)
    return np.concatenate(scores, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained LSTM model")
    parser.add_argument("--model-dir", type=str, default="models/lstm_autoencoder")
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "config.yaml")
    summary = json.loads((root / "results" / "metrics" / "preprocessing_summary.json").read_text(encoding="utf-8"))
    feature_columns = summary["selected_numeric_features"]
    window_size = compute_default_window_size()
    stride = args.stride if args.stride is not None else int((cfg.get("lstm") or {}).get("stride", 1))

    model_dir = root / args.model_dir
    model = LSTMAutoencoder.load(model_dir)

    val_df = pd.read_csv(root / "data" / "processed" / "validation.csv", parse_dates=["timestamp"])
    test_df = pd.read_csv(root / "data" / "processed" / "test.csv", parse_dates=["timestamp"])

    val_scores = score_split(model, val_df, feature_columns=feature_columns, window_size=window_size, stride=stride, batch_size=args.batch_size)
    test_scores = score_split(model, test_df, feature_columns=feature_columns, window_size=window_size, stride=stride, batch_size=args.batch_size)

    val_labels = build_window_labels(val_df, window_size=window_size, stride=stride, failure_windows=DOCUMENTED_FAILURE_REPORTS)
    test_labels = build_window_labels(test_df, window_size=window_size, stride=stride, failure_windows=DOCUMENTED_FAILURE_REPORTS)

    threshold_dir = root / "results" / "metrics" / "thresholds"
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

    val_preds = (val_scores >= threshold_result.threshold).astype(int)
    test_preds = (test_scores >= threshold_result.threshold).astype(int)

    val_metrics = compute_metrics(val_labels, val_preds)
    test_metrics = compute_metrics(test_labels, test_preds)

    metrics_path = root / "results" / "metrics" / "lstm_evaluation_metrics.json"
    metrics = {
        "threshold": threshold_result.threshold,
        "threshold_strategy": threshold_result.strategy,
        "validation": val_metrics,
        "test": test_metrics,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    np.savetxt(root / "results" / "metrics" / "lstm_validation_scores.csv", val_scores, delimiter=",")
    np.savetxt(root / "results" / "metrics" / "lstm_test_scores.csv", test_scores, delimiter=",")

    print(f"Selected validation threshold: {threshold_result.threshold:.6f}")
    print(json.dumps({"validation": val_metrics, "test": test_metrics}, indent=2))


if __name__ == "__main__":
    main()
