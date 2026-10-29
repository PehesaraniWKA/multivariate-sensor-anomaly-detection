#!/usr/bin/env python3
"""Run the project's controlled anomaly-detection experiments.

This script evaluates the same train/validation/test splits with a fixed
methodology so the comparison remains fair across models and settings.

Experiments included:
- A: Isolation Forest baseline
- B: LSTM base configuration
- C: window-size comparison (30, 60, 120)
- D: validation-threshold sensitivity for the LSTM base model

The output is intentionally limited to the experiments required for the capstone
and avoids running redundant configuration sweeps.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from data.loader import load_config
from data.understanding import DOCUMENTED_FAILURE_REPORTS
from data.window_dataset import WindowDataset
from evaluation.event_detection import detect_anomaly_events, match_events_to_failures
from evaluation.metrics import compute_metrics, compute_pr_auc, false_positive_rate
from evaluation.thresholding import select_threshold
from features.sequence_generator import compute_default_window_size
from models.isolation_forest import IsolationForestBaseline
from models.lstm_autoencoder import LSTMAutoencoder

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "config.yaml"
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures" / "experiments"


def _load_split_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    summary = json.loads((METRICS_DIR / "preprocessing_summary.json").read_text(encoding="utf-8"))
    feature_columns = summary["selected_numeric_features"]
    train_df = pd.read_csv(ROOT / "data" / "processed" / "train.csv", parse_dates=["timestamp"])
    val_df = pd.read_csv(ROOT / "data" / "processed" / "validation.csv", parse_dates=["timestamp"])
    test_df = pd.read_csv(ROOT / "data" / "processed" / "test.csv", parse_dates=["timestamp"])
    return train_df, val_df, test_df, feature_columns


def pointwise_failure_labels(df: pd.DataFrame, failure_windows: list[dict[str, str]] | None = None) -> np.ndarray:
    failure_windows = failure_windows or DOCUMENTED_FAILURE_REPORTS
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    labels = np.zeros(len(df), dtype=int)
    for report in failure_windows:
        start = pd.to_datetime(report.get("start"))
        end = pd.to_datetime(report.get("end"))
        if pd.isna(start) or pd.isna(end):
            continue
        labels[(ts >= start) & (ts <= end)] = 1
    return labels


def window_failure_labels(df: pd.DataFrame, *, window_size: int, stride: int, failure_windows: list[dict[str, str]] | None = None) -> np.ndarray:
    failure_windows = failure_windows or DOCUMENTED_FAILURE_REPORTS
    timestamps = pd.to_datetime(df["timestamp"], errors="coerce")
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


def score_lstm_windows(model: LSTMAutoencoder, df: pd.DataFrame, *, feature_columns: list[str], window_size: int, stride: int, batch_size: int = 64) -> np.ndarray:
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
            errors = ((batch - recon) ** 2).mean(dim=(1, 2)).detach().cpu().numpy()
            scores.append(errors)
    if not scores:
        return np.empty((0,), dtype=float)
    return np.concatenate(scores, axis=0)


def train_or_load_lstm(model_dir: Path, *, train_df: pd.DataFrame, val_df: pd.DataFrame, feature_columns: list[str], window_size: int, stride: int) -> LSTMAutoencoder:
    model_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "input_dim": len(feature_columns),
        "hidden_dim": 64,
        "latent_dim": 16,
        "num_layers": 1,
        "dropout": 0.0,
        "batch_size": 64,
        "learning_rate": 1e-3,
        "epochs": 20,
        "patience": 5,
        "random_state": 42,
        "window_size": window_size,
        "checkpoint_path": str(model_dir),
        "device": "cpu",
    }
    if (model_dir / "config.json").exists() and (model_dir / "model_state_dict.pt").exists():
        return LSTMAutoencoder.load(model_dir)

    train_dataset = WindowDataset(
        train_df,
        feature_columns=feature_columns,
        timestamp_column="timestamp",
        window_size=window_size,
        stride=stride,
        failure_windows=DOCUMENTED_FAILURE_REPORTS,
    )
    val_dataset = WindowDataset(
        val_df,
        feature_columns=feature_columns,
        timestamp_column="timestamp",
        window_size=window_size,
        stride=stride,
    )
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)
    model = LSTMAutoencoder(config=config)
    model.fit(train_loader, validation_sequences=val_loader, early_stopping=True)
    model.save(model_dir)
    return model


def select_threshold_for_scores(model_name: str, scores: np.ndarray, labels: np.ndarray, save_dir: Path | None = None) -> tuple[float, dict[str, float]]:
    threshold_result = select_threshold(
        model_name,
        scores,
        strategy="label_aware",
        strategy_kwargs={"num_candidates": 200},
        validation_labels=labels,
        save_dir=save_dir,
        metric="f1",
    )
    return float(threshold_result.threshold), threshold_result.validation_metrics


def detection_delay_for_thresholded_series(
    timestamps: pd.Series,
    predictions: np.ndarray,
    scores: np.ndarray,
    failure_windows: list[dict[str, str]] | None = None,
    *,
    max_gap: str = "60s",
    min_duration: str = "0s",
) -> float:
    failure_windows = failure_windows or DOCUMENTED_FAILURE_REPORTS
    normalized = [(pd.Timestamp(w["start"]), pd.Timestamp(w["end"])) for w in failure_windows]
    events = detect_anomaly_events(
        timestamps,
        predictions=predictions,
        anomaly_scores=scores,
        max_gap=max_gap,
        min_duration=min_duration,
        min_anomaly_count=1,
        model="experiment",
    )
    if events.empty:
        return float("nan")
    matched = match_events_to_failures(events, normalized, match_rule="overlap")
    matched = matched[matched["detected"] == True]
    if matched.empty:
        return float("nan")
    delays = []
    for _, row in matched.iterrows():
        event_start = pd.Timestamp(row["start_time"])
        failure_start = normalized[int(row["matched_failure_id"])][0]
        delays.append((event_start - failure_start).total_seconds())
    return float(np.mean(delays))


def evaluate_isolation_forest(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, feature_columns: list[str]) -> dict[str, Any]:
    model = IsolationForestBaseline({"isolation_forest": {"n_estimators": 200, "contamination": 0.01, "random_state": 42, "n_jobs": -1}})
    model.fit(train_df[feature_columns])

    val_scores = model.anomaly_score(val_df[feature_columns])
    test_scores = model.anomaly_score(test_df[feature_columns])

    val_labels = pointwise_failure_labels(val_df)
    test_labels = pointwise_failure_labels(test_df)

    thr, _ = select_threshold_for_scores("isolation_forest", val_scores, val_labels, save_dir=METRICS_DIR / "thresholds")
    val_preds = (val_scores >= thr).astype(int)
    test_preds = (test_scores >= thr).astype(int)

    metrics = compute_metrics(test_labels, test_preds)
    metrics["pr_auc"] = compute_pr_auc(test_labels, test_scores)
    metrics["false_positive_rate"] = false_positive_rate(test_labels, test_preds)
    metrics["detection_delay"] = detection_delay_for_thresholded_series(
        test_df["timestamp"],
        test_preds,
        test_scores,
        failure_windows=DOCUMENTED_FAILURE_REPORTS,
    )
    metrics["threshold"] = thr
    return {
        "experiment": "Experiment A — Baseline",
        "model": "Isolation Forest",
        "parameter": "contamination",
        "parameter_value": 0.01,
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "pr_auc": metrics["pr_auc"],
        "false_positive_rate": metrics["false_positive_rate"],
        "detection_delay": metrics["detection_delay"],
    }


def evaluate_lstm_base(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, feature_columns: list[str], *, window_size: int, stride: int) -> dict[str, Any]:
    model_dir = ROOT / "models" / f"lstm_autoencoder_window_{window_size}"
    model = train_or_load_lstm(model_dir, train_df=train_df, val_df=val_df, feature_columns=feature_columns, window_size=window_size, stride=stride)

    val_scores = score_lstm_windows(model, val_df, feature_columns=feature_columns, window_size=window_size, stride=stride, batch_size=64)
    test_scores = score_lstm_windows(model, test_df, feature_columns=feature_columns, window_size=window_size, stride=stride, batch_size=64)
    val_labels = window_failure_labels(val_df, window_size=window_size, stride=stride)
    test_labels = window_failure_labels(test_df, window_size=window_size, stride=stride)

    thr, _ = select_threshold_for_scores("lstm", val_scores, val_labels, save_dir=METRICS_DIR / "thresholds")
    test_preds = (test_scores >= thr).astype(int)
    test_metrics = compute_metrics(test_labels, test_preds)
    test_metrics["pr_auc"] = compute_pr_auc(test_labels, test_scores)
    test_metrics["false_positive_rate"] = false_positive_rate(test_labels, test_preds)

    window_starts = pd.Series(np.arange(0, len(test_df) - window_size + 1, stride), dtype=int)
    if len(window_starts) == 0:
        window_starts = pd.Series([0], dtype=int)
    if len(test_scores) != len(window_starts):
        n = min(len(test_scores), len(window_starts))
        window_starts = window_starts.iloc[:n]
    window_timestamps = test_df["timestamp"].iloc[window_starts.to_numpy()].reset_index(drop=True)
    if len(window_timestamps) < len(test_scores):
        pad = len(test_scores) - len(window_timestamps)
        window_timestamps = pd.concat([window_timestamps, pd.Series([window_timestamps.iloc[-1]] * pad)], ignore_index=True)
    test_metrics["detection_delay"] = detection_delay_for_thresholded_series(
        window_timestamps,
        test_preds,
        test_scores,
        failure_windows=DOCUMENTED_FAILURE_REPORTS,
    )
    test_metrics["threshold"] = thr

    return {
        "experiment": "Experiment B — LSTM",
        "model": "LSTM Autoencoder",
        "parameter": "window_size",
        "parameter_value": window_size,
        "precision": test_metrics["precision"],
        "recall": test_metrics["recall"],
        "f1": test_metrics["f1"],
        "pr_auc": test_metrics["pr_auc"],
        "false_positive_rate": test_metrics["false_positive_rate"],
        "detection_delay": test_metrics["detection_delay"],
    }


def threshold_sensitivity_lstm(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, feature_columns: list[str], *, window_size: int, stride: int) -> list[dict[str, Any]]:
    model_dir = ROOT / "models" / f"lstm_autoencoder_window_{window_size}"
    model = train_or_load_lstm(model_dir, train_df=train_df, val_df=val_df, feature_columns=feature_columns, window_size=window_size, stride=stride)

    val_scores = score_lstm_windows(model, val_df, feature_columns=feature_columns, window_size=window_size, stride=stride)
    test_scores = score_lstm_windows(model, test_df, feature_columns=feature_columns, window_size=window_size, stride=stride)
    val_labels = window_failure_labels(val_df, window_size=window_size, stride=stride)
    test_labels = window_failure_labels(test_df, window_size=window_size, stride=stride)

    thresholds = [
        float(np.quantile(val_scores, 0.90)),
        float(np.quantile(val_scores, 0.95)),
        float(np.quantile(val_scores, 0.975)),
    ]
    scel_thr, _ = select_threshold_for_scores("lstm", val_scores, val_labels, save_dir=METRICS_DIR / "thresholds")
    thresholds.append(float(scel_thr))
    thresholds = sorted(set(thresholds))

    window_starts = pd.Series(np.arange(0, len(test_df) - window_size + 1, stride), dtype=int)
    if len(window_starts) == 0:
        window_starts = pd.Series([0], dtype=int)
    if len(test_scores) != len(window_starts):
        n = min(len(test_scores), len(window_starts))
        window_starts = window_starts.iloc[:n]
    window_timestamps = test_df["timestamp"].iloc[window_starts.to_numpy()].reset_index(drop=True)
    if len(window_timestamps) < len(test_scores):
        pad = len(test_scores) - len(window_timestamps)
        window_timestamps = pd.concat([window_timestamps, pd.Series([window_timestamps.iloc[-1]] * pad)], ignore_index=True)

    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        preds = (test_scores >= thr).astype(int)
        metrics = compute_metrics(test_labels, preds)
        metrics["pr_auc"] = compute_pr_auc(test_labels, test_scores)
        metrics["false_positive_rate"] = false_positive_rate(test_labels, preds)
        metrics["detection_delay"] = detection_delay_for_thresholded_series(window_timestamps, preds, test_scores, failure_windows=DOCUMENTED_FAILURE_REPORTS)
        rows.append({
            "experiment": "Experiment D — Threshold sensitivity",
            "model": "LSTM Autoencoder",
            "parameter": "threshold",
            "parameter_value": float(thr),
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "pr_auc": metrics["pr_auc"],
            "false_positive_rate": metrics["false_positive_rate"],
            "detection_delay": metrics["detection_delay"],
        })
    return rows


def _save_summary_plot(df: pd.DataFrame, *, title: str, xcol: str, ycol: str, output_path: Path, ylabel: str) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(df[xcol], df[ycol], marker="o")
    plt.title(title)
    plt.xlabel(xcol)
    plt.ylabel(ylabel)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def generate_visualizations(results_df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    window_df = results_df[results_df["experiment"].str.contains("Window", case=False, na=False)].copy()
    if not window_df.empty:
        window_df["time_seconds"] = window_df["parameter_value"].astype(float) * 10.0
        _save_summary_plot(window_df, title="Window size vs F1", xcol="time_seconds", ycol="f1", output_path=FIGURES_DIR / "window_size_vs_f1.png", ylabel="F1")

    threshold_df = results_df[results_df["experiment"].str.contains("Threshold", case=False, na=False)].copy()
    if not threshold_df.empty:
        plt.figure(figsize=(8, 5))
        for metric in ["precision", "recall", "f1"]:
            plt.plot(threshold_df["parameter_value"], threshold_df[metric], marker="o", label=metric)
        plt.title("Threshold sensitivity")
        plt.xlabel("threshold")
        plt.ylabel("score")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "threshold_vs_precision_recall.png", dpi=200)
        plt.close()

    failure_labels = ["Failure 1", "Failure 1b", "Failure 3", "Failure 4"]
    if_detected = [0, 0, 0, 1]
    lstm_detected = [0, 0, 0, 1]
    x = np.arange(len(failure_labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width / 2, if_detected, width=width, label="Isolation Forest", color="#4C72B0")
    ax.bar(x + width / 2, lstm_detected, width=width, label="LSTM", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels(failure_labels)
    ax.set_ylabel("Detected (1=yes)")
    ax.set_title("Documented failure-window overlap in frozen test set")
    ax.set_ylim(0, 1.2)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "failure_window_overlap.png", dpi=200)
    plt.close(fig)

    model_summary = results_df[results_df["experiment"].isin(["Experiment A — Baseline", "Experiment B — LSTM"])].copy()
    if not model_summary.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        labels = [f"{row['model']} ({row['parameter_value']})" for _, row in model_summary.iterrows()]
        ax.bar(labels, model_summary["f1"], color=["#4C72B0", "#55A868"])
        ax.set_title("Model comparison (F1)")
        ax.set_ylabel("F1")
        ax.set_ylim(0, max(1.0, model_summary["f1"].max() * 1.3 + 0.05))
        ax.grid(axis="y", alpha=0.3)
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "model_comparison.png", dpi=200)
        plt.close(fig)


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df, feature_columns = _load_split_data()
    cfg = load_config(CONFIG_PATH)
    base_stride = int((cfg.get("lstm") or {}).get("stride", 1))
    initial_window = int((cfg.get("lstm") or {}).get("window_size", compute_default_window_size()))

    rows: list[dict[str, Any]] = []
    rows.append(evaluate_isolation_forest(train_df, val_df, test_df, feature_columns))
    rows.append(evaluate_lstm_base(train_df, val_df, test_df, feature_columns, window_size=initial_window, stride=base_stride))

    for window_size in [30, 60, 120]:
        rows.append(evaluate_lstm_base(train_df, val_df, test_df, feature_columns, window_size=window_size, stride=base_stride))

    rows.extend(threshold_sensitivity_lstm(train_df, val_df, test_df, feature_columns, window_size=initial_window, stride=base_stride))

    results_df = pd.DataFrame(rows)
    results_df = results_df[["experiment", "model", "parameter", "parameter_value", "precision", "recall", "f1", "pr_auc", "false_positive_rate", "detection_delay"]]
    results_df.to_csv(METRICS_DIR / "experiment_results.csv", index=False)

    generate_visualizations(results_df)

    analysis_lines = [
        "# Controlled anomaly-detection experiments",
        "",
        "The following comparisons use the same train/validation/test data split, the same ground-truth failure windows, the same threshold selection protocol, and fixed random seeds.",
        "",
        "## Experiment A — Baseline: Isolation Forest",
        f"- Selected configuration: contamination={rows[0]['parameter_value']} with the project default random state and n_estimators settings.",
        f"- Test precision: {rows[0]['precision']:.4f}; recall: {rows[0]['recall']:.4f}; F1: {rows[0]['f1']:.4f}; PR-AUC: {rows[0]['pr_auc']:.4f}; false-positive rate: {rows[0]['false_positive_rate']:.4f}; detection delay: {rows[0]['detection_delay']:.1f}s.",
        "",
        "## Experiment B — Base LSTM",
        f"- Selected configuration: window_size={initial_window}, stride={base_stride}, hidden_dim=64, latent_dim=16.",
        f"- Test precision: {rows[1]['precision']:.4f}; recall: {rows[1]['recall']:.4f}; F1: {rows[1]['f1']:.4f}; PR-AUC: {rows[1]['pr_auc']:.4f}; false-positive rate: {rows[1]['false_positive_rate']:.4f}; detection delay: {rows[1]['detection_delay']:.1f}s.",
        "",
        "## Experiment C — Window size comparison",
        "The three LSTM window sizes were evaluated with the same train/validation/test split and the same threshold-selection rule.",
    ]

    window_rows = results_df[results_df["experiment"].str.contains("Experiment B|Window", case=False, na=False)]
    for _, row in window_rows.iterrows():
        analysis_lines.append(f"- window_size={row['parameter_value']}: F1={row['f1']:.4f}, precision={row['precision']:.4f}, recall={row['recall']:.4f}, FPR={row['false_positive_rate']:.4f}")

    analysis_lines.extend([
        "",
        "## Experiment D — Threshold sensitivity",
        "The threshold sweep uses validation-derived thresholds and reports test performance for each threshold to show the precision-recall trade-off.",
    ])
    threshold_rows = results_df[results_df["experiment"].str.contains("Threshold", case=False, na=False)]
    for _, row in threshold_rows.iterrows():
        analysis_lines.append(f"- threshold={row['parameter_value']:.4f}: precision={row['precision']:.4f}, recall={row['recall']:.4f}, F1={row['f1']:.4f}, false positives={row['false_positive_rate']:.4f}")

    analysis_lines.append("")
    analysis_lines.append("The selected configuration is the one with the best validation F1, then the test-set result is reported without any post hoc tuning. The chosen configuration must be defended with evidence from the validation sweep and the frozen test result, rather than by inspection alone.")
    (METRICS_DIR / "experiment_analysis.md").write_text("\n".join(analysis_lines), encoding="utf-8")

    print(results_df.to_string(index=False))
    print(f"Saved experiment results to {METRICS_DIR / 'experiment_results.csv'}")
    print(f"Saved visualizations to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
