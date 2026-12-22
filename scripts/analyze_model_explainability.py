#!/usr/bin/env python3
"""Generate isolated error-analysis artifacts from the saved causal experiment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve

from data.understanding import (
    ANALOGUE_CANDIDATES,
    DIGITAL_CANDIDATES,
    DOCUMENTED_FAILURE_REPORTS,
)
from data.window_dataset import WindowDataset, filter_failure_windows
from evaluation.metrics import compute_metrics
from features.temporal_features import extract_temporal_features
from models.isolation_forest import IsolationForestBaseline
from models.lstm_autoencoder import LSTMAutoencoder


CAUSAL_METRICS = ROOT / "results" / "metrics" / "causal_v1"
CAUSAL_DATA = ROOT / "data" / "processed_causal_v1"
CAUSAL_LSTM = ROOT / "models" / "lstm_autoencoder_causal_v1"
CAUSAL_IF = ROOT / "models" / "isolation_forest_causal_v1"
METRICS_OUT = ROOT / "results" / "metrics" / "model_explainability_v1"
FIGURES_OUT = ROOT / "results" / "figures" / "model_explainability_v1"
MODEL_NAMES = {
    "Isolation Forest": ("isolation_forest_test_scores.csv", "anomaly_score"),
    "Temporal Isolation Forest": (
        "temporal_isolation_forest_test_scores.csv",
        "anomaly_score",
    ),
    "LSTM Autoencoder": ("lstm_test_scores.csv", "reconstruction_error"),
}
TEST_FAILURE_ID = "4"


def _normalize_id(value: object) -> str:
    value_text = str(value)
    return value_text[:-2] if value_text.endswith(".0") else value_text


def _failure_mask(scores: pd.DataFrame) -> np.ndarray:
    starts = pd.to_datetime(scores["window_start"])
    ends = pd.to_datetime(scores["window_end"])
    labels = np.zeros(len(scores), dtype=bool)
    for failure in DOCUMENTED_FAILURE_REPORTS:
        start = pd.Timestamp(failure["start"])
        end = pd.Timestamp(failure["end"])
        labels |= ((starts <= end) & (ends >= start)).to_numpy()
    return labels


def _load_scores(split: str, model_name: str) -> tuple[pd.DataFrame, str]:
    filename, score_column = MODEL_NAMES[model_name]
    if split != "test":
        filename = filename.replace("_test_", f"_{split}_")
    frame = pd.read_csv(
        CAUSAL_METRICS / filename,
        parse_dates=["window_start", "window_end"],
    )
    if not {"window_start", "window_end", score_column}.issubset(frame.columns):
        raise ValueError(f"Unexpected score columns in {filename}")
    if frame.empty or frame[score_column].isna().any():
        raise ValueError(f"Missing or empty scores in {filename}")
    return frame, score_column


def _load_alarm_events() -> pd.DataFrame:
    events = pd.read_csv(
        CAUSAL_METRICS / "causal_alarm_events.csv",
        parse_dates=["start_time", "first_window_end_time", "notification_time", "end_time"],
    )
    return events.loc[
        (events["preprocessing_mode"] == "causal")
        & (events["split"] == "test")
        & events["notification_issued"].astype(bool)
    ].copy()


def _select_event(
    events: pd.DataFrame,
    model: str,
    *,
    failure_id: str | None,
) -> pd.Series:
    selected = events.loc[events["model"] == model]
    if failure_id is None:
        unmatched = selected["unmatched_to_documented_failure"].astype(bool)
        selected = selected.loc[unmatched]
        if selected.empty:
            raise ValueError(f"No unmatched {model} test alarm is available.")
        return selected.loc[selected["max_score"].idxmax()]

    matched_id = selected["matched_failure_id"].map(
        lambda value: _normalize_id(value) if pd.notna(value) else "nan"
    )
    selected = selected.loc[matched_id == failure_id]
    if selected.empty:
        raise ValueError(f"No {model} event matched documented failure {failure_id}.")
    return selected.iloc[0]


def _select_failure4_warning_event(
    events: pd.DataFrame,
    model: str,
) -> pd.Series:
    analysis = pd.read_csv(
        CAUSAL_METRICS / "causal_failure_event_analysis.csv"
    )
    warning = analysis.loc[
        (analysis["preprocessing_mode"] == "causal")
        & (analysis["model"] == model)
        & (analysis["split"] == "test")
        & (analysis["failure_id"].map(_normalize_id) == TEST_FAILURE_ID)
        & (analysis["status"] == "valid_early_warning")
    ]
    if warning.empty:
        raise ValueError(f"No validation of a timely failure #4 warning exists for {model}.")
    event_id = _normalize_id(warning.iloc[0]["event_id"])
    candidates = events.loc[
        (events["model"] == model)
        & (events["event_id"].map(_normalize_id) == event_id)
    ]
    if candidates.empty:
        raise ValueError(f"Failure #4 warning event {event_id} is absent from alarm records.")
    return candidates.iloc[0]


def _notification_score_index(
    scores: pd.DataFrame,
    event: pd.Series,
) -> int:
    notification = pd.Timestamp(event["notification_time"])
    matching = scores.index[scores["window_end"] == notification]
    if len(matching) == 1:
        return int(matching[0])
    available = scores.loc[scores["window_end"] <= notification]
    if available.empty:
        raise ValueError(
            f"No score was available by notification time {notification}."
        )
    nearest = available["window_end"].idxmax()
    age = notification - pd.Timestamp(scores.loc[nearest, "window_end"])
    if age > pd.Timedelta(seconds=float(json.loads(
        (CAUSAL_METRICS / "causal_alarm_policy_config.json").read_text(
            encoding="utf-8"
        )
    )["recording_gap_break_seconds"])):
        raise ValueError(
            f"Notification time {notification} is not aligned to a recent available score."
        )
    return int(nearest)


def _write_threshold_sensitivity() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model in MODEL_NAMES:
        scores, score_column = _load_scores("validation", model)
        labels = _failure_mask(scores).astype(int)
        normal_scores = scores.loc[labels == 0, score_column].to_numpy(dtype=float)
        all_scores = scores[score_column].to_numpy(dtype=float)
        average_precision = float(average_precision_score(labels, all_scores))
        for percentile in (95.0, 97.5, 99.0, 99.5):
            threshold = float(np.percentile(normal_scores, percentile))
            predictions = (all_scores >= threshold).astype(int)
            metrics = compute_metrics(labels, predictions)
            rows.append({
                "model": model,
                "split": "validation",
                "threshold_source": "failure-free validation scores",
                "percentile": percentile,
                "threshold": threshold,
                "window_precision": metrics["precision"],
                "window_recall": metrics["recall"],
                "window_f1": metrics["f1"],
                "average_precision": average_precision,
                "predicted_windows": int(predictions.sum()),
                "predicted_normal_windows": int(((labels == 0) & (predictions == 1)).sum()),
            })
    result = pd.DataFrame(rows)
    result.to_csv(METRICS_OUT / "validation_threshold_sensitivity.csv", index=False)
    figure, axes = plt.subplots(1, len(MODEL_NAMES), figsize=(15, 4))
    for axis, (model, group) in zip(axes, result.groupby("model", sort=False)):
        axis.plot(group["percentile"], group["window_precision"], marker="o", label="precision")
        axis.plot(group["percentile"], group["window_recall"], marker="o", label="recall")
        axis.plot(group["percentile"], group["window_f1"], marker="o", label="F1")
        axis.set_title(model)
        axis.set_xlabel("Failure-free validation threshold percentile")
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.25)
        axis.legend()
    figure.suptitle("Validation threshold sensitivity (not test-based selection)")
    figure.tight_layout()
    figure.savefig(FIGURES_OUT / "validation_threshold_sensitivity.png", dpi=180)
    plt.close(figure)
    return result


def _write_test_model_diagnostics() -> None:
    rows: list[dict[str, object]] = []
    fig, axes = plt.subplots(1, len(MODEL_NAMES), figsize=(15, 4))
    distribution_figure, distribution_axes = plt.subplots(
        1,
        len(MODEL_NAMES),
        figsize=(15, 4),
    )
    for axis, distribution_axis, (model, _) in zip(
        axes,
        distribution_axes,
        MODEL_NAMES.items(),
    ):
        scores, score_column = _load_scores("test", model)
        labels = _failure_mask(scores)
        values = scores[score_column].to_numpy(dtype=float)
        ap = float(average_precision_score(labels.astype(int), values))
        precision, recall, _ = precision_recall_curve(labels.astype(int), values)
        axis.plot(recall, precision, label=f"AP={ap:.3f}")
        axis.set_title(model)
        axis.set_xlabel("Window recall")
        axis.set_ylabel("Window precision")
        axis.legend()
        axis.grid(alpha=0.25)
        distribution_axis.hist(
            values[~labels],
            bins=50,
            alpha=0.7,
            density=True,
            label="outside documented failures",
        )
        distribution_axis.hist(
            values[labels],
            bins=30,
            alpha=0.7,
            density=True,
            label="failure-overlapping windows",
        )
        distribution_axis.set_title(model)
        distribution_axis.set_xlabel(score_column)
        distribution_axis.set_ylabel("Density")
        distribution_axis.legend(fontsize=8)
        for group, mask in (
            ("documented_failure_overlap", labels),
            ("outside_documented_failures", ~labels),
        ):
            subset = values[mask]
            rows.append({
                "model": model,
                "split": "test",
                "group": group,
                "window_count": int(mask.sum()),
                "score_mean": float(np.mean(subset)) if len(subset) else np.nan,
                "score_median": float(np.median(subset)) if len(subset) else np.nan,
                "score_p95": float(np.percentile(subset, 95)) if len(subset) else np.nan,
                "score_p99": float(np.percentile(subset, 99)) if len(subset) else np.nan,
                "average_precision": ap,
                "metric_status": "retrospective exploratory; test period previously inspected",
            })
    fig.suptitle("Test-period precision-recall curves (exploratory)")
    fig.tight_layout()
    fig.savefig(FIGURES_OUT / "test_precision_recall_curves.png", dpi=180)
    plt.close(fig)
    distribution_figure.suptitle(
        "Test anomaly-score distributions (exploratory; not threshold calibration)"
    )
    distribution_figure.tight_layout()
    distribution_figure.savefig(
        FIGURES_OUT / "test_anomaly_score_distributions.png",
        dpi=180,
    )
    plt.close(distribution_figure)
    pd.DataFrame(rows).to_csv(METRICS_OUT / "test_score_distributions.csv", index=False)


def _write_lstm_sensor_analysis(
    model: LSTMAutoencoder,
    config: dict[str, object],
) -> dict[str, dict[str, object]]:
    features = list(config["feature_columns"])
    window_size = int(config["window_size"])
    stride = int(config["stride"])
    max_gap = float(config["max_gap_seconds"])
    batch_size = int(config["batch_size"])
    state_index = features.index("COMP")
    all_error_matrices: dict[str, dict[str, object]] = {}
    summary_rows: list[dict[str, object]] = []

    for split in ("train", "validation", "test"):
        frame = pd.read_csv(
            CAUSAL_DATA / f"{split}.csv",
            parse_dates=["timestamp"],
        )
        dataset = WindowDataset(
            frame,
            feature_columns=features,
            timestamp_column="timestamp",
            window_size=window_size,
            stride=stride,
            max_gap_seconds=max_gap,
            failure_windows=(
                DOCUMENTED_FAILURE_REPORTS if split == "train" else None
            ),
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )
        errors: list[np.ndarray] = []
        compressor_fractions: list[np.ndarray] = []
        model.model.eval()
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(model.device)
                reconstructed = model.model(batch)
                squared_error = (batch - reconstructed) ** 2
                errors.append(squared_error.mean(dim=1).cpu().numpy())
                compressor_fractions.append(
                    batch[:, :, state_index].mean(dim=1).cpu().numpy()
                )
        error_matrix = np.concatenate(errors, axis=0)
        comp_fraction = np.concatenate(compressor_fractions, axis=0)
        timestamps = dataset.get_window_timestamps().reset_index(drop=True)
        if len(timestamps) != len(error_matrix):
            raise RuntimeError(f"LSTM {split} error rows do not align with windows.")
        failure_overlap = _failure_mask(timestamps)
        months = timestamps["window_end"].dt.to_period("M").astype(str).to_numpy()
        all_error_matrices[split] = {
            "dataframe": frame,
            "dataset": dataset,
            "timestamps": timestamps,
            "errors": error_matrix,
            "comp_fraction": comp_fraction,
            "failure_overlap": failure_overlap,
        }

        for feature_index, feature in enumerate(features):
            feature_type = "continuous" if feature in ANALOGUE_CANDIDATES else "state"
            feature_errors = error_matrix[:, feature_index]
            groups: list[tuple[str, np.ndarray]] = [
                ("all", np.ones(len(error_matrix), dtype=bool)),
                ("documented_failure_overlap", failure_overlap),
                ("outside_documented_failures", ~failure_overlap),
                ("compressor_on", comp_fraction >= 0.5),
                ("compressor_off_or_transition", comp_fraction < 0.5),
            ]
            groups.extend(
                (f"month:{month}", months == month)
                for month in sorted(set(months))
            )
            for group_name, group_mask in groups:
                values = feature_errors[group_mask]
                if not len(values):
                    continue
                summary_rows.append({
                    "split": split,
                    "group": group_name,
                    "sensor": feature,
                    "feature_type": feature_type,
                    "window_count": int(group_mask.sum()),
                    "mean_squared_error": float(values.mean()),
                    "median_squared_error": float(np.median(values)),
                    "p95_squared_error": float(np.percentile(values, 95)),
                    "share_of_total_mean_error": float(
                        feature_errors[group_mask].mean()
                        / error_matrix[group_mask].mean(axis=0).sum()
                    ) if group_mask.any() else np.nan,
                    "interpretation_note": (
                        "Errors are in scaled input space for continuous sensors; "
                        "binary state sensors remain 0/1."
                    ),
                })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(METRICS_OUT / "lstm_sensor_reconstruction_errors.csv", index=False)
    train_errors = all_error_matrices["train"]["errors"]
    train_feature_mse = train_errors.mean(axis=0)
    pd.DataFrame({
        "sensor": features,
        "feature_type": [
            "continuous" if name in ANALOGUE_CANDIDATES else "state"
            for name in features
        ],
        "eligible_training_window_mean_mse": train_feature_mse,
        "fraction_of_mean_total_training_mse": train_feature_mse / train_feature_mse.sum(),
        "eligible_training_window_count": len(train_errors),
        "source": "original causal LSTM; eligible training windows only",
    }).to_csv(METRICS_OUT / "lstm_training_sensor_error_reference.csv", index=False)
    return all_error_matrices


def _write_temporal_feature_redundancy(config: dict[str, object]) -> None:
    train = pd.read_csv(CAUSAL_DATA / "train.csv", parse_dates=["timestamp"])
    features, _ = extract_temporal_features(
        train,
        continuous_features=[
            feature for feature in config["feature_columns"]
            if feature in ANALOGUE_CANDIDATES
        ],
        state_features=[
            feature for feature in config["feature_columns"]
            if feature in DIGITAL_CANDIDATES
        ],
        timestamp_column="timestamp",
        window_size=int(config["window_size"]),
        stride=int(config["stride"]),
        max_gap_seconds=float(config["max_gap_seconds"]),
        failure_windows=DOCUMENTED_FAILURE_REPORTS,
    )
    corr = features.corr(method="pearson").abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pairs = (
        upper.stack()
        .rename("absolute_pearson_correlation")
        .reset_index()
        .rename(columns={"level_0": "feature_a", "level_1": "feature_b"})
        .sort_values("absolute_pearson_correlation", ascending=False)
    )
    pairs.insert(0, "eligible_training_window_count", len(features))
    pairs.insert(1, "source", "causal training windows outside documented failures")
    pairs.to_csv(METRICS_OUT / "temporal_feature_correlations.csv", index=False)
    pd.DataFrame({
        "feature": features.columns,
        "training_mean": features.mean().to_numpy(),
        "training_standard_deviation": features.std(ddof=0).to_numpy(),
        "training_window_count": len(features),
        "source": "causal training windows outside documented failures",
    }).to_csv(METRICS_OUT / "temporal_feature_training_summary.csv", index=False)


def _write_isolation_forest_perturbations(
    config: dict[str, object],
    alarm_events: pd.DataFrame,
) -> None:
    features = list(config["feature_columns"])
    train = pd.read_csv(CAUSAL_DATA / "train.csv", parse_dates=["timestamp"])
    eligible_train = filter_failure_windows(
        train,
        timestamp_column="timestamp",
        failure_windows=DOCUMENTED_FAILURE_REPORTS,
    )
    reference = eligible_train[features].median().to_numpy(dtype=float)
    test = pd.read_csv(CAUSAL_DATA / "test.csv", parse_dates=["timestamp"])
    detector = IsolationForestBaseline.load(CAUSAL_IF)
    scores, _ = _load_scores("test", "Isolation Forest")
    rows: list[dict[str, object]] = []
    selected_events: dict[str, pd.Series] = {}
    for event_type, failure_id in (
        ("failure_4_matched_alarm", TEST_FAILURE_ID),
        ("highest_score_unmatched_alarm", None),
    ):
        event = _select_event(
            alarm_events,
            "Isolation Forest",
            failure_id=failure_id,
        )
        selected_events[event_type] = event
        index = _notification_score_index(scores, event)
        window_start = pd.Timestamp(scores.loc[index, "window_start"])
        start_rows = test.index[test["timestamp"] == window_start]
        if len(start_rows) != 1:
            raise ValueError(f"Cannot align score window to test rows: {window_start}")
        position = int(start_rows[0])
        window = test.loc[position:position + int(config["window_size"]) - 1, features]
        if len(window) != int(config["window_size"]):
            raise ValueError(f"Incomplete Isolation Forest perturbation window: {window_start}")
        values = window.to_numpy(dtype=float)
        baseline = float(
            detector.anomaly_score(pd.DataFrame(values, columns=features)).mean()
        )
        for feature_index, feature in enumerate(features):
            perturbed = values.copy()
            perturbed[:, feature_index] = reference[feature_index]
            perturbed_score = float(
                detector.anomaly_score(
                    pd.DataFrame(perturbed, columns=features)
                ).mean()
            )
            rows.append({
                "event_type": event_type,
                "event_id": event["event_id"],
                "window_start": window_start,
                "window_end": scores.loc[index, "window_end"],
                "notification_time": event["notification_time"],
                "baseline_mean_row_anomaly_score": baseline,
                "training_reference_value": reference[feature_index],
                "perturbed_mean_row_anomaly_score": perturbed_score,
                "score_reduction_after_replacement": baseline - perturbed_score,
                "sensor": feature,
                "interpretation": (
                    "Single-feature sensitivity only; replacement breaks feature "
                    "correlations and is not causal attribution."
                ),
            })
    result = pd.DataFrame(rows)
    result.to_csv(METRICS_OUT / "isolation_forest_single_feature_sensitivity.csv", index=False)
    pivot = result.pivot(
        index="sensor",
        columns="event_type",
        values="score_reduction_after_replacement",
    )
    pivot.plot(kind="bar", figsize=(13, 5))
    plt.ylabel("Anomaly-score reduction after training-median replacement")
    plt.title("Isolation Forest local feature sensitivity (not causal attribution)")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_OUT / "isolation_forest_feature_sensitivity.png", dpi=180)
    plt.close()


def _write_failure_case_study(
    model: LSTMAutoencoder,
    config: dict[str, object],
    alarm_events: pd.DataFrame,
) -> None:
    features = list(config["feature_columns"])
    frame = pd.read_csv(CAUSAL_DATA / "test.csv", parse_dates=["timestamp"])
    dataset = WindowDataset(
        frame,
        feature_columns=features,
        timestamp_column="timestamp",
        window_size=int(config["window_size"]),
        stride=int(config["stride"]),
        max_gap_seconds=float(config["max_gap_seconds"]),
    )
    timestamps = dataset.get_window_timestamps().reset_index(drop=True)
    test_scores, _ = _load_scores("test", "LSTM Autoencoder")
    events_to_plot: list[tuple[str, pd.Series]] = []
    for label, failure_id in (
        ("failure_4_reported_early_warning", TEST_FAILURE_ID),
        ("highest_score_unmatched_alarm", None),
    ):
        event = (
            _select_failure4_warning_event(alarm_events, "LSTM Autoencoder")
            if failure_id is not None
            else _select_event(
                alarm_events,
                "LSTM Autoencoder",
                failure_id=None,
            )
        )
        events_to_plot.append((label, event))

    records: list[dict[str, object]] = []
    figure, axes = plt.subplots(2, 3, figsize=(16, 8), squeeze=False)
    for row_index, (case_label, event) in enumerate(events_to_plot):
        score_index = _notification_score_index(test_scores, event)
        score_row = test_scores.loc[score_index]
        window_end = pd.Timestamp(score_row["window_end"])
        matching = np.flatnonzero(timestamps["window_end"].eq(window_end).to_numpy())
        if len(matching) != 1:
            raise ValueError(f"Cannot align LSTM score window ending {window_end}.")
        dataset_index = int(matching[0])
        window = dataset[dataset_index].numpy()
        with torch.no_grad():
            reconstructed = model.forward(window[None, ...]).cpu().numpy()[0]
        per_feature_error = ((window - reconstructed) ** 2).mean(axis=0)
        top_indices = np.argsort(per_feature_error)[::-1][:3]
        score = float(score_row["reconstruction_error"])
        notification = pd.Timestamp(event["notification_time"])
        window_start = pd.Timestamp(score_row["window_start"])
        failure_start = pd.Timestamp("2020-07-15 14:30:00")
        nearby_start = window_start - pd.Timedelta(30, unit="min")
        nearby_end = window_end + pd.Timedelta(30, unit="min")
        segment_timestamps = pd.to_datetime(frame["timestamp"])
        local_gaps = segment_timestamps.diff().dt.total_seconds()
        nearby_gap_count = int(
            ((local_gaps > float(config["max_gap_seconds"]))
             & segment_timestamps.between(nearby_start, nearby_end)).sum()
        )
        comp_index = features.index("COMP")
        lead_minutes = (
            (failure_start - notification).total_seconds() / 60.0
            if case_label == "failure_4_reported_early_warning"
            else None
        )
        for feature_index, feature in enumerate(features):
            records.append({
                "case": case_label,
                "event_id": event["event_id"],
                "alarm_start_time": event["start_time"],
                "window_start": window_start,
                "window_end_and_data_availability_time": window_end,
                "threshold": event["threshold"],
                "threshold_exceedance_time": event["threshold_exceedance_time"],
                "persistence_confirmation_time": event["persistence_confirmation_time"],
                "simulated_notification_time": notification,
                "failure_4_onset": failure_start,
                "lead_minutes_to_failure_4": lead_minutes,
                "score_at_aligned_window": score,
                "alarm_active_until": event["end_time"],
                "alarm_clear_time": event["alarm_clear_time"],
                "alarm_duration_minutes": event["alarm_duration_minutes"],
                "compressor_on_fraction": float(window[:, comp_index].mean()),
                "nearby_recording_gaps_within_30m": nearby_gap_count,
                "sensor": feature,
                "window_sensor_mean_squared_error": float(per_feature_error[feature_index]),
                "window_observed_mean": float(window[:, feature_index].mean()),
                "window_reconstructed_mean": float(reconstructed[:, feature_index].mean()),
            })
        axis_row = axes[row_index]
        for column_index, feature_index in enumerate(top_indices):
            axis = axis_row[column_index]
            axis.plot(window[:, feature_index], label="observed")
            axis.plot(reconstructed[:, feature_index], label="reconstructed")
            axis.set_title(
                f"{case_label}: {config['feature_columns'][feature_index]}\n"
                f"window MSE={per_feature_error[feature_index]:.4g}"
            )
            axis.set_xlabel("10-second observation index")
            if column_index == 0:
                axis.set_ylabel("Processed input scale")
                axis.legend()
    figure.suptitle("Causal LSTM selected-window reconstruction cases")
    figure.tight_layout()
    figure.savefig(FIGURES_OUT / "lstm_selected_window_reconstructions.png", dpi=180)
    plt.close(figure)
    pd.DataFrame(records).to_csv(
        METRICS_OUT / "lstm_failure4_case_study.csv",
        index=False,
    )
    timeline_start = pd.Timestamp("2020-07-15 13:45:00")
    timeline_end = pd.Timestamp("2020-07-15 14:40:00")
    local_events = alarm_events.loc[
        (alarm_events["model"] == "LSTM Autoencoder")
        & alarm_events["notification_time"].between(timeline_start, timeline_end)
    ].sort_values("notification_time")
    figure, axis = plt.subplots(figsize=(12, 4))
    onset = pd.Timestamp("2020-07-15 14:30:00")
    axis.axvspan(onset, timeline_end, color="firebrick", alpha=0.12, label="documented failure interval")
    for row_index, (_, event) in enumerate(local_events.iterrows()):
        notified = pd.Timestamp(event["notification_time"])
        clear_time = pd.Timestamp(event["alarm_clear_time"])
        if pd.isna(clear_time):
            clear_time = pd.Timestamp(event["end_time"])
        axis.barh(
            row_index,
            mdates.date2num(clear_time) - mdates.date2num(notified),
            left=mdates.date2num(notified),
            height=0.55,
            color="steelblue" if notified < onset else "darkorange",
        )
        axis.axvline(notified, color="steelblue" if notified < onset else "darkorange", alpha=0.55)
        axis.text(notified, row_index + 0.28, f"notify #{event['event_id']}", fontsize=8)
    axis.axvline(onset, color="firebrick", linestyle="--", label="failure onset")
    axis.set_yticks(range(len(local_events)))
    axis.set_yticklabels([f"alarm {int(event_id)}" for event_id in local_events["event_id"]])
    axis.set_xlim(timeline_start, timeline_end)
    axis.xaxis.set_major_locator(mdates.MinuteLocator(interval=5))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axis.set_xlabel("2020-07-15 local dataset timestamp")
    axis.set_title(
        "Causal LSTM notifications around failure #4\n"
        "Bars show simulated alarm-active time; inference/transport latency excluded"
    )
    axis.legend(loc="upper left", fontsize=8)
    axis.grid(axis="x", alpha=0.2)
    figure.tight_layout()
    figure.savefig(FIGURES_OUT / "lstm_failure4_notification_timeline.png", dpi=180)
    plt.close(figure)


def _write_sensor_error_figure(
    error_data: dict[str, dict[str, object]],
    config: dict[str, object],
) -> None:
    values = error_data["test"]["errors"]
    features = list(config["feature_columns"])
    means = values.mean(axis=0)
    order = np.argsort(means)
    plt.figure(figsize=(11, 6))
    plt.barh(np.asarray(features)[order], means[order])
    plt.xlabel("Mean squared reconstruction error (processed input scale)")
    plt.title("Causal LSTM test-period reconstruction error by sensor (exploratory)")
    plt.tight_layout()
    plt.savefig(FIGURES_OUT / "lstm_sensor_reconstruction_error.png", dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--events-only",
        action="store_true",
        help="Regenerate the Isolation Forest sensitivity and selected LSTM event case study.",
    )
    args = parser.parse_args()
    METRICS_OUT.mkdir(parents=True, exist_ok=True)
    FIGURES_OUT.mkdir(parents=True, exist_ok=True)
    config = json.loads((CAUSAL_LSTM / "config.json").read_text(encoding="utf-8"))
    policy = json.loads(
        (CAUSAL_METRICS / "causal_alarm_policy_config.json").read_text(encoding="utf-8")
    )
    model = LSTMAutoencoder.load(CAUSAL_LSTM)
    model.model.eval()
    events = _load_alarm_events()
    if not args.events_only:
        _write_threshold_sensitivity()
        _write_test_model_diagnostics()
        error_data = _write_lstm_sensor_analysis(model, config)
        _write_temporal_feature_redundancy(config)
    else:
        error_data = None
    _write_isolation_forest_perturbations(config, events)
    _write_failure_case_study(model, config, events)
    if error_data is not None:
        _write_sensor_error_figure(error_data, config)

    metadata = {
        "experiment_version": "model_explainability_v1",
        "source_causal_results": str(CAUSAL_METRICS.relative_to(ROOT)),
        "source_causal_data": str(CAUSAL_DATA.relative_to(ROOT)),
        "source_models": {
            "lstm": str(CAUSAL_LSTM.relative_to(ROOT)),
            "isolation_forest": str(CAUSAL_IF.relative_to(ROOT)),
        },
        "failure_labels": "company-documented failure intervals; not independently verified labels",
        "test_period_status": "retrospective exploratory; test period was previously inspected",
        "pr_auc_definition": "average precision (sklearn average_precision_score)",
        "isolation_forest_sensitivity": (
            "single-feature replacement with eligible-training medians; correlated features "
            "are broken, so results are not causal attribution"
        ),
        "operating_state": "COMP >= 0.5 indicates compressor-on descriptive grouping only",
        "threshold_sensitivity_source": "eligible validation score rows outside documented failures",
        "selected_threshold_percentile": policy["threshold_calibration"]["reference_percentile"],
        "lstm_error_space": (
            "squared error in saved causal model input space; continuous features standardized, "
            "binary state features retained as 0/1"
        ),
        "artifact_files": sorted(
            path.name for path in METRICS_OUT.iterdir() if path.is_file()
        ),
        "figure_files": sorted(
            path.name for path in FIGURES_OUT.iterdir() if path.is_file()
        ),
    }
    (METRICS_OUT / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(f"Explainability analysis saved to {METRICS_OUT}")


if __name__ == "__main__":
    main()
