"""Causal preprocessing and frozen-model inference for offline sensor data."""

from __future__ import annotations

from io import BytesIO
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data.preprocessing import prepare_causal_time_series_split
from data.window_dataset import WindowDataset
from features.temporal_features import extract_temporal_features
from evaluation.alarm_policy import build_alarm_events
from models.isolation_forest import IsolationForestBaseline
from models.lstm_autoencoder import LSTMAutoencoder

from .registry import InferenceModelSpec, LoadedModelArtifacts


TIMESTAMP_COLUMN = "timestamp"
MAX_INPUT_ROWS = 2_000_000
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
SCORE_COLUMNS = {
    "isolation_forest": "anomaly_score",
    "temporal_isolation_forest": "anomaly_score",
    "lstm_autoencoder": "reconstruction_error",
}


class InferenceValidationError(ValueError):
    """Raised when an uploaded sensor frame cannot be scored safely."""


@dataclass
class InferenceResult:
    """Inference tables and provenance for one uploaded raw sensor file."""

    scores: pd.DataFrame
    events: pd.DataFrame
    sensor_contributions: pd.DataFrame
    processed_data: pd.DataFrame
    raw_data: pd.DataFrame
    metadata: dict[str, Any]


def read_uploaded_sensor_csv(
    content: bytes,
    *,
    filename: str,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
) -> pd.DataFrame:
    """Parse an uploaded CSV within bounded size and row limits."""
    if not filename.lower().endswith(".csv"):
        raise InferenceValidationError("Unsupported input file; upload a .csv file.")
    if not content:
        raise InferenceValidationError("The uploaded CSV is empty.")
    if len(content) > max_upload_bytes:
        raise InferenceValidationError(
            f"File is {len(content):,} bytes; the upload limit is "
            f"{max_upload_bytes:,} bytes."
        )
    try:
        frame = pd.read_csv(BytesIO(content))
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise InferenceValidationError(
            f"Could not parse {filename} as a valid CSV: {error}"
        ) from error
    if len(frame) > MAX_INPUT_ROWS:
        raise InferenceValidationError(
            f"Input has {len(frame):,} rows; the maximum supported size is "
            f"{MAX_INPUT_ROWS:,}."
        )
    return frame


def _validate_raw_frame(
    raw_data: pd.DataFrame,
    spec: InferenceModelSpec,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not isinstance(raw_data, pd.DataFrame):
        raise InferenceValidationError("Input must be a pandas DataFrame.")
    if raw_data.empty:
        raise InferenceValidationError("The uploaded CSV contains no observations.")
    if len(raw_data) > MAX_INPUT_ROWS:
        raise InferenceValidationError(
            f"Input has {len(raw_data):,} rows; the maximum supported size is "
            f"{MAX_INPUT_ROWS:,}."
        )

    required = {TIMESTAMP_COLUMN, *spec.raw_feature_schema}
    missing_columns = sorted(required.difference(raw_data.columns))
    if missing_columns:
        raise InferenceValidationError(
            "Required timestamp or sensor columns are missing: "
            + ", ".join(missing_columns)
        )
    if pd.api.types.is_numeric_dtype(raw_data[TIMESTAMP_COLUMN]):
        raise InferenceValidationError(
            "The timestamp column must contain parseable date/time values, not numeric values."
        )

    frame = raw_data.loc[:, [TIMESTAMP_COLUMN, *spec.raw_feature_schema]].copy()
    parsed_timestamps = pd.to_datetime(
        frame[TIMESTAMP_COLUMN],
        errors="coerce",
        format="mixed",
    )
    invalid_timestamps = int(parsed_timestamps.isna().sum())
    if invalid_timestamps:
        raise InferenceValidationError(
            f"Found {invalid_timestamps} invalid timestamp value(s)."
        )
    original_ordered = bool(parsed_timestamps.is_monotonic_increasing)
    out_of_order_count = int(parsed_timestamps.diff().lt(pd.Timedelta(0)).sum())
    duplicate_timestamps = int(parsed_timestamps.duplicated().sum())
    frame[TIMESTAMP_COLUMN] = parsed_timestamps

    missing_values: dict[str, int] = {}
    invalid_values: dict[str, int] = {}
    for feature in spec.raw_feature_schema:
        original = frame[feature]
        converted = pd.to_numeric(original, errors="coerce")
        invalid_count = int((original.notna() & converted.isna()).sum())
        if invalid_count:
            invalid_values[feature] = invalid_count
            continue
        values = converted.to_numpy(dtype=float, na_value=np.nan)
        infinite_count = int(np.isinf(values).sum())
        if infinite_count:
            invalid_values[feature] = infinite_count
            continue
        if feature in spec.state_features:
            observed = converted.dropna()
            invalid_binary = observed.loc[~observed.isin([0, 1])]
            if not invalid_binary.empty:
                invalid_values[feature] = int(len(invalid_binary))
                continue
        frame[feature] = converted
        missing_values[feature] = int(converted.isna().sum())
    if invalid_values:
        details = ", ".join(
            f"{name}: {count}" for name, count in sorted(invalid_values.items())
        )
        raise InferenceValidationError(
            "Non-numeric, infinite, or non-binary sensor values were found "
            f"({details}). No values were silently coerced."
        )

    frame = frame.sort_values(TIMESTAMP_COLUMN, kind="stable").reset_index(drop=True)
    unique_timestamps = frame[TIMESTAMP_COLUMN].drop_duplicates().sort_values()
    raw_gaps = unique_timestamps.diff().dt.total_seconds()
    recording_gaps = int(raw_gaps.gt(spec.max_contiguous_gap_seconds).sum())
    diagnostics = {
        "input_observations": int(len(frame)),
        "required_sensors": list(spec.raw_feature_schema),
        "available_sensors": [
            feature for feature in spec.raw_feature_schema if feature in raw_data
        ],
        "raw_missing_values": missing_values,
        "raw_missing_value_count": int(sum(missing_values.values())),
        "duplicate_timestamp_count": duplicate_timestamps,
        "original_timestamps_ordered": original_ordered,
        "out_of_order_timestamp_count": out_of_order_count,
        "recording_gap_count": recording_gaps,
        "raw_period_start": frame[TIMESTAMP_COLUMN].min().isoformat(),
        "raw_period_end": frame[TIMESTAMP_COLUMN].max().isoformat(),
    }
    return frame, diagnostics


def _apply_frozen_scaling(
    processed: pd.DataFrame,
    spec: InferenceModelSpec,
) -> pd.DataFrame:
    scaled = processed.copy()
    for feature in spec.scaled_features:
        if feature not in spec.scaler_parameters:
            raise InferenceValidationError(
                f"Frozen scaler parameters are missing for {feature}."
            )
        parameters = spec.scaler_parameters[feature]
        mean = float(parameters["mean"])
        scale = float(parameters["scale"])
        if not np.isfinite(mean) or not np.isfinite(scale) or scale <= 0:
            raise InferenceValidationError(
                f"Frozen scaler parameters are invalid for {feature}."
            )
        scaled[feature] = (scaled[feature] - mean) / scale

    for feature in spec.state_features:
        if not scaled[feature].isin([0, 1]).all():
            raise InferenceValidationError(
                f"Causal preprocessing produced a non-binary value in {feature}."
            )
    if not np.isfinite(
        scaled.loc[:, spec.raw_feature_schema].to_numpy(dtype=float)
    ).all():
        raise InferenceValidationError(
            "Causal preprocessing produced non-finite sensor values."
        )
    return scaled


def _score_isolation_forest(
    processed: pd.DataFrame,
    spec: InferenceModelSpec,
    model: IsolationForestBaseline,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dataset = WindowDataset(
        processed,
        feature_columns=list(spec.raw_feature_schema),
        timestamp_column=TIMESTAMP_COLUMN,
        window_size=spec.window_size,
        stride=spec.stride,
        max_gap_seconds=spec.max_contiguous_gap_seconds,
    )
    if not len(dataset):
        return pd.DataFrame(columns=["window_start", "window_end", "anomaly_score"]), pd.DataFrame()
    row_scores = model.anomaly_score(
        processed.loc[:, spec.raw_feature_schema]
    )
    starts = np.asarray(dataset.valid_start_indices, dtype=np.int64)
    score_windows = np.lib.stride_tricks.sliding_window_view(
        np.asarray(row_scores, dtype=float),
        spec.window_size,
    )[starts].mean(axis=1)
    timestamps = dataset.get_window_timestamps()
    timestamps["anomaly_score"] = score_windows
    return timestamps, pd.DataFrame()


def _score_temporal_isolation_forest(
    processed: pd.DataFrame,
    spec: InferenceModelSpec,
    artifacts: LoadedModelArtifacts,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    features, timestamps = extract_temporal_features(
        processed,
        continuous_features=spec.continuous_features,
        state_features=spec.state_features,
        timestamp_column=TIMESTAMP_COLUMN,
        window_size=spec.window_size,
        stride=spec.stride,
        max_gap_seconds=spec.max_contiguous_gap_seconds,
    )
    if features.empty:
        return pd.DataFrame(columns=["window_start", "window_end", "anomaly_score"]), pd.DataFrame()
    if tuple(features.columns) != artifacts.temporal_feature_schema:
        raise InferenceValidationError(
            "Generated temporal feature order differs from the frozen scaler/model."
        )
    matrix = artifacts.temporal_scaler.transform(
        features.to_numpy(dtype=float)
    )
    score_frame = timestamps.copy()
    score_frame["anomaly_score"] = artifacts.model.anomaly_score(
        pd.DataFrame(matrix, columns=artifacts.temporal_feature_schema)
    )
    return score_frame, pd.DataFrame()


def _score_lstm(
    processed: pd.DataFrame,
    spec: InferenceModelSpec,
    model: LSTMAutoencoder,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dataset = WindowDataset(
        processed,
        feature_columns=list(spec.raw_feature_schema),
        timestamp_column=TIMESTAMP_COLUMN,
        window_size=spec.window_size,
        stride=spec.stride,
        max_gap_seconds=spec.max_contiguous_gap_seconds,
    )
    score_column = SCORE_COLUMNS[spec.model_type]
    if not len(dataset):
        return pd.DataFrame(columns=["window_start", "window_end", score_column]), pd.DataFrame()

    batch_size = int(model.config["batch_size"])
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    scores: list[np.ndarray] = []
    contribution_rows: list[pd.DataFrame] = []
    window_timestamps = dataset.get_window_timestamps()
    score_offset = 0
    feature_weights = (
        model.feature_weights.detach().cpu().numpy()
        if model.feature_weights is not None
        else np.ones(len(spec.raw_feature_schema), dtype=float)
    )
    model.model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(model.device)
            reconstructed = model.model(batch)
            squared_errors = (batch - reconstructed) ** 2
            weighted_errors = squared_errors * torch.as_tensor(
                feature_weights,
                dtype=squared_errors.dtype,
                device=squared_errors.device,
            ).view(1, 1, -1)
            batch_scores = weighted_errors.mean(dim=(1, 2)).cpu().numpy()
            scores.append(batch_scores)

            exceedances = np.flatnonzero(batch_scores >= spec.threshold)
            if len(exceedances):
                per_feature = weighted_errors.mean(dim=1).cpu().numpy()
                timestamp_frame = window_timestamps.iloc[
                    score_offset + exceedances
                ]
                for local_index, timestamp_row in zip(exceedances, timestamp_frame.itertuples(index=False)):
                    contributions = per_feature[local_index]
                    contribution_rows.append(pd.DataFrame({
                        "window_start": timestamp_row.window_start,
                        "window_end": timestamp_row.window_end,
                        "sensor": spec.raw_feature_schema,
                        "mean_squared_error": (
                            contributions / feature_weights
                        ).astype(float),
                        "weighted_score_contribution": (
                            contributions / len(spec.raw_feature_schema)
                        ).astype(float),
                        "relative_contribution": (
                            contributions / max(float(contributions.sum()), 1e-12)
                        ).astype(float),
                    }))
            score_offset += len(batch_scores)

    window_timestamps[score_column] = np.concatenate(scores)
    contributions_frame = (
        pd.concat(contribution_rows, ignore_index=True)
        if contribution_rows
        else pd.DataFrame(columns=[
            "window_start",
            "window_end",
            "sensor",
            "mean_squared_error",
            "weighted_score_contribution",
            "relative_contribution",
        ])
    )
    return window_timestamps, contributions_frame


def run_inference(
    raw_data: pd.DataFrame,
    spec: InferenceModelSpec,
    artifacts: LoadedModelArtifacts,
    *,
    source_filename: str = "in-memory.csv",
) -> InferenceResult:
    """Score compatible raw observations using frozen causal-v1 artifacts only."""
    started = time.perf_counter()
    raw_frame, diagnostics = _validate_raw_frame(raw_data, spec)
    causal = prepare_causal_time_series_split(
        raw_frame,
        timestamp_column=TIMESTAMP_COLUMN,
        continuous_columns=spec.continuous_features,
        state_columns=spec.state_features,
        max_gap_seconds=spec.max_contiguous_gap_seconds,
        resampling_rule=spec.resampling_rule,
        missing_value_strategy="forward_fill",
    )
    if causal.empty:
        raise InferenceValidationError(
            "Causal preprocessing produced no usable observations."
        )
    if causal[TIMESTAMP_COLUMN].duplicated().any():
        raise InferenceValidationError(
            "Causal preprocessing produced duplicate timestamps."
        )
    processed = _apply_frozen_scaling(causal, spec)

    if spec.model_type == "isolation_forest":
        scores, contributions = _score_isolation_forest(
            processed,
            spec,
            artifacts.model,
        )
    elif spec.model_type == "temporal_isolation_forest":
        scores, contributions = _score_temporal_isolation_forest(
            processed,
            spec,
            artifacts,
        )
    elif spec.model_type == "lstm_autoencoder":
        scores, contributions = _score_lstm(
            processed,
            spec,
            artifacts.model,
        )
    else:
        raise InferenceValidationError(
            f"Unsupported registered model type: {spec.model_type}."
        )

    score_column = SCORE_COLUMNS[spec.model_type]
    candidate_windows = max(
        0,
        (len(processed) - spec.window_size) // spec.stride + 1,
    )
    eligible_windows = len(scores)
    scores["threshold"] = spec.threshold
    scores["threshold_exceeded"] = (
        scores[score_column].to_numpy(dtype=float) >= spec.threshold
    )
    if scores.empty:
        events = pd.DataFrame(columns=[
            "event_id",
            "start_time",
            "first_alert_time",
            "notification_time",
            "end_time",
            "alarm_clear_time",
            "alarm_duration_minutes",
            "notification_issued",
        ])
        scores["alarm_active"] = pd.Series(dtype=bool)
    else:
        events, alarm_active = build_alarm_events(
            scores,
            scores["threshold_exceeded"].to_numpy(dtype=bool),
            min_anomalous_windows=int(spec.alarm_policy["min_anomalous_windows"]),
            bridge_normal_windows=int(spec.alarm_policy["bridge_normal_windows"]),
            cooldown_minutes=float(spec.alarm_policy["cooldown_minutes"]),
            max_start_gap_seconds=float(
                spec.alarm_policy["recording_gap_break_seconds"]
            ),
            score_column=score_column,
        )
        scores["alarm_active"] = alarm_active
        events["model_id"] = spec.model_id
        events["model_version"] = spec.version
        events["threshold"] = spec.threshold
        events["notification_semantics"] = (
            "Simulated at the window-end/data-availability timestamp; "
            "compute and transport latency excluded."
        )

    diagnostics.update({
        "uploaded_file": source_filename,
        "processed_observations": int(len(processed)),
        "processed_period_start": processed[TIMESTAMP_COLUMN].min().isoformat(),
        "processed_period_end": processed[TIMESTAMP_COLUMN].max().isoformat(),
        "candidate_windows": int(candidate_windows),
        "eligible_windows": int(eligible_windows),
        "inference_coverage": (
            float(eligible_windows / candidate_windows)
            if candidate_windows
            else 0.0
        ),
        "insufficient_context": eligible_windows == 0,
        "model_id": spec.model_id,
        "model_display_name": spec.display_name,
        "model_version": spec.version,
        "model_role": spec.role,
        "threshold": spec.threshold,
        "threshold_source": spec.threshold_source,
        "alarm_policy": spec.alarm_policy,
        "preprocessing_mode": "causal backward-as-of resampling and within-segment forward-fill",
        "notification_count": int(events["notification_issued"].fillna(False).sum())
        if "notification_issued" in events
        else 0,
        "execution_time_utc": datetime.now(timezone.utc).isoformat(),
        "inference_seconds": float(time.perf_counter() - started),
        "inference_runtime_settings": (
            {
                "scikit_learn_n_jobs": getattr(
                    getattr(artifacts.model, "model", None),
                    "n_jobs",
                    None,
                ),
            }
            if spec.model_type in {
                "isolation_forest",
                "temporal_isolation_forest",
            }
            else {
                "pytorch_device": str(artifacts.model.device),
                "dataloader_workers": 0,
            }
        ),
        "test_period_warning": (
            "Evaluation evidence is limited and the previously inspected test "
            "period is exploratory; this upload has no ground-truth labels."
        ),
        "notification_timing_note": (
            "Notification time is simulated at the end of the persistence-confirming "
            "window. Model computation, network transport, and actuator latency "
            "are not included."
        ),
    })
    return InferenceResult(
        scores=scores,
        events=events,
        sensor_contributions=contributions,
        processed_data=processed,
        raw_data=raw_frame,
        metadata=diagnostics,
    )
