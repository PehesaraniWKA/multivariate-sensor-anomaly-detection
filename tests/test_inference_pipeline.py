from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from inference.exports import build_download_payloads
from inference.pipeline import (
    InferenceValidationError,
    read_uploaded_sensor_csv,
    run_inference,
)
from inference.registry import InferenceModelSpec, LoadedModelArtifacts


FEATURES = (
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
)
CONTINUOUS = FEATURES[:7]
STATES = FEATURES[7:]


class FakeIsolationForest:
    def anomaly_score(self, frame: pd.DataFrame) -> np.ndarray:
        return frame["TP2"].abs().to_numpy(dtype=float)


def make_spec(*, threshold: float = 0.1) -> InferenceModelSpec:
    return InferenceModelSpec(
        model_id="test_isolation_forest",
        display_name="Test Isolation Forest",
        model_type="isolation_forest",
        version="test_v1",
        role="recommended_primary",
        artifact_path=Path("."),
        threshold=threshold,
        threshold_source="fixture",
        raw_feature_schema=FEATURES,
        model_feature_schema=FEATURES,
        continuous_features=CONTINUOUS,
        state_features=STATES,
        scaled_features=("TP2",),
        scaler_parameters={"TP2": {"mean": 0.0, "scale": 1.0}},
        resampling_rule="10s",
        max_contiguous_gap_seconds=60.0,
        window_size=60,
        stride=6,
        alarm_policy={
            "window_size": 60,
            "stride": 6,
            "recording_gap_break_seconds": 60.0,
            "min_anomalous_windows": 1,
            "bridge_normal_windows": 1,
            "cooldown_minutes": 5.0,
            "warning_horizon_minutes": 30.0,
        },
        training_dataset_version="test_data",
        evaluation_protocol="deterministic test fixture",
        known_limitations="synthetic test only",
        model_config={},
        threshold_metadata={"source": "test fixture"},
    )


def make_raw(
    n_rows: int = 80,
    *,
    start: str = "2020-07-15 00:00:00",
    value_shift: float = 1.0,
) -> pd.DataFrame:
    positions = np.arange(n_rows)
    frame = pd.DataFrame({
        "timestamp": pd.date_range(start, periods=n_rows, freq="10s"),
    })
    for index, feature in enumerate(CONTINUOUS):
        frame[feature] = value_shift + np.sin(positions / 7.0 + index)
    for index, feature in enumerate(STATES):
        frame[feature] = ((positions // (index + 2)) % 2).astype(int)
    return frame


def run_fake_inference(raw: pd.DataFrame, *, threshold: float = 0.1):
    return run_inference(
        raw,
        make_spec(threshold=threshold),
        LoadedModelArtifacts(FakeIsolationForest()),
        source_filename="fixture.csv",
    )


def test_uploaded_csv_reader_accepts_csv_and_rejects_unsupported_or_oversized():
    content = b"timestamp,TP2\n2020-01-01 00:00:00,1.0\n"

    frame = read_uploaded_sensor_csv(content, filename="sensors.csv")

    assert frame.loc[0, "TP2"] == 1.0
    with pytest.raises(InferenceValidationError, match="\\.csv"):
        read_uploaded_sensor_csv(content, filename="sensors.exe")
    with pytest.raises(InferenceValidationError, match="upload limit"):
        read_uploaded_sensor_csv(
            content,
            filename="sensors.csv",
            max_upload_bytes=2,
        )


def test_inference_reports_duplicates_missing_values_gaps_and_frozen_scaling():
    raw = make_raw(80)
    raw.loc[1, "TP2"] = 3.0
    duplicate = raw.iloc[[1]].copy()
    duplicate["TP2"] = 5.0
    raw = pd.concat([raw, duplicate], ignore_index=True)

    result = run_fake_inference(raw)

    assert result.metadata["duplicate_timestamp_count"] == 1
    assert result.metadata["processed_observations"] == 80
    assert result.metadata["eligible_windows"] == 4
    expected_mean = (3.0 + 5.0) / 2.0
    assert result.processed_data.loc[1, "TP2"] == pytest.approx(expected_mean)
    assert result.metadata["preprocessing_mode"].startswith("causal")
    assert result.metadata["notification_count"] == int(
        result.events["notification_issued"].sum()
    )
    assert "failure" not in result.events.columns


def test_inference_rejects_missing_sensors_invalid_timestamps_and_state_values():
    raw = make_raw()
    with pytest.raises(InferenceValidationError, match="Required"):
        run_fake_inference(raw.drop(columns=["TP3"]))

    invalid_time = raw.copy()
    invalid_time["timestamp"] = invalid_time["timestamp"].astype(object)
    invalid_time.loc[0, "timestamp"] = "not-a-time"
    with pytest.raises(InferenceValidationError, match="invalid timestamp"):
        run_fake_inference(invalid_time)

    invalid_state = raw.copy()
    invalid_state.loc[0, "COMP"] = 2
    with pytest.raises(InferenceValidationError, match="non-binary"):
        run_fake_inference(invalid_state)

    invalid_numeric = raw.copy()
    invalid_numeric["TP2"] = invalid_numeric["TP2"].astype(object)
    invalid_numeric.loc[0, "TP2"] = "not numeric"
    with pytest.raises(InferenceValidationError, match="Non-numeric"):
        run_fake_inference(invalid_numeric)


def test_insufficient_context_and_recording_gaps_do_not_create_cross_gap_windows():
    short_result = run_fake_inference(make_raw(59))
    assert short_result.scores.empty
    assert short_result.metadata["insufficient_context"] is True
    assert short_result.metadata["eligible_windows"] == 0

    first = make_raw(40)
    second = make_raw(
        40,
        start=str(
            first["timestamp"].iloc[-1] + pd.Timedelta(5, unit="min")
        ),
    )
    gap_result = run_fake_inference(pd.concat([first, second], ignore_index=True))
    assert gap_result.metadata["recording_gap_count"] == 1
    assert gap_result.scores.empty


def test_future_data_changes_do_not_change_pre_cutoff_scores_or_notifications():
    raw = make_raw(150, value_shift=0.25)
    cutoff = raw.loc[99, "timestamp"]
    changed_future = raw.copy()
    changed_future.loc[100:, "TP2"] = 100.0
    changed_future.loc[100:, "Motor_current"] = -100.0

    original_result = run_fake_inference(raw, threshold=0.5)
    changed_result = run_fake_inference(changed_future, threshold=0.5)

    original_scores = original_result.scores.loc[
        original_result.scores["window_end"] <= cutoff
    ]
    changed_scores = changed_result.scores.loc[
        changed_result.scores["window_end"] <= cutoff
    ]
    pd.testing.assert_frame_equal(
        original_scores.reset_index(drop=True),
        changed_scores.reset_index(drop=True),
    )
    original_notifications = original_result.events.loc[
        original_result.events["notification_time"] <= cutoff,
        "notification_time",
    ].reset_index(drop=True)
    changed_notifications = changed_result.events.loc[
        changed_result.events["notification_time"] <= cutoff,
        "notification_time",
    ].reset_index(drop=True)
    pd.testing.assert_series_equal(original_notifications, changed_notifications)


def test_inference_is_reproducible_and_exports_score_alarm_and_metadata_files():
    raw = make_raw()
    first = run_fake_inference(raw)
    second = run_fake_inference(raw)
    pd.testing.assert_frame_equal(first.scores, second.scores)
    pd.testing.assert_frame_equal(first.events, second.events)

    payloads = build_download_payloads(first)
    assert {"scores", "events", "metadata", "summary"} <= set(payloads)
    assert payloads["scores"].filename == "anomaly_scores.csv"
    assert payloads["events"].filename == "alarm_events.csv"
    assert "not confirmed equipment failures" in payloads["summary"].data
    assert "failure diagnosis" not in payloads["metadata"].data.lower()
