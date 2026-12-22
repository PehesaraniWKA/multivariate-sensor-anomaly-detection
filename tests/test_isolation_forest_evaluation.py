import numpy as np
import pandas as pd

from scripts.evaluate_isolation_forest import (
    MATCHED_COMPARISON_POLICY,
    _find_policy_row,
    _hydrate_lstm_policy_metadata,
    _normal_validation_thresholds,
    _select_validation_policy,
    _window_score_frame,
)


def test_window_scores_use_lstm_aligned_windows_without_crossing_gaps():
    data = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2020-01-01 00:00:00",
            "2020-01-01 00:00:10",
            "2020-01-01 00:00:20",
            "2020-01-01 00:05:00",
            "2020-01-01 00:05:10",
            "2020-01-01 00:05:20",
        ]),
    })

    scores = _window_score_frame(
        data,
        np.arange(6, dtype=float),
        window_size=3,
        stride=1,
        max_gap_seconds=60,
    )

    assert scores["window_start"].tolist() == [
        pd.Timestamp("2020-01-01 00:00:00"),
        pd.Timestamp("2020-01-01 00:05:00"),
    ]
    assert scores["anomaly_score"].tolist() == [1.0, 4.0]


def test_thresholds_exclude_validation_windows_overlapping_failures():
    scores = pd.DataFrame({
        "window_start": pd.to_datetime([
            "2020-01-01 00:00:00",
            "2020-01-01 01:00:00",
            "2020-01-02 00:00:00",
        ]),
        "window_end": pd.to_datetime([
            "2020-01-01 00:10:00",
            "2020-01-01 01:10:00",
            "2020-01-02 00:10:00",
        ]),
        "anomaly_score": [0.0, 2.0, 100.0],
    })

    thresholds, failure_mask = _normal_validation_thresholds(
        scores,
        percentiles=[50],
        failure_windows=[{
            "id": "test",
            "start": "2020-01-02 00:05:00",
            "end": "2020-01-02 00:20:00",
        }],
        score_column="anomaly_score",
    )

    assert failure_mask.tolist() == [False, False, True]
    assert thresholds[50.0] == 1.0


def test_validation_policy_selection_ignores_test_metrics():
    policies = pd.DataFrame([
        {
            "normal_validation_percentile": 95,
            "min_anomalous_windows": 1,
            "bridge_normal_windows": 0,
            "cooldown_minutes": 0,
            "validation_normal_unmatched_alarm_events_per_24h": 4.0,
            "validation_failure_3_detected": True,
            "validation_point_recall": 0.5,
            "validation_event_recall": 1.0,
            "test_point_recall": 1.0,
        },
        {
            "normal_validation_percentile": 99,
            "min_anomalous_windows": 1,
            "bridge_normal_windows": 1,
            "cooldown_minutes": 0,
            "validation_normal_unmatched_alarm_events_per_24h": 6.0,
            "validation_failure_3_detected": True,
            "validation_point_recall": 0.9,
            "validation_event_recall": 1.0,
            "test_point_recall": 0.0,
        },
        {
            "normal_validation_percentile": 97,
            "min_anomalous_windows": 2,
            "bridge_normal_windows": 1,
            "cooldown_minutes": 5,
            "validation_normal_unmatched_alarm_events_per_24h": 3.0,
            "validation_failure_3_detected": True,
            "validation_point_recall": 0.3,
            "validation_event_recall": 1.0,
            "test_point_recall": 1.0,
        },
    ])

    selected = _select_validation_policy(policies, unmatched_alarm_budget=5)

    assert selected["normal_validation_percentile"] == 95
    assert selected["validation_point_recall"] == 0.5


def test_matched_comparison_uses_exact_five_minute_policy_row():
    matched_policy = {
        **MATCHED_COMPARISON_POLICY,
        "window_size": 60,
        "stride": 6,
    }
    policies = pd.DataFrame([
        {
            **matched_policy,
            "validation_point_recall": 0.00669,
        },
        {
            **matched_policy,
            "cooldown_minutes": 0.0,
            "validation_point_recall": 0.00669,
        },
        {
            **matched_policy,
            "window_size": 30,
            "validation_point_recall": 1.0,
        },
        {
            **matched_policy,
            "stride": 1,
            "validation_point_recall": 1.0,
        },
    ])

    selected = _find_policy_row(
        policies,
        matched_policy,
        model_name="test model",
    )

    assert selected["cooldown_minutes"] == 5.0
    assert selected["window_size"] == 60
    assert selected["validation_point_recall"] == 0.00669


def test_legacy_lstm_policy_metadata_uses_saved_gap_and_model_dimensions():
    policies = pd.DataFrame({
        "normal_validation_percentile": [99.0],
        "recording_gap_break_seconds": [360.0],
    })

    normalized, gap_seconds = _hydrate_lstm_policy_metadata(
        policies,
        {"window_size": 60, "stride": 6},
        fallback_gap_seconds=60.0,
    )

    assert normalized.loc[0, "window_size"] == 60
    assert normalized.loc[0, "stride"] == 6
    assert gap_seconds == 360.0
    row = _find_policy_row(
        normalized,
        {
            "normal_validation_percentile": 99.0,
            "window_size": 60,
            "stride": 6,
            "recording_gap_break_seconds": gap_seconds,
        },
        model_name="legacy LSTM",
    )
    assert row["recording_gap_break_seconds"] == 360.0
