import numpy as np
import pandas as pd
import pytest

from evaluation.event_detection import (
    detect_anomaly_events,
    evaluate_failure_warnings,
    failure_window_detection_flags,
    match_events_to_failures,
)
from visualization.plots import plot_event_sensor_summary


def test_detect_anomaly_events_simple_consecutive_block():
    timestamps = pd.date_range("2020-01-01 00:00:00", periods=5, freq="30s")
    predictions = [0, 1, 1, 1, 0]
    scores = [0.10, 0.80, 0.90, 0.70, 0.20]

    events = detect_anomaly_events(
        timestamps,
        predictions=predictions,
        anomaly_scores=scores,
        max_gap="0s",
        min_duration="0s",
        min_anomaly_count=1,
        model="demo",
    )

    assert len(events) == 1
    row = events.iloc[0]
    assert row["start_time"] == timestamps[1]
    assert row["end_time"] == timestamps[3]
    assert row["duration"] == pd.Timedelta(60, unit="s")
    assert row["anomaly_count"] == 3
    assert row["max_score"] == 0.90
    assert row["mean_score"] == pytest.approx(0.80)
    assert row["model"] == "demo"


def test_detect_anomaly_events_separated_events():
    timestamps = pd.date_range("2020-01-01 00:00:00", periods=6, freq="30s")
    predictions = [0, 1, 1, 0, 1, 0]

    events = detect_anomaly_events(
        timestamps,
        predictions=predictions,
        anomaly_scores=[0.1, 0.7, 0.8, 0.1, 0.6, 0.2],
        max_gap="0s",
        min_duration="0s",
        min_anomaly_count=1,
    )

    assert len(events) == 2
    assert events.iloc[0]["anomaly_count"] == 2
    assert events.iloc[1]["anomaly_count"] == 1


def test_detect_anomaly_events_merge_nearby_gap():
    timestamps = pd.to_datetime([
        "2020-01-01 00:00:00",
        "2020-01-01 00:30:00",
        "2020-01-01 01:00:00",
        "2020-01-01 01:30:00",
        "2020-01-01 02:00:00",
    ])
    predictions = [1, 0, 1, 1, 0]

    events = detect_anomaly_events(
        timestamps,
        predictions=predictions,
        anomaly_scores=[0.7, 0.1, 0.8, 0.9, 0.1],
        max_gap="90min",
        min_duration="0s",
        min_anomaly_count=1,
    )

    assert len(events) == 1
    assert events.iloc[0]["start_time"] == timestamps[0]
    assert events.iloc[0]["end_time"] == timestamps[3]
    assert events.iloc[0]["anomaly_count"] == 3


def test_detect_anomaly_events_min_duration_filtering():
    timestamps = pd.date_range("2020-01-01 00:00:00", periods=3, freq="30s")
    predictions = [1, 0, 1]

    events = detect_anomaly_events(
        timestamps,
        predictions=predictions,
        anomaly_scores=[0.8, 0.1, 0.7],
        max_gap="0s",
        min_duration="60s",
        min_anomaly_count=1,
    )

    assert events.empty


def test_match_events_to_failures_overlap_rule():
    timestamps = pd.date_range("2020-01-01 00:05:00", periods=4, freq="300s")
    predictions = [0, 1, 1, 0]
    events = detect_anomaly_events(
        timestamps,
        predictions=predictions,
        anomaly_scores=[0.1, 0.8, 0.9, 0.1],
        max_gap="0s",
        min_duration="0s",
        min_anomaly_count=1,
    )

    failure_windows = [(pd.Timestamp("2020-01-01 00:10:00"), pd.Timestamp("2020-01-01 00:20:00"))]
    matches = match_events_to_failures(events, failure_windows, match_rule="overlap")

    assert bool(matches.iloc[0]["detected"]) is True
    assert matches.iloc[0]["matched_failure_id"] == 0

    non_overlap_events = pd.DataFrame([
        {
            "event_id": 1,
            "start_time": pd.Timestamp("2020-01-01 00:30:00"),
            "end_time": pd.Timestamp("2020-01-01 00:35:00"),
            "duration": pd.Timedelta(5, unit="m"),
            "anomaly_count": 2,
            "max_score": 0.7,
            "mean_score": 0.6,
            "model": "demo",
        }
    ])
    non_overlap = match_events_to_failures(non_overlap_events, failure_windows, match_rule="overlap")
    assert bool(non_overlap.iloc[0]["detected"]) is False


def test_failure_window_flags_use_predictions_and_mark_unobserved_failures():
    timestamps = pd.date_range("2020-01-01 00:00:00", periods=3, freq="30s")
    flags = failure_window_detection_flags(
        timestamps,
        predictions=np.array([0, 1, 1]),
        scores=np.array([0.1, 0.8, 0.9]),
        failure_windows=[
            {
                "id": "test",
                "start": "2020-01-01 00:00:30",
                "end": "2020-01-01 00:01:00",
            },
            {
                "id": "outside",
                "start": "2020-01-02 00:00:00",
                "end": "2020-01-02 01:00:00",
            },
        ],
    )

    assert flags == {
        "failure_test_detected": True,
        "failure_outside_detected": None,
    }


def test_plot_event_sensor_summary_handles_misaligned_scores():
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2020-01-01 00:00:00", periods=12, freq="30s"),
            "sensor_a": np.linspace(0.0, 1.0, 12),
            "sensor_b": np.linspace(1.0, 2.0, 12),
        }
    )
    timestamps = df["timestamp"]
    score_series = np.linspace(0.1, 1.0, 20)
    sensor_contributions = pd.DataFrame([
        {"event_id": 1, "sensor": "sensor_a", "average_error": 0.8, "maximum_error": 1.2, "rank": 1},
        {"event_id": 1, "sensor": "sensor_b", "average_error": 0.4, "maximum_error": 0.7, "rank": 2},
    ])

    fig = plot_event_sensor_summary(
        df,
        timestamps,
        score_series,
        sensor_contributions,
        event_id=1,
        event_start="2020-01-01 00:00:00",
        event_end="2020-01-01 00:05:00",
    )

    assert fig is not None
    assert len(fig.axes) == 2


def test_evaluate_failure_warnings_separates_early_and_post_onset():
    events = pd.DataFrame([
        {
            "event_id": 1,
            "first_alert_time": pd.Timestamp("2020-01-01 09:50:00"),
            "notification_issued": True,
        },
        {
            "event_id": 2,
            "first_alert_time": pd.Timestamp("2020-01-01 10:05:00"),
            "notification_issued": True,
        },
        {
            "event_id": 3,
            "first_alert_time": pd.Timestamp("2020-01-02 12:00:00"),
            "notification_issued": True,
        },
    ])
    failures = [
        {
            "id": 1,
            "start": "2020-01-01 10:00:00",
            "end": "2020-01-01 11:00:00",
        },
        {
            "id": 2,
            "start": "2020-01-02 10:00:00",
            "end": "2020-01-02 11:00:00",
        },
    ]

    failure_evaluation, unmatched = evaluate_failure_warnings(
        events,
        failures,
        warning_horizon_minutes=30,
    )

    assert failure_evaluation.iloc[0]["status"] == "valid_early_warning"
    assert (
        failure_evaluation.iloc[0][
            "signed_warning_lead_or_detection_delay_minutes"
        ]
        == -10.0
    )
    assert failure_evaluation.iloc[1]["status"] == "missed"
    assert set(unmatched["event_id"]) == {2, 3}


def test_failure_warning_horizon_includes_exact_boundary_only():
    failure = {
        "id": "boundary",
        "start": "2020-01-01 10:00:00",
        "end": "2020-01-01 10:30:00",
    }
    events = pd.DataFrame([
        {
            "event_id": 1,
            "notification_time": pd.Timestamp("2020-01-01 09:30:00"),
            "first_alert_time": pd.Timestamp("2020-01-01 09:29:59"),
            "notification_issued": True,
        }
    ])

    failure_evaluation, unmatched = evaluate_failure_warnings(
        events,
        [failure],
        warning_horizon_minutes=30,
    )

    assert failure_evaluation.iloc[0]["status"] == "valid_early_warning"
    assert failure_evaluation.iloc[0]["notification_time"] == pd.Timestamp(
        "2020-01-01 09:30:00"
    )
    assert unmatched.empty
