from datetime import timedelta

import numpy as np
import pandas as pd

from scripts.evaluate_lstm_alarm_policies import (
    _build_alarm_events,
    _failure_event_metrics,
)


def _scores(start_times):
    starts = pd.to_datetime(start_times)
    return pd.DataFrame({
        "window_start": starts,
        "window_end": starts + timedelta(minutes=10),
        "reconstruction_error": np.arange(len(starts), dtype=float) + 1,
    })


def test_persistence_bridges_one_normal_window_and_marks_alarm_active():
    scores = _scores([
        "2020-01-01 00:00:00",
        "2020-01-01 00:01:00",
        "2020-01-01 00:02:00",
        "2020-01-01 00:03:00",
    ])

    events, active = _build_alarm_events(
        scores,
        np.array([True, False, True, False]),
        min_anomalous_windows=2,
        bridge_normal_windows=1,
        cooldown_minutes=0,
        max_start_gap_seconds=360,
    )

    assert len(events) == 1
    assert events.iloc[0]["anomalous_windows"] == 2
    assert events.iloc[0]["bridged_normal_windows"] == 1
    assert events.iloc[0]["first_alert_time"] == scores.iloc[2]["window_end"]
    assert active.tolist() == [False, False, True, True]


def test_failure_is_not_detected_when_persistence_triggers_after_failure_ends():
    scores = _scores([
        "2020-01-01 00:00:00",
        "2020-01-01 00:01:00",
        "2020-01-01 00:02:00",
    ])
    events, _ = _build_alarm_events(
        scores,
        np.array([True, True, True]),
        min_anomalous_windows=3,
        bridge_normal_windows=0,
        cooldown_minutes=0,
        max_start_gap_seconds=360,
    )

    metrics, events = _failure_event_metrics(
        events,
        scores,
        [{
            "id": "late",
            "start": "2020-01-01 00:02:30",
            "end": "2020-01-01 00:05:00",
        }],
        max_start_gap_seconds=360,
    )

    assert metrics["detected_failure_events"] == 0
    assert pd.isna(events.iloc[0]["matched_failure_id"])


def test_persistence_hits_do_not_accumulate_across_recording_gap():
    scores = _scores([
        "2020-01-01 00:00:00",
        "2020-01-01 00:01:00",
        "2020-01-01 02:00:00",
        "2020-01-01 02:01:00",
    ])

    events, active = _build_alarm_events(
        scores,
        np.array([True, False, True, False]),
        min_anomalous_windows=2,
        bridge_normal_windows=0,
        cooldown_minutes=0,
        max_start_gap_seconds=360,
    )

    assert events.empty
    assert active.tolist() == [False, False, False, False]


def test_recording_gap_ends_alarm_and_resets_cooldown_without_dropping_last_sample():
    scores = _scores([
        "2020-01-01 00:00:00",
        "2020-01-01 00:01:00",
        "2020-01-01 02:00:00",
    ])

    events, active = _build_alarm_events(
        scores,
        np.array([True, False, True]),
        min_anomalous_windows=1,
        bridge_normal_windows=1,
        cooldown_minutes=5,
        max_start_gap_seconds=360,
    )

    assert len(events) == 2
    assert events["notification_issued"].tolist() == [True, True]
    assert events["alarm_clear_observed"].tolist() == [False, False]
    assert events.iloc[0]["alarm_clear_time"] == scores.iloc[1]["window_end"]
    assert active.tolist() == [True, True, True]


def test_bridging_does_not_merge_runs_beyond_normal_window_limit():
    scores = _scores([
        "2020-01-01 00:00:00",
        "2020-01-01 00:01:00",
        "2020-01-01 00:02:00",
        "2020-01-01 00:03:00",
    ])

    events, _ = _build_alarm_events(
        scores,
        np.array([True, False, False, True]),
        min_anomalous_windows=1,
        bridge_normal_windows=1,
        cooldown_minutes=0,
        max_start_gap_seconds=360,
    )

    assert len(events) == 2
    assert events["anomalous_windows"].tolist() == [1, 1]
    assert events["bridged_normal_windows"].tolist() == [0, 0]


def test_cooldown_can_suppress_a_distinct_failure_and_its_detection_delay():
    scores = _scores([
        "2020-01-01 00:00:00",
        "2020-01-01 00:01:00",
        "2020-01-01 00:02:00",
        "2020-01-01 00:03:00",
    ])
    events, _ = _build_alarm_events(
        scores,
        np.array([True, False, False, True]),
        min_anomalous_windows=1,
        bridge_normal_windows=0,
        cooldown_minutes=5,
        max_start_gap_seconds=360,
    )

    metrics, events = _failure_event_metrics(
        events,
        scores,
        [
            {
                "id": "first",
                "start": "2020-01-01 00:10:30",
                "end": "2020-01-01 00:11:00",
            },
            {
                "id": "second",
                "start": "2020-01-01 00:12:45",
                "end": "2020-01-01 00:13:15",
            },
        ],
        max_start_gap_seconds=360,
    )

    assert events["notification_issued"].tolist() == [True, False]
    assert metrics["observed_failure_events"] == 2
    assert metrics["detected_failure_events"] == 1
    assert metrics["event_precision"] == 1.0
    assert metrics["failure_first_detection_delay_minutes"] == -0.5
    assert metrics["failure_second_detection_delay_minutes"] is None


def test_cooldown_suppresses_repeat_notifications_and_resets_after_recording_gap():
    scores = _scores([
        "2020-01-01 00:00:00",
        "2020-01-01 00:01:00",
        "2020-01-01 00:02:00",
        "2020-01-01 02:00:00",
    ])

    events, _ = _build_alarm_events(
        scores,
        np.array([True, False, True, True]),
        min_anomalous_windows=1,
        bridge_normal_windows=0,
        cooldown_minutes=5,
        max_start_gap_seconds=360,
    )

    assert len(events) == 3
    assert events["anomalous_windows"].tolist() == [1, 1, 1]
    assert events["notification_issued"].tolist() == [True, False, True]


def test_persistence_discards_short_alarm_clusters():
    scores = _scores([
        "2020-01-01 00:00:00",
        "2020-01-01 00:01:00",
        "2020-01-01 00:02:00",
    ])

    events, active = _build_alarm_events(
        scores,
        np.array([True, False, True]),
        min_anomalous_windows=2,
        bridge_normal_windows=0,
        cooldown_minutes=0,
        max_start_gap_seconds=360,
    )

    assert events.empty
    assert active.tolist() == [False, False, False]


def test_alarm_clears_after_bridge_tolerance_is_exceeded():
    scores = _scores([
        "2020-01-01 00:00:00",
        "2020-01-01 00:01:00",
        "2020-01-01 00:02:00",
    ])

    events, active = _build_alarm_events(
        scores,
        np.array([True, False, False]),
        min_anomalous_windows=1,
        bridge_normal_windows=1,
        cooldown_minutes=0,
        max_start_gap_seconds=360,
    )

    assert bool(events.iloc[0]["alarm_clear_observed"])
    assert events.iloc[0]["alarm_duration_minutes"] == 2.0
    assert active.tolist() == [True, True, True]
