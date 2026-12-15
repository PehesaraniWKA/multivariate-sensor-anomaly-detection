import pandas as pd

from app.dashboard_data import (
    FROZEN_POLICIES,
    add_alarm_clear_status,
    load_policy_events,
    load_raw_window,
)


def test_policy_selection_uses_frozen_settings_and_keeps_suppressed_events(tmp_path):
    events_path = tmp_path / "events.csv"
    pd.DataFrame(
        [
            {
                "normal_validation_percentile": 99,
                "min_anomalous_windows": 1,
                "bridge_normal_windows": 1,
                "cooldown_minutes": 5,
                "event_id": 1,
                "start_time": "2020-07-15 10:00:00",
                "first_alert_time": "2020-07-15 10:01:00",
                "end_time": "2020-07-15 10:02:00",
                "alarm_clear_time": "2020-07-15 10:03:00",
                "notification_issued": True,
            },
            {
                "normal_validation_percentile": 99,
                "min_anomalous_windows": 1,
                "bridge_normal_windows": 1,
                "cooldown_minutes": 5,
                "event_id": 2,
                "start_time": "2020-07-15 10:04:00",
                "first_alert_time": "2020-07-15 10:05:00",
                "end_time": "2020-07-15 10:06:00",
                "alarm_clear_time": "2020-07-15 10:07:00",
                "notification_issued": False,
            },
            {
                "normal_validation_percentile": 99,
                "min_anomalous_windows": 1,
                "bridge_normal_windows": 1,
                "cooldown_minutes": 0,
                "event_id": 3,
                "start_time": "2020-07-15 10:08:00",
                "first_alert_time": "2020-07-15 10:09:00",
                "end_time": "2020-07-15 10:10:00",
                "alarm_clear_time": "2020-07-15 10:11:00",
                "notification_issued": True,
            },
        ]
    ).to_csv(events_path, index=False)

    selected = load_policy_events(
        events_path, FROZEN_POLICIES["Isolation Forest"]
    )

    assert selected["event_id"].tolist() == [1, 2]
    assert selected["notification_issued"].tolist() == [True, False]


def test_unobserved_alarm_clear_is_marked_as_recording_gap():
    events = pd.DataFrame(
        [
            {
                "end_time": pd.Timestamp("2020-07-15 10:00:00"),
                "alarm_clear_observed": False,
            }
        ]
    )
    scores = pd.DataFrame(
        {
            "window_start": pd.to_datetime(
                ["2020-07-15 09:50:10", "2020-07-15 10:02:00"]
            ),
            "window_end": pd.to_datetime(
                ["2020-07-15 10:00:00", "2020-07-15 10:11:50"]
            ),
        }
    )

    result = add_alarm_clear_status(events, scores, gap_break_seconds=360)

    assert result.loc[0, "clear_status"] == "Recording gap; clear unobserved"
    assert result.loc[0, "next_score_gap_seconds"] == 710


def test_raw_sensor_loader_filters_interval_without_loading_other_columns(tmp_path):
    raw_path = tmp_path / "raw.csv"
    pd.DataFrame(
        {
            "timestamp": [
                "2020-01-01 00:00:00",
                "2020-01-01 00:00:10",
                "2020-01-01 00:00:20",
            ],
            "TP2": [1.0, 2.0, 3.0],
            "unused": ["a", "b", "c"],
        }
    ).to_csv(raw_path, index=False)

    result = load_raw_window(
        raw_path,
        start=pd.Timestamp("2020-01-01 00:00:10"),
        end=pd.Timestamp("2020-01-01 00:00:20"),
        features=["TP2"],
        chunk_size=2,
    )

    assert result["timestamp"].tolist() == list(
        pd.to_datetime(["2020-01-01 00:00:10", "2020-01-01 00:00:20"])
    )
    assert result["TP2"].tolist() == [2.0, 3.0]
