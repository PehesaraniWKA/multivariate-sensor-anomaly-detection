import numpy as np
import pandas as pd
import pytest

from evaluation.alarm_policy import AlarmPolicyConfig
from scripts.evaluate_lstm_alarm_policies import _build_alarm_events


def test_alarm_notifications_wait_for_window_end_and_persistence_confirmation():
    starts = pd.date_range("2020-01-01", periods=2, freq="1min")
    scores = pd.DataFrame({
        "window_start": starts,
        "window_end": starts + pd.Timedelta(1, unit="min"),
        "reconstruction_error": [0.9, 0.95],
    })

    events, _ = _build_alarm_events(
        scores,
        np.array([True, True]),
        min_anomalous_windows=2,
        bridge_normal_windows=0,
        cooldown_minutes=5,
        max_start_gap_seconds=60,
    )

    assert len(events) == 1
    assert events.iloc[0]["notification_time"] == scores.iloc[1]["window_end"]
    assert events.iloc[0]["threshold_exceedance_time"] == scores.iloc[0]["window_end"]
    assert events.iloc[0]["persistence_confirmation_time"] == scores.iloc[1]["window_end"]
    assert events.iloc[0]["notification_time"] > scores.iloc[0]["window_start"]
    assert events.iloc[0]["notification_timing"] == (
        "simulated_at_window_end_latency_excluded"
    )


def test_alarm_cooldown_and_recording_gap_are_handled_deterministically():
    starts = pd.to_datetime([
        "2020-01-01 00:00:00",
        "2020-01-01 00:01:00",
        "2020-01-01 00:02:00",
        "2020-01-01 00:03:00",
        "2020-01-01 00:20:00",
    ])
    scores = pd.DataFrame({
        "window_start": starts,
        "window_end": starts + pd.Timedelta(1, unit="min"),
        "reconstruction_error": [0.9, 0.1, 0.1, 0.9, 0.9],
    })

    events, _ = _build_alarm_events(
        scores,
        np.array([True, False, False, True, True]),
        min_anomalous_windows=1,
        bridge_normal_windows=0,
        cooldown_minutes=5,
        max_start_gap_seconds=120,
    )

    assert events["notification_issued"].tolist() == [True, False, True]
    assert events.iloc[2]["notification_time"] == scores.iloc[4]["window_end"]


def test_alarm_policy_config_reads_central_settings():
    config = AlarmPolicyConfig.from_config({
        "alarm_policy": {
            "validation_unmatched_alarm_budget_per_24h": 5.0,
            "calibration_percentiles": [95.0, 97.0, 99.0],
            "persistence_options": [1, 2],
            "bridge_normal_window_options": [0, 1],
            "cooldown_minutes_options": [0.0, 5.0],
            "warning_horizon_minutes": 30,
        }
    })

    assert config.validation_unmatched_alarm_budget_per_24h == 5.0
    assert config.calibration_percentiles == (95.0, 97.0, 99.0)
    assert config.persistence_options == (1, 2)
    assert config.warning_horizon_minutes == 30.0


@pytest.mark.parametrize("budget", [-1.0])
def test_alarm_policy_rejects_negative_budget(budget):
    with pytest.raises(ValueError, match="non-negative"):
        AlarmPolicyConfig.from_config({
            "alarm_policy": {
                "validation_unmatched_alarm_budget_per_24h": budget,
            }
        })


def test_alarm_policy_matches_central_matched_configuration():
    config = AlarmPolicyConfig.from_config({
        "alarm_policy": {
            "matched_comparison": {
                "normal_validation_percentile": 99.0,
                "min_anomalous_windows": 1,
                "bridge_normal_windows": 1,
                "cooldown_minutes": 5.0,
            }
        }
    })

    assert config.matched_comparison == {
        "normal_validation_percentile": 99.0,
        "window_size": 60,
        "stride": 6,
        "recording_gap_break_seconds": 60.0,
        "min_anomalous_windows": 1,
        "bridge_normal_windows": 1,
        "cooldown_minutes": 5.0,
    }


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("window_size", 0, "window_size must be positive"),
        ("stride", 0, "stride must be positive"),
        ("recording_gap_break_seconds", 0, "must be positive"),
        ("min_anomalous_windows", 0, "must be at least one"),
        ("bridge_normal_windows", -1, "must be non-negative"),
        ("cooldown_minutes", -1, "must be non-negative"),
    ],
)
def test_alarm_policy_rejects_invalid_matched_comparison(field, value, message):
    with pytest.raises(ValueError, match=message):
        AlarmPolicyConfig.from_config({
            "alarm_policy": {
                "matched_comparison": {field: value},
            }
        })
