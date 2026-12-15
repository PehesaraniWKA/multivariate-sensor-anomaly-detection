import pytest

from evaluation.alarm_policy import AlarmPolicyConfig


def test_alarm_policy_config_reads_central_settings():
    config = AlarmPolicyConfig.from_config({
        "alarm_policy": {
            "validation_false_alarm_budget_per_24h": 5.0,
            "calibration_percentiles": [95.0, 97.0, 99.0],
            "persistence_options": [1, 2],
            "bridge_normal_window_options": [0, 1],
            "cooldown_minutes_options": [0.0, 5.0],
            "warning_horizon_minutes": 30,
        }
    })

    assert config.validation_false_alarm_budget_per_24h == 5.0
    assert config.calibration_percentiles == (95.0, 97.0, 99.0)
    assert config.persistence_options == (1, 2)
    assert config.warning_horizon_minutes == 30.0


@pytest.mark.parametrize("budget", [-1.0])
def test_alarm_policy_rejects_negative_budget(budget):
    with pytest.raises(ValueError, match="non-negative"):
        AlarmPolicyConfig.from_config({
            "alarm_policy": {
                "validation_false_alarm_budget_per_24h": budget,
            }
        })
