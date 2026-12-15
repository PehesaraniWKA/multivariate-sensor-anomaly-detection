"""Centralized alarm-policy configuration for validation and comparison scripts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AlarmPolicyConfig:
    validation_false_alarm_budget_per_24h: float
    calibration_percentiles: tuple[float, ...]
    persistence_options: tuple[int, ...]
    bridge_normal_window_options: tuple[int, ...]
    cooldown_minutes_options: tuple[float, ...]
    matched_comparison: dict[str, float | int]
    provisional_lstm: dict[str, float | int]
    warning_horizon_minutes: float

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "AlarmPolicyConfig":
        alarm = config.get("alarm_policy") or {}
        if not isinstance(alarm, dict):
            raise ValueError("alarm_policy configuration must be a mapping")

        budget = float(
            alarm.get("validation_false_alarm_budget_per_24h", 5.0)
        )
        if budget < 0:
            raise ValueError(
                "validation_false_alarm_budget_per_24h must be non-negative"
            )

        percentiles = tuple(
            float(value)
            for value in alarm.get(
                "calibration_percentiles",
                [95.0, 97.0, 99.0],
            )
        )
        persistence = tuple(
            int(value)
            for value in alarm.get("persistence_options", [1, 2, 3])
        )
        bridges = tuple(
            int(value)
            for value in alarm.get(
                "bridge_normal_window_options",
                [0, 1],
            )
        )
        cooldowns = tuple(
            float(value)
            for value in alarm.get(
                "cooldown_minutes_options",
                [0.0, 5.0],
            )
        )

        if any(value < 1 for value in persistence):
            raise ValueError("Persistence options must be at least 1")
        if any(value < 0 for value in bridges):
            raise ValueError("Bridge options must be non-negative")
        if any(value < 0 for value in cooldowns):
            raise ValueError("Cooldown options must be non-negative")
        if any(value <= 0 or value >= 100 for value in percentiles):
            raise ValueError("Calibration percentiles must be between 0 and 100")

        return cls(
            validation_false_alarm_budget_per_24h=budget,
            calibration_percentiles=percentiles,
            persistence_options=persistence,
            bridge_normal_window_options=bridges,
            cooldown_minutes_options=cooldowns,
            matched_comparison=dict(
                alarm.get(
                    "matched_comparison",
                    {
                        "normal_validation_percentile": 99.0,
                        "min_anomalous_windows": 1,
                        "bridge_normal_windows": 1,
                        "cooldown_minutes": 5.0,
                    },
                )
            ),
            provisional_lstm=dict(
                alarm.get(
                    "provisional_lstm",
                    {
                        "normal_validation_percentile": 99.0,
                        "min_anomalous_windows": 1,
                        "bridge_normal_windows": 1,
                        "cooldown_minutes": 0.0,
                    },
                )
            ),
            warning_horizon_minutes=float(
                alarm.get("warning_horizon_minutes", 30)
            ),
        )


__all__ = ["AlarmPolicyConfig"]
