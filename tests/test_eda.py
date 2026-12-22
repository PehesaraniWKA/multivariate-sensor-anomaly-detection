import pandas as pd

from data.eda import (
    classify_operating_states,
    population_stability_index,
    monthly_drift_summary,
    failure_window_sensor_summary,
)


def test_classify_operating_states_uses_comp_and_motor_threshold():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=4, freq="10s"),
        "COMP": [0, 1, 1, 1],
        "DV_eletric": [0, 0, 1, 1],
        "MPG": [0, 0, 1, 1],
        "Motor_current": [1.0, 1.0, 1.0, 4.0],
    })

    states = classify_operating_states(df)

    assert states.iloc[0] == "off"
    assert "offloaded" in states.tolist()
    assert "loaded" in states.tolist()


def test_population_stability_index_identifies_shift():
    reference = pd.Series([0.0, 1.0, 2.0, 3.0])
    shifted = pd.Series([10.0, 11.0, 12.0, 13.0])

    psi = population_stability_index(reference, shifted, bins=4)

    assert psi > 0.0


def test_monthly_drift_summary_has_expected_columns():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2020-01-01",
            "2020-01-15",
            "2020-02-01",
        ]),
        "sensor": [1.0, 2.0, 10.0],
    })

    drift = monthly_drift_summary(
        df,
        reference_month="2020-01",
        sensor_columns=["sensor"],
    )

    assert set(drift["month"]) == {"2020-01", "2020-02"}
    assert {"wasserstein_distance", "psi", "mean_change"} <= set(drift)


def test_failure_sensor_summary_includes_three_phases():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=20, freq="min"),
        "Oil_temperature": range(20),
    })

    summary = failure_window_sensor_summary(
        df,
        [{"id": "1", "start": "2020-01-01 00:10:00", "end": "2020-01-01 00:12:00"}],
        sensor_columns=["Oil_temperature"],
        context_minutes=30,
    )

    assert set(summary["phase"]) == {"before", "during", "after"}
