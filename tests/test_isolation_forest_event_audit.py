import numpy as np
import pandas as pd

from scripts.audit_isolation_forest_events import (
    _values_with_gap_breaks,
    _row_indices_covered_by_windows,
    _select_audit_events,
)


def test_audit_selection_keeps_failure_alerts_and_ranks_false_alarm_bursts():
    events = pd.DataFrame([
        {
            "event_id": 1,
            "start_time": pd.Timestamp("2020-06-05 10:00"),
            "notification_issued": True,
            "matched_failure_id": 3.0,
            "false_alarm": False,
            "anomalous_windows": 8,
            "max_score": 0.7,
        },
        {
            "event_id": 2,
            "start_time": pd.Timestamp("2020-06-08 10:00"),
            "notification_issued": True,
            "matched_failure_id": np.nan,
            "false_alarm": True,
            "anomalous_windows": 20,
            "max_score": 0.65,
        },
        {
            "event_id": 3,
            "start_time": pd.Timestamp("2020-06-09 10:00"),
            "notification_issued": True,
            "matched_failure_id": np.nan,
            "false_alarm": True,
            "anomalous_windows": 5,
            "max_score": 0.9,
        },
        {
            "event_id": 4,
            "start_time": pd.Timestamp("2020-06-10 10:00"),
            "notification_issued": False,
            "matched_failure_id": np.nan,
            "false_alarm": True,
            "anomalous_windows": 100,
            "max_score": 1.0,
        },
    ])

    selected = _select_audit_events(events, top_n=1).set_index("event_id")

    assert set(selected.index) == {1, 2, 3}
    assert selected.loc[1, "audit_role"] == "documented_failure"
    assert "largest_anomaly_window_count" in selected.loc[2, "audit_selection_reason"]
    assert "highest_peak_score" in selected.loc[3, "audit_selection_reason"]


def test_window_mapping_merges_overlaps_without_duplicate_source_rows():
    timestamps = pd.Series(pd.date_range("2020-01-01", periods=6, freq="10s"))
    windows = pd.DataFrame({
        "window_start": [timestamps.iloc[0], timestamps.iloc[2]],
        "window_end": [timestamps.iloc[3], timestamps.iloc[5]],
    })

    indices = _row_indices_covered_by_windows(timestamps, windows)

    assert indices.tolist() == [0, 1, 2, 3, 4, 5]


def test_plot_values_break_at_recording_gaps():
    timestamps = pd.Series(pd.to_datetime([
        "2020-01-01 00:00:00",
        "2020-01-01 00:00:10",
        "2020-01-01 00:02:00",
        "2020-01-01 00:02:10",
    ]))

    plotted = _values_with_gap_breaks(
        np.array([1.0, 2.0, 3.0, 4.0]),
        timestamps,
        max_gap_seconds=60,
    )

    assert plotted[:2].tolist() == [1.0, 2.0]
    assert np.isnan(plotted[2])
    assert plotted[3] == 4.0
