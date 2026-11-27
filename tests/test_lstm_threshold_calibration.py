import numpy as np
import pandas as pd

from scripts.calibrate_lstm_thresholds import (
    _group_threshold_events,
    _normal_validation_thresholds,
)


def test_normal_percentiles_exclude_windows_overlapping_failures():
    scores = pd.DataFrame({
        "window_start": pd.to_datetime([
            "2020-06-05 09:49:00",
            "2020-06-05 10:00:00",
            "2020-06-05 10:10:00",
            "2020-06-05 10:20:00",
        ]),
        "window_end": pd.to_datetime([
            "2020-06-05 09:59:00",
            "2020-06-05 10:09:00",
            "2020-06-05 10:19:00",
            "2020-06-05 10:29:00",
        ]),
        "reconstruction_error": [1.0, 100.0, 3.0, 5.0],
    })
    failure_windows = [{
        "id": "test",
        "start": "2020-06-05 10:00:00",
        "end": "2020-06-05 10:09:00",
    }]

    thresholds, failure_mask = _normal_validation_thresholds(
        scores,
        percentiles=[50],
        failure_windows=failure_windows,
    )

    assert failure_mask.tolist() == [False, True, False, False]
    assert thresholds[50.0] == 3.0


def test_event_grouping_splits_at_normal_windows_and_recording_gaps():
    scores = pd.DataFrame({
        "window_start": pd.to_datetime([
            "2020-01-01 00:00:00",
            "2020-01-01 00:01:00",
            "2020-01-01 00:02:00",
            "2020-01-01 02:00:00",
        ]),
        "window_end": pd.to_datetime([
            "2020-01-01 00:09:50",
            "2020-01-01 00:10:50",
            "2020-01-01 00:11:50",
            "2020-01-01 02:09:50",
        ]),
        "reconstruction_error": [0.8, 0.9, 0.1, 0.7],
    })

    events = _group_threshold_events(
        scores,
        np.array([True, True, False, True]),
        max_start_gap_seconds=360,
    )

    assert len(events) == 2
    assert events["anomalous_windows"].tolist() == [2, 1]
    assert events.iloc[0]["end_time"] == scores.iloc[1]["window_end"]
    assert events.iloc[1]["start_time"] == scores.iloc[3]["window_start"]
