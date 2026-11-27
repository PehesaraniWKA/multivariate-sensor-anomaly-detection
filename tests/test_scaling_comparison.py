import pandas as pd

import numpy as np

from scripts.compare_lstm_scaling_runs import _failure_mask, _values_with_gap_breaks


def test_failure_mask_uses_window_overlap_with_documented_failure():
    scores = pd.DataFrame({
        "window_start": pd.to_datetime([
            "2020-06-05 09:49:00",
            "2020-06-05 10:00:00",
            "2020-06-07 14:31:00",
        ]),
        "window_end": pd.to_datetime([
            "2020-06-05 09:59:00",
            "2020-06-05 10:10:00",
            "2020-06-07 14:41:00",
        ]),
    })

    assert _failure_mask(scores).tolist() == [False, True, False]


def test_plot_values_break_at_recording_gaps():
    timestamps = pd.Series(pd.to_datetime([
        "2020-06-05 00:00:00",
        "2020-06-05 00:00:10",
        "2020-06-05 01:00:00",
    ]))
    values = pd.Series([1.0, 2.0, 3.0])

    plotted = _values_with_gap_breaks(
        timestamps,
        values,
        max_gap_seconds=60,
    )

    assert plotted[0] == 1.0
    assert plotted[1] == 2.0
    assert np.isnan(plotted[2])
