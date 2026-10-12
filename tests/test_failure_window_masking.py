import pandas as pd

from data.understanding import DOCUMENTED_FAILURE_REPORTS
from data.window_dataset import WindowDataset
from features.sequence_generator import generate_sequences


def test_window_dataset_excludes_documented_failure_windows():
    timestamps = pd.date_range("2020-01-01 00:00:00", periods=12, freq="h")
    df = pd.DataFrame({
        "timestamp": timestamps,
        "sensor": range(12),
    })

    failure = {
        "start": "2020-01-01 03:00:00",
        "end": "2020-01-01 05:00:00",
    }
    dataset = WindowDataset(
        df,
        feature_columns=["sensor"],
        timestamp_column="timestamp",
        window_size=3,
        stride=1,
        failure_windows=[failure],
    )

    assert len(dataset) == 5
    windows = [dataset[i].numpy().ravel().tolist() for i in range(len(dataset))]
    assert all(window[0] != 3 for window in windows)


def test_generate_sequences_excludes_failure_windows():
    timestamps = pd.date_range("2020-01-01 00:00:00", periods=12, freq="h")
    df = pd.DataFrame({
        "timestamp": timestamps,
        "sensor": range(12),
    })

    sequences = generate_sequences(
        df,
        feature_columns=["sensor"],
        timestamp_column="timestamp",
        window_size=3,
        stride=1,
        failure_windows=[{
            "start": "2020-01-01 03:00:00",
            "end": "2020-01-01 05:00:00",
        }],
    )

    assert sequences.shape[0] == 5
