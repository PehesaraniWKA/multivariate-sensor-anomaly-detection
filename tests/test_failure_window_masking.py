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


def test_window_dataset_excludes_windows_crossing_large_timestamp_gaps():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2020-01-01 00:00:00",
            "2020-01-01 00:00:10",
            "2020-01-01 00:00:20",
            "2020-01-01 02:00:00",
            "2020-01-01 02:00:10",
            "2020-01-01 02:00:20",
            "2020-01-01 02:00:30",
        ]),
        "sensor": range(7),
    })

    dataset = WindowDataset(
        df,
        feature_columns=["sensor"],
        window_size=3,
        stride=1,
        max_gap_seconds=60,
    )

    assert dataset.valid_start_indices == [0, 3, 4]
    assert all(
        (
            df["timestamp"].iloc[start + 2] - df["timestamp"].iloc[start]
        ).total_seconds() <= 20
        for start in dataset.valid_start_indices
    )


def test_window_timestamps_align_with_filtered_dataset_items():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=8, freq="10s"),
        "sensor": range(8),
    })
    dataset = WindowDataset(
        df,
        feature_columns=["sensor"],
        window_size=3,
        stride=1,
        failure_windows=[{
            "start": "2020-01-01 00:00:30",
            "end": "2020-01-01 00:00:30",
        }],
    )

    timestamps = dataset.get_window_timestamps()

    assert timestamps["window_start"].tolist() == [
        df["timestamp"].iloc[start]
        for start in dataset.valid_start_indices
    ]
    assert timestamps["window_end"].tolist() == [
        df["timestamp"].iloc[start + dataset.window_size - 1]
        for start in dataset.valid_start_indices
    ]
    assert len(timestamps) == len(dataset)
