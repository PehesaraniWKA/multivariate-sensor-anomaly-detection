import pandas as pd
import numpy as np
from pathlib import Path
import pytest

from data.preprocessing import (
    validate_dataframe,
    chronological_split,
    prepare_time_series_split,
    prepare_causal_time_series_split,
    TrainOnlyScaler,
    scale_splits,
)


def make_sample_df():
    # create simple chronological data with a timestamp and two features
    rng = pd.date_range("2020-01-01", periods=10, freq="h")
    df = pd.DataFrame({
        "timestamp": rng,
        "sensor_a": np.arange(10).astype(float),
        "sensor_b": np.linspace(0, 1, 10),
    })
    # introduce a missing value and a duplicate row
    df.loc[3, "sensor_a"] = np.nan
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)
    return df


def test_validate_and_sorting():
    df = make_sample_df()
    # shuffle to ensure sorting happens
    df_shuffled = df.sample(frac=1, random_state=1).reset_index(drop=True)
    validated_df, report = validate_dataframe(df_shuffled, timestamp_column="timestamp")
    assert report.required_columns_present
    assert report.timestamp_parsed
    # duplicates present (we added a duplicate row)
    assert report.duplicate_rows >= 1
    # sorted by timestamp
    assert validated_df["timestamp"].is_monotonic_increasing


def test_missing_value_reporting():
    df = make_sample_df()
    validated_df, report = validate_dataframe(df, timestamp_column="timestamp")
    assert report.missing_values_per_column.get("sensor_a", 0) >= 1


def test_chronological_split_sizes():
    df = make_sample_df()
    splits = chronological_split(df, timestamp_column="timestamp", train_frac=0.6, val_frac=0.2, test_frac=0.2)
    n = len(df)
    assert len(splits["train"]) + len(splits["validation"]) + len(splits["test"]) == n


def test_train_only_scaler_fit_transform():
    df = make_sample_df()
    features = ["sensor_a", "sensor_b"]
    splits = chronological_split(df, timestamp_column="timestamp")
    scaler = TrainOnlyScaler()
    # fit on train
    scaler.fit(splits["train"][features])
    X_train = scaler.transform(splits["train"][features])
    X_val = scaler.transform(splits["validation"][features])
    assert X_train.shape[1] == len(features)
    assert X_val.shape[1] == len(features)


def test_continuous_only_scaling_preserves_binary_state_features():
    train = pd.DataFrame({
        "continuous": [1.0, 3.0],
        "state": [0.0, 1.0],
    })
    validation = pd.DataFrame({
        "continuous": [5.0, 7.0],
        "state": [1.0, 0.0],
    })

    splits, parameters = scale_splits(
        {"train": train, "validation": validation},
        scaling_method="continuous_only",
        numeric_columns=["continuous", "state"],
        continuous_columns=["continuous"],
        scaler_fit_df=train,
    )

    pd.testing.assert_series_equal(splits["validation"]["state"], validation["state"])
    assert splits["validation"]["continuous"].tolist() == [3.0, 5.0]
    assert parameters == {"continuous": {"mean": 2.0, "scale": 1.0}}


def test_prepare_time_series_resamples_without_crossing_large_gaps():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2020-01-01 00:00:00",
            "2020-01-01 00:00:20",
            "2020-01-01 02:00:00",
            "2020-01-01 02:00:20",
        ]),
        "continuous": [0.0, 2.0, 100.0, 102.0],
        "state": [0, 1, 1, 0],
    })

    prepared = prepare_time_series_split(
        df,
        timestamp_column="timestamp",
        continuous_columns=["continuous"],
        state_columns=["state"],
        max_gap_seconds=60,
        resampling_rule="10s",
        missing_value_strategy="interpolate",
    )

    assert len(prepared) == 6
    assert prepared["timestamp"].diff().max().total_seconds() > 3600
    assert prepared["continuous"].between(0.0, 2.0).sum() == 3
    assert set(prepared["state"].unique()) == {0.0, 1.0}


def test_prepare_time_series_requires_gap_threshold_when_filling():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=2, freq="10s"),
        "sensor": [1.0, 2.0],
    })

    with pytest.raises(ValueError, match="max_gap_seconds must be set"):
        prepare_time_series_split(
            df,
            timestamp_column="timestamp",
            continuous_columns=["sensor"],
            state_columns=[],
            max_gap_seconds=None,
            resampling_rule=None,
            missing_value_strategy="interpolate",
        )


def test_causal_preprocessing_does_not_use_future_observations():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2020-01-01 00:00:01",
            "2020-01-01 00:00:09",
            "2020-01-01 00:00:15",
        ]),
        "continuous": [1.0, 9.0, 15.0],
        "state": [0, 1, 1],
    })

    prepared = prepare_causal_time_series_split(
        df,
        timestamp_column="timestamp",
        continuous_columns=["continuous"],
        state_columns=["state"],
        max_gap_seconds=60,
        resampling_rule="10s",
        missing_value_strategy="interpolate",
    )

    assert prepared["timestamp"].tolist() == [
        pd.Timestamp("2020-01-01 00:00:01"),
        pd.Timestamp("2020-01-01 00:00:11"),
    ]
    assert prepared["continuous"].tolist() == [1.0, 9.0]
    assert prepared["state"].tolist() == [0.0, 1.0]


def test_causal_preprocessing_preserves_large_recording_gaps():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2020-01-01 00:00:00",
            "2020-01-01 00:00:20",
            "2020-01-01 02:00:00",
            "2020-01-01 02:00:20",
        ]),
        "continuous": [0.0, 2.0, 100.0, 102.0],
        "state": [0, 1, 1, 0],
    })

    prepared = prepare_causal_time_series_split(
        df,
        timestamp_column="timestamp",
        continuous_columns=["continuous"],
        state_columns=["state"],
        max_gap_seconds=60,
        resampling_rule="10s",
        missing_value_strategy="interpolate",
    )

    assert len(prepared) == 6
    assert prepared["timestamp"].diff().max().total_seconds() > 3600
    assert prepared["continuous"].between(0.0, 102.0).sum() == 6


def test_causal_preprocessing_aggregates_duplicate_timestamps():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2020-01-01 00:00:00",
            "2020-01-01 00:00:00",
            "2020-01-01 00:00:10",
        ]),
        "continuous": [1.0, 3.0, 5.0],
        "state": [0, 1, 1],
    })

    prepared = prepare_causal_time_series_split(
        df,
        timestamp_column="timestamp",
        continuous_columns=["continuous"],
        state_columns=["state"],
        max_gap_seconds=60,
        resampling_rule="10s",
        missing_value_strategy="interpolate",
    )

    assert prepared["continuous"].tolist() == [2.0, 5.0]
    assert prepared["state"].tolist() == [1.0, 1.0]
