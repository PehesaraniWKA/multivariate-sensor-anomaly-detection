import pandas as pd
import numpy as np
from pathlib import Path

from data.preprocessing import (
    validate_dataframe,
    chronological_split,
    TrainOnlyScaler,
)


def make_sample_df():
    # create simple chronological data with a timestamp and two features
    rng = pd.date_range("2020-01-01", periods=10, freq="H")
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
