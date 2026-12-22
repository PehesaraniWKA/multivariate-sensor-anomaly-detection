import numpy as np
import pandas as pd
import pytest

from features.temporal_features import extract_temporal_features


def test_temporal_feature_extraction_shape_and_names():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=20, freq="10s"),
        "continuous": np.arange(20, dtype=float),
        "state": [0, 1] * 10,
    })

    features, timestamps = extract_temporal_features(
        df,
        continuous_features=["continuous"],
        state_features=["state"],
        window_size=10,
        stride=5,
        max_gap_seconds=60,
    )

    assert len(features) == len(timestamps)
    assert "continuous__mean" in features
    assert "continuous__linear_slope" in features
    assert "state__on_fraction" in features
    assert "state__transition_count" in features
    assert np.isfinite(features.to_numpy(dtype=float)).all()


def test_temporal_feature_extraction_stops_at_recording_gap():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2020-01-01 00:00:00",
            "2020-01-01 00:00:10",
            "2020-01-01 00:00:20",
            "2020-01-01 00:20:00",
        ]),
        "continuous": [1.0, 2.0, 3.0, 4.0],
        "state": [0, 0, 1, 1],
    })

    features, timestamps = extract_temporal_features(
        df,
        continuous_features=["continuous"],
        state_features=["state"],
        window_size=3,
        stride=1,
        max_gap_seconds=60,
    )

    assert len(features) == 1
    assert timestamps.iloc[0]["window_end"] == pd.Timestamp(
        "2020-01-01 00:00:20"
    )


def test_temporal_feature_extraction_requires_features():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=5, freq="10s"),
    })

    with pytest.raises(ValueError, match="At least one"):
        extract_temporal_features(
            df,
            continuous_features=[],
            state_features=[],
        )


def test_temporal_feature_extraction_supports_single_row_window():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2020-01-01", periods=3, freq="10s"),
        "continuous": [1.0, 2.0, 3.0],
    })

    features, timestamps = extract_temporal_features(
        df,
        continuous_features=["continuous"],
        state_features=[],
        window_size=1,
        stride=1,
        max_gap_seconds=60,
    )

    assert len(features) == len(timestamps) == 3
    assert np.isfinite(features["continuous__linear_slope"]).all()
