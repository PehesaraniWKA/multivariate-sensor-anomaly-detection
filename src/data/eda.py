"""Reusable descriptive EDA utilities for the MetroPT-3 pipeline."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


def classify_operating_states(
    df: pd.DataFrame,
    *,
    timestamp_column: str = "timestamp",
) -> pd.Series:
    """Apply a documented heuristic state classification.

    This is not an official dataset label. It uses COMP as the primary state
    signal and compares Motor_current with a training-derived median threshold.
    State transitions are marked as transitional for the first observed row
    after a COMP/state change.
    """
    required = {"COMP", "Motor_current"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"Operating-state classification requires columns: {sorted(missing)}"
        )

    threshold = float(pd.to_numeric(df["Motor_current"], errors="coerce").median())
    comp = pd.to_numeric(df["COMP"], errors="coerce").fillna(0).astype(int)
    motor = pd.to_numeric(df["Motor_current"], errors="coerce")

    states = pd.Series("unclassified", index=df.index, dtype="object")
    states.loc[comp.eq(0)] = "off"
    states.loc[comp.eq(1) & motor.le(threshold)] = "offloaded"
    states.loc[comp.eq(1) & motor.gt(threshold)] = "loaded"

    comp_changed = comp.ne(comp.shift())
    comp_changed.iloc[0] = False
    states.loc[comp_changed & comp.eq(1)] = "transitional"
    return states


def population_stability_index(
    reference: pd.Series,
    comparison: pd.Series,
    *,
    bins: int = 10,
) -> float:
    """Calculate PSI using reference-derived quantile bins."""
    reference = pd.to_numeric(reference, errors="coerce").dropna()
    comparison = pd.to_numeric(comparison, errors="coerce").dropna()
    if reference.empty or comparison.empty:
        return float("nan")

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    if len(edges) < 2:
        return 0.0
    edges = np.r_[[-np.inf], edges[1:-1], [np.inf]]

    reference_share = (
        np.histogram(reference, bins=edges)[0].astype(float)
        / len(reference)
    )
    comparison_share = (
        np.histogram(comparison, bins=edges)[0].astype(float)
        / len(comparison)
    )
    reference_share = np.clip(reference_share, 1e-6, None)
    comparison_share = np.clip(comparison_share, 1e-6, None)
    return float(
        np.sum(
            (comparison_share - reference_share)
            * np.log(comparison_share / reference_share)
        )
    )


def monthly_drift_summary(
    df: pd.DataFrame,
    *,
    reference_month: str,
    timestamp_column: str = "timestamp",
    sensor_columns: Iterable[str],
) -> pd.DataFrame:
    """Compare monthly sensor distributions with a reference month."""
    timestamps = pd.to_datetime(df[timestamp_column], errors="coerce")
    reference_mask = timestamps.dt.to_period("M").astype(str).eq(reference_month)
    reference = df.loc[reference_mask]
    if reference.empty:
        raise ValueError(f"No observations found for reference month {reference_month}")

    rows: list[dict[str, object]] = []
    months = sorted(timestamps.dt.to_period("M").dropna().astype(str).unique())
    for month in months:
        mask = timestamps.dt.to_period("M").astype(str).eq(month)
        comparison = df.loc[mask]
        for sensor in sensor_columns:
            if sensor not in df:
                continue
            reference_values = pd.to_numeric(
                reference[sensor],
                errors="coerce",
            ).dropna()
            comparison_values = pd.to_numeric(
                comparison[sensor],
                errors="coerce",
            ).dropna()
            if reference_values.empty or comparison_values.empty:
                continue
            rows.append({
                "month": month,
                "sensor": sensor,
                "reference_mean": float(reference_values.mean()),
                "comparison_mean": float(comparison_values.mean()),
                "mean_change": float(
                    comparison_values.mean() - reference_values.mean()
                ),
                "wasserstein_distance": float(
                    wasserstein_distance(reference_values, comparison_values)
                ),
                "psi": population_stability_index(
                    reference_values,
                    comparison_values,
                ),
                "reference_quantile_05": float(reference_values.quantile(0.05)),
                "reference_quantile_95": float(reference_values.quantile(0.95)),
                "comparison_quantile_05": float(
                    comparison_values.quantile(0.05)
                ),
                "comparison_quantile_95": float(
                    comparison_values.quantile(0.95)
                ),
            })
    return pd.DataFrame(rows)


def failure_window_sensor_summary(
    df: pd.DataFrame,
    failure_windows: Iterable[dict[str, object]],
    *,
    timestamp_column: str = "timestamp",
    sensor_columns: Iterable[str],
    context_minutes: int = 30,
) -> pd.DataFrame:
    """Summarize sensor medians before, during, and after each failure window."""
    timestamps = pd.to_datetime(df[timestamp_column], errors="coerce")
    context_nanoseconds = int(
        round(float(context_minutes) * 60 * 1_000_000_000)
    )
    context = pd.Timedelta(np.timedelta64(context_nanoseconds, "ns"))
    rows: list[dict[str, object]] = []

    for failure in failure_windows:
        failure_id = failure.get("id")
        start = pd.Timestamp(failure["start"])
        end = pd.Timestamp(failure["end"])
        before = df.loc[
            timestamps.between(start - context, start, inclusive="left")
        ]
        during = df.loc[timestamps.between(start, end, inclusive="both")]
        after = df.loc[
            timestamps.between(end, end + context, inclusive="right")
        ]
        for sensor in sensor_columns:
            if sensor not in df:
                continue
            for phase, frame in (
                ("before", before),
                ("during", during),
                ("after", after),
            ):
                values = pd.to_numeric(frame[sensor], errors="coerce").dropna()
                if values.empty:
                    continue
                rows.append({
                    "failure_id": failure_id,
                    "phase": phase,
                    "sensor": sensor,
                    "median": float(values.median()),
                    "mean": float(values.mean()),
                    "minimum": float(values.min()),
                    "maximum": float(values.max()),
                    "n_observations": int(len(values)),
                })
    return pd.DataFrame(rows)


def continuous_sensor_autocorrelation(
    df: pd.DataFrame,
    *,
    sensor_columns: Iterable[str],
    lags: Iterable[int] = (1, 10, 60),
) -> pd.DataFrame:
    """Calculate autocorrelation at bounded lags for continuous sensors."""
    rows: list[dict[str, object]] = []
    for sensor in sensor_columns:
        if sensor not in df:
            continue
        values = pd.to_numeric(df[sensor], errors="coerce")
        for lag in lags:
            if lag < 1:
                raise ValueError("Autocorrelation lags must be positive")
            rows.append({
                "sensor": sensor,
                "lag_observations": int(lag),
                "lag_seconds": int(lag * 10),
                "autocorrelation": float(values.autocorr(lag=int(lag))),
            })
    return pd.DataFrame(rows)


__all__ = [
    "classify_operating_states",
    "population_stability_index",
    "monthly_drift_summary",
    "failure_window_sensor_summary",
    "continuous_sensor_autocorrelation",
]
