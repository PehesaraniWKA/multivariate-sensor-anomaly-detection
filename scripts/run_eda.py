#!/usr/bin/env python3
"""Run Exploratory Data Analysis and save key outputs.

This script performs a compact EDA, saves a few important figures and a
summary markdown file. It is intended to be non-interactive and reproducible.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.loader import load_config, resolve_raw_csv_path, load_raw_data
from src.data.preprocessing import validate_dataframe
from src.data.understanding import (
    ANALOGUE_CANDIDATES,
    DIGITAL_CANDIDATES,
    DOCUMENTED_FAILURE_REPORTS,
)
from src.data.eda import (
    classify_operating_states,
    monthly_drift_summary,
    failure_window_sensor_summary,
    continuous_sensor_autocorrelation,
)
from src.visualization.plots import (
    plot_time_series,
    plot_distribution,
    plot_correlation_matrix,
    _save_fig as savefig,
)


def main():
    repo_root = REPO_ROOT
    cfg = load_config(Path(repo_root) / "configs" / "config.yaml")
    timestamp_column = cfg.get("data", {}).get("timestamp_column", "timestamp")
    raw_path = resolve_raw_csv_path(cfg.get("data", {}).get("raw_dir", "data/raw"), cfg.get("data", {}).get("dataset_filename"), config_path=Path(repo_root) / "configs" / "config.yaml")
    df = load_raw_data(raw_path, parse_dates=True, timestamp_column=timestamp_column)

    df_valid, report = validate_dataframe(df, timestamp_column=timestamp_column)

    out_fig_dir = Path(repo_root) / "results" / "figures" / "eda"
    out_fig_dir.mkdir(parents=True, exist_ok=True)
    out_metrics_dir = Path(repo_root) / "results" / "metrics"
    out_metrics_dir.mkdir(parents=True, exist_ok=True)

    # Sensor statistics
    numeric_cols = df_valid.select_dtypes(include=["number"]).columns.tolist()
    stats = df_valid[numeric_cols].describe().T
    stats.to_csv(out_metrics_dir / "sensor_statistics.csv")

    # Correlation
    corr = df_valid[numeric_cols].corr()
    fig = plot_correlation_matrix(df_valid, cols=numeric_cols)
    savefig(fig, out_fig_dir / "correlation_matrix.png")

    # Time series for top 3 variance sensors
    var_sorted = df_valid[numeric_cols].var().sort_values(ascending=False)
    top3 = var_sorted.head(3).index.tolist()
    fig = plot_time_series(df_valid, timestamp_column, top3, title="Top-3 variance sensors")
    savefig(fig, out_fig_dir / "top3_timeseries.png")

    # Distributions for top3
    for col in top3:
        fig = plot_distribution(df_valid, col)
        savefig(fig, out_fig_dir / f"dist_{col}.png")

    advanced_metrics_dir = out_metrics_dir / "eda"
    advanced_metrics_dir.mkdir(parents=True, exist_ok=True)

    if {"COMP", "Motor_current"}.issubset(df_valid.columns):
        operating_states = classify_operating_states(
            df_valid,
            timestamp_column=timestamp_column,
        )
        state_counts = operating_states.value_counts().rename("count").reset_index()
        state_counts.to_csv(
            advanced_metrics_dir / "operating_state_distribution.csv",
            index=False,
        )
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(
            state_counts["index"],
            state_counts["count"],
            color="#4C72B0",
        )
        ax.set_title("Heuristic compressor operating-state distribution")
        ax.set_xlabel("Operating state")
        ax.set_ylabel("Observation count")
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        savefig(fig, out_fig_dir / "operating_states.png")

    continuous_cols = [
        col for col in ANALOGUE_CANDIDATES if col in df_valid.columns
    ]
    autocorrelation = continuous_sensor_autocorrelation(
        df_valid,
        sensor_columns=continuous_cols,
    )
    autocorrelation.to_csv(
        advanced_metrics_dir / "continuous_autocorrelation.csv",
        index=False,
    )

    drift = monthly_drift_summary(
        df_valid,
        reference_month="2020-02",
        timestamp_column=timestamp_column,
        sensor_columns=continuous_cols + [
            col for col in DIGITAL_CANDIDATES if col in df_valid.columns
        ],
    )
    drift.to_csv(advanced_metrics_dir / "monthly_drift.csv", index=False)

    failure_summary = failure_window_sensor_summary(
        df_valid,
        DOCUMENTED_FAILURE_REPORTS,
        timestamp_column=timestamp_column,
        sensor_columns=continuous_cols,
        context_minutes=30,
    )
    failure_summary.to_csv(
        advanced_metrics_dir / "failure_sensor_context.csv",
        index=False,
    )

    plot_sensors = [
        sensor
        for sensor in ("Oil_temperature", "Motor_current", "H1", "DV_pressure")
        if sensor in df_valid.columns
    ]
    failure_fig_dir = out_fig_dir / "failures"
    failure_fig_dir.mkdir(parents=True, exist_ok=True)
    for failure in DOCUMENTED_FAILURE_REPORTS:
        failure_id = failure["id"]
        start = pd.Timestamp(failure["start"])
        end = pd.Timestamp(failure["end"])
        mask = pd.to_datetime(df_valid[timestamp_column]).between(
            start - pd.Timedelta(hours=6.0),
            end + pd.Timedelta(hours=6.0),
            inclusive="both",
        )
        context = df_valid.loc[mask]
        if context.empty:
            continue
        fig, axes = plt.subplots(
            len(plot_sensors),
            1,
            figsize=(12, 2.5 * len(plot_sensors)),
            sharex=True,
            squeeze=False,
        )
        for axis, sensor in zip(axes[:, 0], plot_sensors):
            axis.plot(
                pd.to_datetime(context[timestamp_column]),
                context[sensor],
                linewidth=0.8,
                label=sensor,
            )
            axis.axvspan(
                start,
                end,
                color="firebrick",
                alpha=0.18,
                label="Documented failure",
            )
            axis.set_ylabel(sensor)
            axis.grid(alpha=0.2)
        axes[-1, 0].set_xlabel("Timestamp")
        axes[0, 0].set_title(
            f"Failure #{failure_id}: sensor context (6-hour context)"
        )
        axes[0, 0].legend(loc="upper left")
        fig.tight_layout()
        savefig(
            fig,
            failure_fig_dir / f"failure_{failure_id}_sensor_context.png",
        )

    intervals = (
        pd.to_datetime(df_valid[timestamp_column])
        .sort_values()
        .diff()
        .dt.total_seconds()
        .dropna()
    )
    upper_triangle = corr.where(
        np.triu(np.ones(corr.shape, dtype=bool), k=1)
    ).stack()
    strongest_correlations = upper_triangle.loc[
        upper_triangle.abs().sort_values(ascending=False).head(5).index
    ]

    # Save findings markdown
    with open(out_metrics_dir / "eda_findings.md", "w", encoding="utf-8") as f:
        f.write("# Exploratory Data Analysis Findings\n\n")
        f.write(f"- Observations: {len(df_valid):,}\n")
        f.write(f"- Sensor features: {len(numeric_cols)}\n")
        f.write(
            f"- Time coverage: {df_valid[timestamp_column].min()} to "
            f"{df_valid[timestamp_column].max()}\n"
        )
        f.write(f"- Missing values after validation: {int(df_valid.isna().sum().sum()):,}\n")
        f.write(
            f"- Median sampling interval: {intervals.median():.1f} seconds; "
            f"{(intervals == 10).mean():.1%} of intervals are exactly 10 seconds\n\n"
        )
        f.write("## Highest-variance sensors\n\n")
        for sensor in top3:
            f.write(f"- `{sensor}`: variance {var_sorted[sensor]:.3f}\n")
        f.write("\n## Strongest absolute sensor correlations\n\n")
        for (sensor_a, sensor_b), correlation in strongest_correlations.items():
            f.write(f"- `{sensor_a}` / `{sensor_b}`: {correlation:+.2f}\n")
        f.write(
            "\nCorrelations and variance are exploratory signals, not evidence of "
            "failure causation. The CSV has no row-level anomaly labels; failure "
            "references come from the accompanying report and are incomplete.\n\n"
        )
        f.write(
            "Figures are in `results/figures/eda/`; the full numeric sensor "
            "statistics are in `results/metrics/sensor_statistics.csv`.\n"
        )

    print("EDA artifacts written to results/ (figures + metrics)")


if __name__ == "__main__":
    main()
