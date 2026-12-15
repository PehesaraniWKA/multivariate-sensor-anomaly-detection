#!/usr/bin/env python3
"""Run Exploratory Data Analysis and save key outputs.

This script performs a compact EDA, saves a few important figures and a
summary markdown file. It is intended to be non-interactive and reproducible.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.loader import load_config, resolve_raw_csv_path, load_raw_data
from src.data.preprocessing import validate_dataframe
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
