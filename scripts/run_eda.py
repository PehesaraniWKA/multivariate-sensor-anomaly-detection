#!/usr/bin/env python3
"""Run Exploratory Data Analysis and save key outputs.

This script performs a compact EDA, saves a few important figures and a
summary markdown file. It is intended to be non-interactive and reproducible.
"""
from pathlib import Path
import json
import pandas as pd

from src.data.loader import load_config, resolve_raw_csv_path, load_raw_data
from src.data.preprocessing import validate_dataframe
from src.visualization.plots import (
    plot_time_series,
    plot_distribution,
    plot_correlation_matrix,
    _save_fig as savefig,
)


def main():
    repo_root = Path(__file__).resolve().parents[1]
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

    # Save findings markdown
    with open(out_metrics_dir / "eda_findings.md", "w") as f:
        f.write("# EDA Findings\n\n")
        f.write(f"Total observations: {len(df_valid)}\n\n")
        f.write(f"Number of features: {df_valid.shape[1]}\n\n")
        f.write("See results/figures/eda for selected figures and sensor_statistics.csv for numeric summaries.\n")

    print("EDA artifacts written to results/ (figures + metrics)")


if __name__ == "__main__":
    main()
