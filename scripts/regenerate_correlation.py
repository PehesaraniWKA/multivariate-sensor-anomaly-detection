#!/usr/bin/env python3
"""Regenerate a larger, high-resolution correlation matrix image.

Overwrites results/figures/eda/correlation_matrix.png with a clearer version.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from src.data.loader import load_config, resolve_raw_csv_path, load_raw_data
from src.data.preprocessing import validate_dataframe


def main():
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(Path(repo_root) / "configs" / "config.yaml")
    timestamp_column = cfg.get("data", {}).get("timestamp_column", "timestamp")
    raw_path = resolve_raw_csv_path(cfg.get("data", {}).get("raw_dir", "data/raw"), cfg.get("data", {}).get("dataset_filename"), config_path=Path(repo_root) / "configs" / "config.yaml")

    df = load_raw_data(raw_path, parse_dates=True, timestamp_column=timestamp_column)
    df_valid, _ = validate_dataframe(df, timestamp_column=timestamp_column)

    numeric_cols = df_valid.select_dtypes(include=["number"]).columns.tolist()
    corr = df_valid[numeric_cols].corr()

    # Choose figure size scaled to number of columns (square)
    n = len(numeric_cols)
    size = max(12, n * 0.5)
    fig, ax = plt.subplots(figsize=(size, size))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", ax=ax, square=True, cbar_kws={"shrink": 0.6})
    ax.set_title("Correlation matrix (high-res)")

    out_path = Path(repo_root) / "results" / "figures" / "eda" / "correlation_matrix.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Wrote high-res correlation matrix to", out_path)


if __name__ == "__main__":
    main()
