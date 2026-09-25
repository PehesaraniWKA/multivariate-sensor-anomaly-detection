"""Reusable plotting utilities for EDA (matplotlib / seaborn).

Functions are lightweight and save figures to disk for non-interactive use.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


def savefig(fig, path: Path, dpi: int = 150):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)


def plot_time_series(df: pd.DataFrame, timestamp_col: str, sensors, title: str = None):
    fig, ax = plt.subplots(figsize=(12, 4 + len(sensors) * 0.6))
    for col in sensors:
        ax.plot(df[timestamp_col], df[col], label=col)
    ax.set_xlabel(timestamp_col)
    ax.set_ylabel("value")
    if title:
        ax.set_title(title)
    ax.legend(loc="upper right", fontsize="small")
    return fig


def plot_distribution(df: pd.DataFrame, col: str, bins: int = 50):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(df[col].dropna(), bins=bins, kde=True, ax=ax)
    ax.set_title(f"Distribution: {col}")
    return fig


def plot_box(df: pd.DataFrame, col: str):
    fig, ax = plt.subplots(figsize=(6, 3))
    sns.boxplot(x=df[col], ax=ax)
    ax.set_title(f"Boxplot: {col}")
    return fig


def plot_correlation_matrix(df: pd.DataFrame, cols=None, cmap="vlag"):
    if cols is None:
        cols = df.select_dtypes(include=[np.number]).columns.tolist()
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(max(6, len(cols) * 0.3), max(6, len(cols) * 0.3)))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=cmap, ax=ax, square=True)
    ax.set_title("Correlation matrix")
    return fig


def mark_failure_periods(ax, periods, timestamp_col="timestamp", y_min=None, y_max=None, color="red", alpha=0.2):
    """Draw translucent rectangles on axis `ax` for each (start, end) in periods.

    periods: iterable of (start_timestamp, end_timestamp)
    """
    for start, end in periods:
        ax.axvspan(start, end, color=color, alpha=alpha)
    return ax
"""Visualization helpers for EDA and anomaly results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_anomaly_scores(*args, **kwargs):
    """Plot anomaly scores over time.

    Raises:
        NotImplementedError: Always, until a later phase implements plotting.
    """
    raise NotImplementedError("Anomaly-score visualization is not implemented yet.")


def _save_fig(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_timeline_coverage(
    timestamps: pd.Series,
    output_path: str | Path,
) -> Path:
    """Plot daily record counts across the full dataset timeline."""
    ts = pd.to_datetime(timestamps)
    daily = ts.dt.floor("D").value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(daily.index, daily.values, color="#1f4e79", linewidth=1.2)
    ax.fill_between(daily.index, daily.values, color="#1f4e79", alpha=0.25)
    ax.set_title("MetroPT-3 full timeline coverage (records per day)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Number of records")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    return _save_fig(fig, Path(output_path))


def plot_missing_values_by_column(
    df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot missing-value counts by column."""
    missing = df.isna().sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x=missing.index, y=missing.values, ax=ax, color="#b85c38")
    ax.set_title("Missing values by column")
    ax.set_xlabel("Column")
    ax.set_ylabel("Missing value count")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, axis="y", alpha=0.3)
    return _save_fig(fig, Path(output_path))


def plot_sampling_interval_distribution(
    interval_seconds: pd.Series,
    output_path: str | Path,
    max_seconds_display: float | None = None,
) -> Path:
    """Plot distribution of timestamp differences in seconds."""
    values = interval_seconds.astype(float)
    note = ""
    if max_seconds_display is not None:
        n_clipped = int((values > max_seconds_display).sum())
        values = values[values <= max_seconds_display]
        note = f" (clipped display at {max_seconds_display:g}s; {n_clipped:,} larger gaps excluded)"

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(values, bins=50, color="#2f6f4e", edgecolor="white")
    ax.set_title(f"Distribution of sampling intervals{note}")
    ax.set_xlabel("Interval between consecutive timestamps (seconds)")
    ax.set_ylabel("Count")
    ax.grid(True, axis="y", alpha=0.3)
    return _save_fig(fig, Path(output_path))


def plot_sensor_distributions(
    df: pd.DataFrame,
    columns: list[str],
    output_path: str | Path,
) -> Path:
    """Plot basic distributions for selected analogue sensor columns."""
    cols = [c for c in columns if c in df.columns]
    n = len(cols)
    if n == 0:
        raise ValueError("No sensor columns available to plot.")

    n_cols = 3
    n_rows = (n + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3.2 * n_rows))
    axes_list = list(axes.ravel()) if n > 1 else [axes]
    for i, col in enumerate(cols):
        ax = axes_list[i]
        sns.histplot(df[col], bins=40, ax=ax, color="#345995")
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
    for j in range(len(cols), len(axes_list)):
        axes_list[j].axis("off")
    fig.suptitle("Basic analogue sensor distributions", y=1.01)
    fig.tight_layout()
    return _save_fig(fig, Path(output_path))


def create_data_understanding_figures(
    df: pd.DataFrame,
    summary: dict[str, Any],
    figures_dir: str | Path,
    timestamp_column: str = "timestamp",
) -> dict[str, str]:
    """Create and save Phase-2 data-understanding figures."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    interval_seconds = summary["_interval_seconds_for_plots"]
    analogue_cols = summary["column_groups"]["analogue"]

    paths = {
        "timeline_coverage": str(
            plot_timeline_coverage(
                df[timestamp_column],
                figures_dir / "01_timeline_coverage.png",
            )
        ),
        "missing_values": str(
            plot_missing_values_by_column(
                df,
                figures_dir / "02_missing_values_by_column.png",
            )
        ),
        "sampling_intervals": str(
            plot_sampling_interval_distribution(
                interval_seconds,
                figures_dir / "03_sampling_interval_distribution.png",
                max_seconds_display=60.0,
            )
        ),
        "sensor_distributions": str(
            plot_sensor_distributions(
                df,
                analogue_cols,
                figures_dir / "04_sensor_distributions.png",
            )
        ),
    }
    return paths
