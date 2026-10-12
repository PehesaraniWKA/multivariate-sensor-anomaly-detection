"""Visualization helpers for EDA and anomaly results.

This module centralizes a small set of plotting helpers used by the EDA
notebook and non-interactive scripts. Functions save figures to disk so the
notebook can remain lightweight.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np


def _save_fig(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_time_series(df: pd.DataFrame, timestamp_col: str, sensors: Sequence[str], title: str | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 4 + len(sensors) * 0.6))
    for col in sensors:
        ax.plot(df[timestamp_col], df[col], label=col)
    ax.set_xlabel(timestamp_col)
    ax.set_ylabel("value")
    if title:
        ax.set_title(title)
    ax.legend(loc="upper right", fontsize="small")
    return fig


def plot_distribution(df: pd.DataFrame, col: str, bins: int = 50) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(df[col].dropna(), bins=bins, kde=True, ax=ax)
    ax.set_title(f"Distribution: {col}")
    return fig


def plot_box(df: pd.DataFrame, col: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 3))
    sns.boxplot(x=df[col], ax=ax)
    ax.set_title(f"Boxplot: {col}")
    return fig


def plot_correlation_matrix(df: pd.DataFrame, cols: Sequence[str] | None = None, cmap: str = "vlag") -> plt.Figure:
    if cols is None:
        cols = df.select_dtypes(include=[np.number]).columns.tolist()
    corr = df[list(cols)].corr()
    fig, ax = plt.subplots(figsize=(max(6, len(cols) * 0.3), max(6, len(cols) * 0.3)))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=cmap, ax=ax, square=True)
    ax.set_title("Correlation matrix")
    return fig


def mark_failure_periods(ax: plt.Axes, periods: Iterable[tuple[Any, Any]], color: str = "red", alpha: float = 0.2) -> plt.Axes:
    for start, end in periods:
        ax.axvspan(start, end, color=color, alpha=alpha)
    return ax


def plot_anomaly_scores(
    timestamps: pd.Series | Sequence[Any],
    scores: Sequence[float],
    *,
    threshold: float | None = None,
    failure_windows: Iterable[tuple[Any, Any]] | None = None,
    output_path: str | Path | None = None,
    title: str = "Anomaly score timeline",
) -> plt.Figure | Path:
    """Plot anomaly scores against time and highlight known failure periods."""
    ts = pd.to_datetime(timestamps)
    score_arr = np.asarray(scores, dtype=float)
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(ts, score_arr, color="#1f77b4", linewidth=1.2, label="anomaly score")
    if threshold is not None:
        ax.axhline(threshold, color="#d62728", linestyle="--", linewidth=1.5, label=f"decision threshold = {threshold:.3f}")
    if failure_windows is not None:
        for start, end in failure_windows:
            ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="red", alpha=0.12)
    ax.set_title(title)
    ax.set_xlabel("timestamp")
    ax.set_ylabel("anomaly score")
    ax.grid(alpha=0.25)
    if threshold is not None:
        ax.legend(loc="upper right")
    if output_path is not None:
        return _save_fig(fig, Path(output_path))
    return fig


def plot_timeline_coverage(timestamps: pd.Series, output_path: str | Path) -> Path:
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


def plot_missing_values_by_column(df: pd.DataFrame, output_path: str | Path) -> Path:
    missing = df.isna().sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x=missing.index, y=missing.values, ax=ax, color="#b85c38")
    ax.set_title("Missing values by column")
    ax.set_xlabel("Column")
    ax.set_ylabel("Missing value count")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, axis="y", alpha=0.3)
    return _save_fig(fig, Path(output_path))


def plot_sampling_interval_distribution(interval_seconds: pd.Series, output_path: str | Path, max_seconds_display: float | None = None) -> Path:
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


def plot_sensor_distributions(df: pd.DataFrame, columns: Sequence[str], output_path: str | Path) -> Path:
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
        sns.histplot(df[col].dropna(), bins=40, ax=ax, color="#345995")
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
    for j in range(len(cols), len(axes_list)):
        axes_list[j].axis("off")
    fig.suptitle("Basic analogue sensor distributions", y=1.01)
    fig.tight_layout()
    return _save_fig(fig, Path(output_path))


def create_data_understanding_figures(df: pd.DataFrame, summary: dict[str, Any], figures_dir: str | Path, timestamp_column: str = "timestamp") -> dict[str, str]:
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    interval_seconds = summary.get("_interval_seconds_for_plots")
    analogue_cols = summary.get("column_groups", {}).get("analogue", [])

    paths = {
        "timeline_coverage": str(plot_timeline_coverage(df[timestamp_column], figures_dir / "01_timeline_coverage.png")),
        "missing_values": str(plot_missing_values_by_column(df, figures_dir / "02_missing_values_by_column.png")),
        "sampling_intervals": str(plot_sampling_interval_distribution(interval_seconds, figures_dir / "03_sampling_interval_distribution.png", max_seconds_display=60.0)),
        "sensor_distributions": str(plot_sensor_distributions(df, analogue_cols, figures_dir / "04_sensor_distributions.png")),
    }
    return paths
