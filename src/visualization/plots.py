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
    figure_size = max(10, len(cols) * 0.75)
    fig, ax = plt.subplots(figsize=(figure_size, figure_size))
    sns.heatmap(
        corr,
        annot=True,
        annot_kws={"size": 7},
        fmt=".2f",
        cmap=cmap,
        ax=ax,
        square=True,
    )
    ax.tick_params(axis="both", labelsize=8)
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


def _align_score_series_to_timestamps(
    timestamps: pd.Series | Sequence[Any],
    score_series: Sequence[float],
) -> tuple[pd.Series, np.ndarray]:
    """Align score values to the available timestamp index when score arrays are window-level.

    Some downstream code passes raw observation timestamps alongside window-level
    anomaly scores. In that case, the score series is longer than the timestamp
    index, so the safest behavior is to truncate to the shared length instead of
    crashing during plotting.
    """
    ts = pd.to_datetime(pd.Series(timestamps), errors="coerce")
    score_arr = np.asarray(score_series, dtype=float)
    if len(ts) == len(score_arr):
        return ts, score_arr

    common_len = min(len(ts), len(score_arr))
    if common_len <= 0:
        return ts.iloc[:0], score_arr[:0]

    return ts.iloc[:common_len].reset_index(drop=True), score_arr[:common_len]


def plot_event_sensor_summary(
    df: pd.DataFrame,
    timestamps: pd.Series | Sequence[Any],
    score_series: Sequence[float],
    sensor_contributions: pd.DataFrame,
    *,
    event_id: int,
    event_start: Any,
    event_end: Any,
    top_n: int = 5,
    output_path: str | Path | None = None,
) -> plt.Figure | Path:
    """Plot one representative anomaly event and its dominant sensors.

    The interpretation focuses on which sensors exhibited the largest reconstruction
    error during the event; it does not imply causal fault origin.
    """
    event_rows = sensor_contributions[sensor_contributions["event_id"] == event_id].sort_values("rank").head(top_n)
    if event_rows.empty:
        raise ValueError(f"No sensor contributions found for event_id={event_id}")

    top_sensors = event_rows["sensor"].tolist()
    ts, score_arr = _align_score_series_to_timestamps(timestamps, score_series)
    event_mask = (ts >= pd.Timestamp(event_start)) & (ts <= pd.Timestamp(event_end))
    event_df = df[(pd.to_datetime(df["timestamp"]) >= pd.Timestamp(event_start)) & (pd.to_datetime(df["timestamp"]) <= pd.Timestamp(event_end))].copy()

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    if event_mask.any():
        axes[0].plot(ts[event_mask], score_arr[event_mask], color="#1f77b4")
    else:
        axes[0].plot(ts, score_arr, color="#1f77b4", alpha=0.5)
    axes[0].axvspan(pd.Timestamp(event_start), pd.Timestamp(event_end), color="red", alpha=0.12)
    axes[0].set_title(f"Anomaly score during event {event_id}")
    axes[0].set_ylabel("anomaly score")
    axes[0].grid(alpha=0.25)

    for sensor in top_sensors:
        axes[1].plot(pd.to_datetime(event_df["timestamp"]), event_df[sensor], label=sensor)
    axes[1].set_title("Top contributing sensors during the event")
    axes[1].set_xlabel("timestamp")
    axes[1].set_ylabel("sensor value")
    axes[1].legend(loc="upper right", fontsize="small")
    axes[1].grid(alpha=0.25)
    fig.suptitle(
        "Sensor interpretation: the largest reconstruction error identifies the most anomalous sensors during this event, "
        "without implying causation.",
        fontsize=10,
    )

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
