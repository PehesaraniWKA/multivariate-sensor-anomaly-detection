#!/usr/bin/env python3
"""Compare baseline and mixed-scaling LSTM validation reconstruction errors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.experiment_paths import resolve_experiment_paths
from data.understanding import DOCUMENTED_FAILURE_REPORTS


def _failure_mask(scores: pd.DataFrame) -> np.ndarray:
    mask = np.zeros(len(scores), dtype=bool)
    for failure in DOCUMENTED_FAILURE_REPORTS:
        start = pd.to_datetime(failure["start"])
        end = pd.to_datetime(failure["end"])
        mask |= (
            (scores["window_start"] <= end)
            & (scores["window_end"] >= start)
        ).to_numpy()
    return mask


def _load_scores(metrics_dir: Path) -> pd.DataFrame:
    path = metrics_dir / "lstm_validation_scores.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing validation scores: {path}")
    return pd.read_csv(path, parse_dates=["window_start", "window_end"])


def _failure_three() -> dict[str, str]:
    return next(
        failure for failure in DOCUMENTED_FAILURE_REPORTS if failure["id"] == "3"
    )


def _values_with_gap_breaks(
    timestamps: pd.Series,
    values: pd.Series,
    *,
    max_gap_seconds: float,
) -> np.ndarray:
    plotted = values.to_numpy(dtype=float).copy()
    gaps = pd.to_datetime(timestamps).diff().dt.total_seconds().to_numpy()
    plotted[gaps > max_gap_seconds] = np.nan
    return plotted


def _save_score_comparison_plot(
    baseline: pd.DataFrame,
    experiment: pd.DataFrame,
    *,
    run_name: str,
    score_gap_limit: float,
    output_path: Path,
) -> None:
    failure = _failure_three()
    failure_start = pd.Timestamp(failure["start"])
    failure_end = pd.Timestamp(failure["end"])
    july_burst_start = pd.Timestamp("2020-07-08 17:40:00")
    july_burst_end = pd.Timestamp("2020-07-08 18:05:00")
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(16, 9),
        gridspec_kw={"height_ratios": [1.35, 1]},
        constrained_layout=True,
    )
    for ax, scores, label in (
        (axes[0, 0], baseline, "Experiment A — all numeric features standardized"),
        (axes[0, 1], experiment, f"Experiment B — {run_name}"),
    ):
        ax.plot(
            scores["window_start"],
            _values_with_gap_breaks(
                scores["window_start"],
                scores["reconstruction_error"],
                max_gap_seconds=score_gap_limit,
            ),
            color="#2b6cb0",
            linewidth=0.55,
            rasterized=True,
        )
        ax.axvspan(
            failure_start,
            failure_end,
            color="#d62728",
            alpha=0.17,
            label="Documented failure #3",
        )
        ax.axvspan(
            july_burst_start,
            july_burst_end,
            color="#ff9f1c",
            alpha=0.2,
            label="July 8 high-score burst",
        )
        ax.set_title(label)
        ax.set_ylabel("Reconstruction error (run-specific scale)")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.22)
        ax.legend(loc="upper right")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[0, 0].set_xlabel("Validation window start")
    axes[0, 1].set_xlabel("Validation window start")

    failure_mask = _failure_mask(baseline)
    for ax, scores, label in (
        (axes[1, 0], baseline, "Experiment A score distributions"),
        (axes[1, 1], experiment, f"Experiment B ({run_name}) score distributions"),
    ):
        values = scores["reconstruction_error"].to_numpy(dtype=float)
        positive_values = values[values > 0]
        bins = np.logspace(
            np.log10(positive_values.min()),
            np.log10(positive_values.max()),
            55,
        )
        ax.hist(
            values[~failure_mask],
            bins=bins,
            density=True,
            alpha=0.6,
            label="Outside documented failure #3",
            color="#4c78a8",
        )
        ax.hist(
            values[failure_mask],
            bins=bins,
            density=True,
            alpha=0.65,
            label="Failure #3 overlap",
            color="#e45756",
        )
        ax.set_xscale("log")
        ax.set_title(label)
        ax.set_xlabel("Reconstruction error (run-specific scale, log)")
        ax.set_ylabel("Density")
        ax.grid(True, alpha=0.22)
        ax.legend()

    fig.suptitle(
        "Matched validation windows: reconstruction scores by preprocessing experiment"
    )
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _raw_context_analysis(
    raw_csv: Path,
    metrics_dir: Path,
    figures_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = ["timestamp", "DV_pressure", "Reservoirs", "TP3", "COMP", "Towers"]
    raw = pd.read_csv(raw_csv, usecols=columns, parse_dates=["timestamp"])
    raw = raw.sort_values("timestamp").reset_index(drop=True)

    failure = _failure_three()
    failure_start = pd.Timestamp(failure["start"])
    failure_end = pd.Timestamp(failure["end"])
    validation_start = pd.Timestamp("2020-06-05")
    validation_end = pd.Timestamp("2020-07-15")
    in_validation = raw["timestamp"].between(validation_start, validation_end)
    in_failure = raw["timestamp"].between(failure_start, failure_end)
    groups = [
        ("failure_3", in_failure),
        ("outside_failure_3_in_validation", in_validation & ~in_failure),
    ]

    rows: list[dict[str, float | int | str]] = []
    for group_name, group_mask in groups:
        for state_name, state_mask in (
            ("all", pd.Series(True, index=raw.index)),
            ("COMP_0", raw["COMP"] == 0),
            ("COMP_1", raw["COMP"] == 1),
        ):
            values = raw.loc[group_mask & state_mask, "DV_pressure"].dropna()
            if values.empty:
                continue
            rows.append({
                "period": group_name,
                "compressor_state": state_name,
                "rows": int(values.size),
                "mean": float(values.mean()),
                "std": float(values.std()),
                "p05": float(values.quantile(0.05)),
                "median": float(values.median()),
                "p95": float(values.quantile(0.95)),
            })
    context_summary = pd.DataFrame(rows)
    context_summary.to_csv(metrics_dir / "lstm_raw_dv_pressure_context.csv", index=False)
    july_summary_rows: list[dict[str, float | int | str]] = []
    july_stats_start = pd.Timestamp("2020-07-08 17:40:00")
    july_stats_end = pd.Timestamp("2020-07-08 18:05:00")
    july_stats = raw[raw["timestamp"].between(july_stats_start, july_stats_end)]
    for feature in ("Reservoirs", "TP3"):
        values = july_stats[feature].dropna()
        july_summary_rows.append({
            "feature": feature,
            "rows": int(values.size),
            "minimum": float(values.min()),
            "p05": float(values.quantile(0.05)),
            "median": float(values.median()),
            "p95": float(values.quantile(0.95)),
            "maximum": float(values.max()),
        })
    for feature in ("COMP", "Towers"):
        values = july_stats[feature].dropna().to_numpy(dtype=float)
        july_summary_rows.append({
            "feature": feature,
            "rows": int(values.size),
            "state_0_fraction": float(np.mean(values == 0)),
            "state_1_fraction": float(np.mean(values == 1)),
            "state_switches": int(np.count_nonzero(values[1:] != values[:-1])),
        })
    july_summary = pd.DataFrame(july_summary_rows)
    july_summary.to_csv(
        metrics_dir / "lstm_july8_raw_context_summary.csv",
        index=False,
    )

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(15, 10),
        gridspec_kw={"height_ratios": [1.15, 1, 0.5]},
        constrained_layout=True,
    )
    pressure_start = pd.Timestamp("2020-06-04")
    pressure_end = pd.Timestamp("2020-06-09")
    pressure_context = raw[raw["timestamp"].between(pressure_start, pressure_end)]
    axes[0].plot(
        pressure_context["timestamp"],
        _values_with_gap_breaks(
            pressure_context["timestamp"],
            pressure_context["DV_pressure"],
            max_gap_seconds=60,
        ),
        color="#2b6cb0",
        linewidth=0.55,
        rasterized=True,
    )
    axes[0].axvspan(failure_start, failure_end, color="#d62728", alpha=0.17)
    axes[0].axvline(
        pd.Timestamp("2020-06-08 16:00:00"),
        color="#ff9f1c",
        linestyle="--",
        label="Report notes maintenance on June 8",
    )
    axes[0].set_title("Raw DV_pressure around documented failure #3")
    axes[0].set_ylabel("DV_pressure (raw units)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.22)

    burst_start = pd.Timestamp("2020-07-08 17:30:00")
    burst_end = pd.Timestamp("2020-07-08 18:15:00")
    burst = raw[raw["timestamp"].between(burst_start, burst_end)]
    axes[1].plot(
        burst["timestamp"],
        _values_with_gap_breaks(
            burst["timestamp"],
            burst["Reservoirs"],
            max_gap_seconds=60,
        ),
        color="#2b6cb0",
        linewidth=0.8,
        label="Reservoirs (raw)",
    )
    axes[1].set_ylabel("Reservoirs (raw units)", color="#2b6cb0")
    axes[1].tick_params(axis="y", labelcolor="#2b6cb0")
    twin = axes[1].twinx()
    twin.plot(
        burst["timestamp"],
        _values_with_gap_breaks(
            burst["timestamp"],
            burst["TP3"],
            max_gap_seconds=60,
        ),
        color="#f58518",
        linewidth=0.8,
        label="TP3 (raw)",
    )
    twin.set_ylabel("TP3 (raw units)", color="#f58518")
    twin.tick_params(axis="y", labelcolor="#f58518")
    axes[1].set_title("Raw Reservoirs and TP3 during the July 8 high-score burst")
    axes[1].grid(True, alpha=0.22)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    lines, labels = axes[1].get_legend_handles_labels()
    twin_lines, twin_labels = twin.get_legend_handles_labels()
    axes[1].legend(lines + twin_lines, labels + twin_labels, loc="upper right")

    axes[2].step(
        burst["timestamp"],
        _values_with_gap_breaks(
            burst["timestamp"],
            burst["COMP"],
            max_gap_seconds=60,
        ),
        where="post",
        label="COMP",
        color="#54a24b",
    )
    axes[2].step(
        burst["timestamp"],
        _values_with_gap_breaks(
            burst["timestamp"],
            burst["Towers"],
            max_gap_seconds=60,
        ),
        where="post",
        label="Towers",
        color="#b279a2",
    )
    axes[2].set_title("Digital operating states during the July 8 burst")
    axes[2].set_xlabel("Timestamp")
    axes[2].set_ylabel("Encoded state")
    axes[2].set_ylim(-0.1, 1.1)
    axes[2].grid(True, alpha=0.22)
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[2].legend(loc="upper right")

    fig.savefig(figures_dir / "lstm_raw_context_failure3_july8.png", dpi=180)
    plt.close(fig)
    return context_summary, july_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare baseline and mixed-scaling LSTM validation results."
    )
    parser.add_argument("--run-name", default="mixed_scaling")
    args = parser.parse_args()
    if args.run_name == "baseline":
        parser.error("--run-name must identify a non-baseline experiment.")

    root = Path(__file__).resolve().parents[1]
    baseline_paths = resolve_experiment_paths(root, "baseline")
    experiment_paths = resolve_experiment_paths(root, args.run_name)
    baseline_scores = _load_scores(baseline_paths.metrics_dir)
    experiment_scores = _load_scores(experiment_paths.metrics_dir)
    baseline_model_config = json.loads(
        (baseline_paths.model_dir / "config.json").read_text(encoding="utf-8")
    )
    experiment_model_config = json.loads(
        (experiment_paths.model_dir / "config.json").read_text(encoding="utf-8")
    )

    timestamp_columns = ["window_start", "window_end"]
    if not baseline_scores[timestamp_columns].equals(
        experiment_scores[timestamp_columns]
    ):
        raise ValueError(
            "Baseline and experiment windows differ; comparison requires identical "
            "validation timestamps."
        )

    failure_mask = _failure_mask(baseline_scores)
    if not failure_mask.any() or failure_mask.all():
        raise ValueError("Validation must include failure and outside-failure windows.")
    summary_rows = []
    for run_name, scores in (
        ("baseline", baseline_scores),
        (args.run_name, experiment_scores),
    ):
        values = scores["reconstruction_error"].to_numpy(dtype=float)
        summary_rows.append({
            "run_name": run_name,
            "validation_windows": len(values),
            "failure_windows": int(failure_mask.sum()),
            "failure_mean": float(values[failure_mask].mean()),
            "failure_median": float(np.median(values[failure_mask])),
            "failure_p95": float(np.quantile(values[failure_mask], 0.95)),
            "outside_failure_mean": float(values[~failure_mask].mean()),
            "outside_failure_median": float(np.median(values[~failure_mask])),
            "outside_failure_p95": float(np.quantile(values[~failure_mask], 0.95)),
        })

    baseline_sensors_path = baseline_paths.metrics_dir / "lstm_sensor_error_summary.csv"
    experiment_sensors_path = experiment_paths.metrics_dir / "lstm_sensor_error_summary.csv"
    if not baseline_sensors_path.is_file() or not experiment_sensors_path.is_file():
        raise FileNotFoundError(
            "Run scripts/analyze_lstm_validation_scores.py for both experiments first."
        )
    baseline_sensors = pd.read_csv(baseline_sensors_path)
    experiment_sensors = pd.read_csv(experiment_sensors_path)
    if set(baseline_sensors["sensor"]) != set(experiment_sensors["sensor"]):
        raise ValueError("Baseline and experiment sensor feature sets differ.")

    sensor_comparison = baseline_sensors.merge(
        experiment_sensors,
        on="sensor",
        suffixes=("_baseline", f"_{args.run_name}"),
        validate="one_to_one",
    )
    for metric in (
        "failure_mean_mse",
        "outside_failure_mean_mse",
        "failure_to_outside_mean_ratio",
    ):
        sensor_comparison[f"{metric}_change"] = (
            sensor_comparison[f"{metric}_{args.run_name}"]
            - sensor_comparison[f"{metric}_baseline"]
        )

    experiment_paths.metrics_dir.mkdir(parents=True, exist_ok=True)
    experiment_paths.figures_dir.mkdir(parents=True, exist_ok=True)
    summary_path = experiment_paths.metrics_dir / "lstm_scaling_comparison.csv"
    sensor_path = experiment_paths.metrics_dir / "lstm_scaling_sensor_comparison.csv"
    for row, scores in zip(summary_rows, (baseline_scores, experiment_scores)):
        failure_mask = _failure_mask(scores)
        row["failure_to_outside_median_ratio"] = float(
            scores.loc[failure_mask, "reconstruction_error"].median()
            / scores.loc[~failure_mask, "reconstruction_error"].median()
        )
    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(summary_path, index=False)
    sensor_comparison.to_csv(sensor_path, index=False)
    score_plot_path = experiment_paths.figures_dir / "lstm_scaling_score_comparison.png"
    score_gap_limit = max(
        float(baseline_model_config.get("stride", 1))
        * float(baseline_model_config.get("max_gap_seconds", 60)),
        float(experiment_model_config.get("stride", 1))
        * float(experiment_model_config.get("max_gap_seconds", 60)),
    )
    _save_score_comparison_plot(
        baseline_scores,
        experiment_scores,
        run_name=args.run_name,
        score_gap_limit=score_gap_limit,
        output_path=score_plot_path,
    )
    raw_summary, july_summary = _raw_context_analysis(
        root / "data" / "raw" / "MetroPT3(AirCompressor).csv",
        experiment_paths.metrics_dir,
        experiment_paths.figures_dir,
    )

    print(summary_frame.to_string(index=False))
    print(f"Saved run summary: {summary_path}")
    print(f"Saved sensor comparison: {sensor_path}")
    print(f"Saved score distributions and timelines: {score_plot_path}")
    print(
        "Saved raw context plot: "
        f"{experiment_paths.figures_dir / 'lstm_raw_context_failure3_july8.png'}"
    )
    print("Raw DV_pressure summary around failure #3:")
    print(raw_summary.to_string(index=False))
    print("Raw July 8 Reservoirs/TP3 and state context:")
    print(july_summary.to_string(index=False))
    print("No anomaly threshold was selected.")


if __name__ == "__main__":
    main()
