#!/usr/bin/env python3
"""Analyze validation reconstruction errors by sensor and documented failure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from data.experiment_paths import resolve_experiment_paths
from data.understanding import DOCUMENTED_FAILURE_REPORTS
from data.window_dataset import WindowDataset
from models.lstm_autoencoder import LSTMAutoencoder


ROOT = Path(__file__).resolve().parents[1]


def _failure_mask(
    scores: pd.DataFrame,
    failure_windows: list[dict[str, str]],
) -> np.ndarray:
    mask = np.zeros(len(scores), dtype=bool)
    starts = scores["window_start"]
    ends = scores["window_end"]
    for failure in failure_windows:
        failure_start = pd.to_datetime(failure["start"])
        failure_end = pd.to_datetime(failure["end"])
        mask |= ((starts <= failure_end) & (ends >= failure_start)).to_numpy()
    return mask


def _score_feature_errors(
    model: LSTMAutoencoder,
    dataset: WindowDataset,
    *,
    batch_size: int,
) -> np.ndarray:
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    errors: list[np.ndarray] = []
    model.model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(model.device)
            reconstructed = model.model(batch)
            errors.append(
                ((batch - reconstructed) ** 2)
                .mean(dim=1)
                .detach()
                .cpu()
                .numpy()
            )
    if not errors:
        raise ValueError("No validation windows are available for scoring.")
    return np.concatenate(errors, axis=0)


def _summarize_sensor_errors(
    errors: np.ndarray,
    features: list[str],
    failure_mask: np.ndarray,
) -> pd.DataFrame:
    rows = []
    outside_mask = ~failure_mask
    for index, feature in enumerate(features):
        during_failure = errors[failure_mask, index]
        outside_failure = errors[outside_mask, index]
        rows.append({
            "sensor": feature,
            "failure_mean_mse": float(during_failure.mean()),
            "outside_failure_mean_mse": float(outside_failure.mean()),
            "failure_to_outside_mean_ratio": float(
                during_failure.mean() / outside_failure.mean()
            ),
            "failure_median_mse": float(np.median(during_failure)),
            "outside_failure_median_mse": float(np.median(outside_failure)),
            "failure_p95_mse": float(np.quantile(during_failure, 0.95)),
            "outside_failure_p95_mse": float(np.quantile(outside_failure, 0.95)),
            "failure_fraction_of_total_error": float(
                during_failure.mean() / errors[failure_mask].sum(axis=1).mean()
            ),
        })
    return pd.DataFrame(rows).sort_values("failure_mean_mse", ascending=False)


def _top_outside_failure_windows(
    *,
    scores: pd.DataFrame,
    errors: np.ndarray,
    failure_mask: np.ndarray,
    dataset: WindowDataset,
    validation: pd.DataFrame,
    features: list[str],
    state_features: list[str],
    window_size: int,
) -> pd.DataFrame:
    outside_indices = np.flatnonzero(~failure_mask)
    ranked = outside_indices[
        np.argsort(scores["reconstruction_error"].to_numpy()[outside_indices])[-10:][::-1]
    ]
    state_values = {
        feature: np.sort(validation[feature].dropna().unique())
        for feature in state_features
    }

    rows = []
    for rank, score_index in enumerate(ranked, start=1):
        start_index = dataset.valid_start_indices[score_index]
        window = validation.iloc[start_index : start_index + window_size]
        row: dict[str, object] = {
            "rank": rank,
            "window_start": scores.iloc[score_index]["window_start"],
            "window_end": scores.iloc[score_index]["window_end"],
            "reconstruction_error": float(scores.iloc[score_index]["reconstruction_error"]),
        }
        feature_errors = errors[score_index]
        for sensor_rank, feature_index in enumerate(
            np.argsort(feature_errors)[::-1][:5],
            start=1,
        ):
            row[f"top_sensor_{sensor_rank}"] = features[feature_index]
            row[f"top_sensor_{sensor_rank}_mse"] = float(feature_errors[feature_index])

        for feature in state_features:
            values = state_values[feature]
            if len(values) != 2:
                continue
            cutoff = (values[0] + values[1]) / 2
            higher_state = window[feature].to_numpy(dtype=float) > cutoff
            row[f"{feature}_higher_state_fraction"] = float(higher_state.mean())
            row[f"{feature}_state_switches"] = int(
                np.count_nonzero(higher_state[1:] != higher_state[:-1])
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _summarize_state_context(
    validation: pd.DataFrame,
    dataset: WindowDataset,
    state_features: list[str],
    failure_mask: np.ndarray,
) -> pd.DataFrame:
    starts = np.asarray(dataset.valid_start_indices, dtype=np.int64)
    window_ends = starts + dataset.window_size
    rows = []
    for feature in state_features:
        values = validation[feature].to_numpy(dtype=float)
        levels = np.sort(np.unique(values))
        if len(levels) != 2:
            continue

        higher_state = values > (levels[0] + levels[1]) / 2
        state_prefix = np.concatenate(([0], np.cumsum(higher_state, dtype=np.int64)))
        high_counts = state_prefix[window_ends] - state_prefix[starts]

        switches = np.zeros(len(values), dtype=bool)
        switches[1:] = higher_state[1:] != higher_state[:-1]
        switch_prefix = np.concatenate(([0], np.cumsum(switches, dtype=np.int64)))
        switch_counts = switch_prefix[window_ends] - switch_prefix[starts + 1]

        failure_fraction = high_counts[failure_mask] / dataset.window_size
        outside_fraction = high_counts[~failure_mask] / dataset.window_size
        failure_switches = switch_counts[failure_mask]
        outside_switches = switch_counts[~failure_mask]
        rows.append({
            "state_feature": feature,
            "lower_encoded_level": float(levels[0]),
            "higher_encoded_level": float(levels[1]),
            "validation_higher_state_row_fraction": float(higher_state.mean()),
            "failure_higher_state_fraction_mean": float(failure_fraction.mean()),
            "outside_higher_state_fraction_mean": float(outside_fraction.mean()),
            "failure_switches_per_window_mean": float(failure_switches.mean()),
            "outside_switches_per_window_mean": float(outside_switches.mean()),
            "failure_switches_per_window_median": float(np.median(failure_switches)),
            "outside_switches_per_window_median": float(np.median(outside_switches)),
        })
    return pd.DataFrame(rows)


def _save_distribution_plot(
    scores: pd.DataFrame,
    failure_mask: np.ndarray,
    output_path: Path,
) -> None:
    values = scores["reconstruction_error"].to_numpy(dtype=float)
    failure_values = values[failure_mask]
    outside_values = values[~failure_mask]
    bins = np.logspace(np.log10(values.min()), np.log10(values.max()), 60)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    axes[0].hist(outside_values, bins=bins, density=True, alpha=0.55, label="Outside documented failure")
    axes[0].hist(failure_values, bins=bins, density=True, alpha=0.6, label="Failure-overlap windows")
    axes[0].set_xscale("log")
    axes[0].set_title("Score density")
    axes[0].set_xlabel("Window reconstruction error (log scale)")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    axes[1].boxplot(
        [outside_values, failure_values],
        showfliers=False,
    )
    axes[1].set_xticks([1, 2])
    axes[1].set_xticklabels(["Outside failure", "Failure"])
    axes[1].set_yscale("log")
    axes[1].set_title("Score box plot (fliers hidden)")
    axes[1].set_ylabel("Window reconstruction error (log scale)")

    for group, label in ((outside_values, "Outside documented failure"), (failure_values, "Failure-overlap windows")):
        ordered = np.sort(group)
        empirical_cdf = np.arange(1, len(ordered) + 1) / len(ordered)
        axes[2].plot(ordered, empirical_cdf, label=label)
    axes[2].set_xscale("log")
    axes[2].set_title("Empirical CDF")
    axes[2].set_xlabel("Window reconstruction error (log scale)")
    axes[2].set_ylabel("Cumulative probability")
    axes[2].legend()

    fig.suptitle("Validation reconstruction-error distributions")
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _save_sensor_plot(summary: pd.DataFrame, output_path: Path) -> None:
    ordered = summary.sort_values("failure_mean_mse", ascending=True)
    positions = np.arange(len(ordered))
    width = 0.38
    fig, ax = plt.subplots(figsize=(12, 7), constrained_layout=True)
    ax.barh(
        positions - width / 2,
        ordered["failure_mean_mse"],
        height=width,
        label="Failure-overlap windows",
    )
    ax.barh(
        positions + width / 2,
        ordered["outside_failure_mean_mse"],
        height=width,
        label="Outside documented failure",
    )
    ax.set_yticks(positions)
    ax.set_yticklabels(ordered["sensor"])
    ax.set_xscale("log")
    ax.set_xlabel("Mean per-window sensor MSE (log scale)")
    ax.set_title("Per-sensor reconstruction error")
    ax.legend()
    ax.grid(True, axis="x", alpha=0.25)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze LSTM validation reconstruction errors.")
    parser.add_argument("--run-name", default="baseline")
    args = parser.parse_args()

    torch.set_num_threads(1)
    paths = resolve_experiment_paths(ROOT, args.run_name)
    metrics_dir = paths.metrics_dir
    figures_dir = paths.figures_dir
    figures_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads(
        (paths.model_dir / "config.json").read_text(encoding="utf-8")
    )
    preprocessing_summary = json.loads(
        (metrics_dir / "preprocessing_summary.json").read_text(encoding="utf-8")
    )
    validation = pd.read_csv(
        paths.processed_dir / "validation.csv",
        parse_dates=["timestamp"],
    )
    scores = pd.read_csv(
        metrics_dir / "lstm_validation_scores.csv",
        parse_dates=["window_start", "window_end"],
    )

    dataset = WindowDataset(
        validation,
        feature_columns=config["feature_columns"],
        timestamp_column="timestamp",
        window_size=int(config["window_size"]),
        stride=int(config["stride"]),
        max_gap_seconds=config["max_gap_seconds"],
    )
    timestamps = dataset.get_window_timestamps()
    if len(dataset) != len(scores) or not timestamps.equals(
        scores[["window_start", "window_end"]]
    ):
        raise RuntimeError("Validation score timestamps do not match the saved model windows.")

    model = LSTMAutoencoder.load(paths.model_dir)
    errors = _score_feature_errors(model, dataset, batch_size=128)
    score_values = scores["reconstruction_error"].to_numpy(dtype=float)
    if not np.allclose(errors.mean(axis=1), score_values, rtol=1e-5, atol=1e-5):
        raise RuntimeError("Per-sensor errors do not aggregate to the saved window scores.")

    validation_start = scores["window_start"].min()
    validation_end = scores["window_end"].max()
    failure_windows = [
        failure
        for failure in DOCUMENTED_FAILURE_REPORTS
        if pd.to_datetime(failure["start"]) <= validation_end
        and pd.to_datetime(failure["end"]) >= validation_start
    ]
    if not failure_windows:
        raise ValueError("No documented failure periods overlap the validation split.")
    failure_mask = _failure_mask(scores, failure_windows)
    if not failure_mask.any() or failure_mask.all():
        raise ValueError("Validation must contain both failure and outside-failure windows.")

    features = list(config["feature_columns"])
    sensor_summary = _summarize_sensor_errors(errors, features, failure_mask)
    detail = pd.DataFrame(
        errors,
        columns=[f"{feature}_mse" for feature in features],
    )
    detail.insert(0, "reconstruction_error", score_values)
    detail.insert(0, "window_end", scores["window_end"])
    detail.insert(0, "window_start", scores["window_start"])
    detail.to_csv(metrics_dir / "lstm_validation_sensor_errors.csv", index=False)
    sensor_summary.to_csv(metrics_dir / "lstm_sensor_error_summary.csv", index=False)

    state_features = preprocessing_summary.get("preprocessing", {}).get("state_features", [])
    state_summary = _summarize_state_context(
        validation,
        dataset,
        state_features,
        failure_mask,
    )
    state_summary.to_csv(metrics_dir / "lstm_state_context_summary.csv", index=False)
    top_windows = _top_outside_failure_windows(
        scores=scores,
        errors=errors,
        failure_mask=failure_mask,
        dataset=dataset,
        validation=validation,
        features=features,
        state_features=state_features,
        window_size=int(config["window_size"]),
    )
    top_windows.to_csv(metrics_dir / "lstm_top10_outside_failure_windows.csv", index=False)

    _save_distribution_plot(
        scores,
        failure_mask,
        figures_dir / "lstm_validation_score_distributions.png",
    )
    _save_sensor_plot(
        sensor_summary,
        figures_dir / "lstm_sensor_error_comparison.png",
    )

    failure_count = int(failure_mask.sum())
    outside_scores = score_values[~failure_mask]
    failure_scores = score_values[failure_mask]
    print(f"Validation windows: {len(scores):,}; failure-overlap: {failure_count:,}")
    print(
        "Overall score median (failure/outside): "
        f"{np.median(failure_scores):.6f} / {np.median(outside_scores):.6f}"
    )
    print("Per-sensor mean MSE, sorted by failure-period error:")
    print(sensor_summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print("Top outside-failure windows:")
    print(
        top_windows[
            [
                "rank",
                "window_start",
                "window_end",
                "reconstruction_error",
                "top_sensor_1",
                "top_sensor_1_mse",
                "top_sensor_2",
                "top_sensor_2_mse",
                "top_sensor_3",
                "top_sensor_3_mse",
            ]
        ].to_string(index=False)
    )
    print("Digital-state context (higher encoded state / switches per window):")
    print(state_summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("No threshold was selected.")


if __name__ == "__main__":
    main()
