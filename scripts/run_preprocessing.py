#!/usr/bin/env python3
"""Validate, split, segment-resample, and scale MetroPT-3 data."""
from pathlib import Path
import sys
import argparse
import json

import pandas as pd

try:
    from data.experiment_paths import resolve_experiment_paths
    from data.loader import load_config, resolve_raw_csv_path, load_raw_data
    from data.preprocessing import (
        validate_dataframe,
        chronological_split,
        timestamp_split,
        prepare_time_series_split,
        prepare_causal_time_series_split,
        scale_splits,
        save_preprocessing_summary,
    )
    from data.understanding import (
        ANALOGUE_CANDIDATES,
        DIGITAL_CANDIDATES,
        DOCUMENTED_FAILURE_REPORTS,
    )
    from data.window_dataset import filter_failure_windows
    from data.window_dataset import valid_window_start_indices
except Exception as exc:
    print("Failed to import project modules:", exc)
    sys.exit(2)


def main():
    parser = argparse.ArgumentParser(description="Preprocess MetroPT-3 for an experiment.")
    parser.add_argument("--run-name", default="baseline")
    parser.add_argument(
        "--scaling-method",
        choices=["standard", "continuous_only", "none"],
        default=None,
        help="Override the configured scaling method for this run.",
    )
    parser.add_argument(
        "--preprocessing-mode",
        choices=["retrospective", "causal"],
        default=None,
        help="Override the preprocessing mode for an isolated experiment.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    config_path = repo_root / "configs" / "config.yaml"
    cfg = load_config(config_path)
    if args.run_name == "baseline" and args.scaling_method is not None:
        raise ValueError(
            "Do not override baseline scaling in-place; use --run-name for an isolated experiment."
        )
    paths = resolve_experiment_paths(
        repo_root,
        args.run_name,
        baseline_processed_dir=cfg.get("data", {}).get("processed_dir", "data/processed"),
    )

    raw_dir = cfg.get("data", {}).get("raw_dir", "data/raw")
    dataset_filename = cfg.get("data", {}).get("dataset_filename", None)
    timestamp_column = cfg.get("data", {}).get("timestamp_column", cfg.get("timestamp_column", "timestamp"))

    raw_path = resolve_raw_csv_path(raw_dir, dataset_filename, config_path=config_path)
    print("Loading raw CSV:", raw_path)
    df = load_raw_data(raw_path, parse_dates=True, timestamp_column=timestamp_column)

    print("Validating dataframe before chronological splitting.")
    df_valid, report = validate_dataframe(
        df,
        timestamp_column=timestamp_column,
        analogue_candidates=ANALOGUE_CANDIDATES,
        digital_candidates=DIGITAL_CANDIDATES,
    )

    split_cfg = cfg.get("split") or {}
    strategy = split_cfg.get("strategy", "fraction")

    if strategy == "timestamp":
        splits = timestamp_split(
            df_valid,
            timestamp_column=timestamp_column,
            train_end=split_cfg["train_end"],
            validation_end=split_cfg["validation_end"],
        )
    else:
        splits = chronological_split(
            df_valid,
            timestamp_column=timestamp_column,
            train_frac=float(split_cfg.get("train_frac", 0.7)),
            val_frac=float(split_cfg.get("val_frac", 0.15)),
            test_frac=float(split_cfg.get("test_frac", 0.15)),
        )
    raw_split_sizes = {
        name: int(len(splits[name])) for name in ("train", "validation", "test")
    }
    raw_splits = {
        name: splits[name].copy()
        for name in ("train", "validation", "test")
    }

    preprocessing_cfg = cfg.get("preprocessing") or {}
    max_gap_seconds = preprocessing_cfg.get("max_contiguous_gap_seconds", 60)
    resampling_rule = preprocessing_cfg.get("resampling_rule", "10s")
    missing_value_strategy = preprocessing_cfg.get("missing_value_strategy", "interpolate")
    preprocessing_mode = (
        args.preprocessing_mode
        or preprocessing_cfg.get("mode", "retrospective")
    )
    if preprocessing_mode not in {"retrospective", "causal"}:
        raise ValueError("preprocessing mode must be 'retrospective' or 'causal'")
    alarm_policy = cfg.get("alarm_policy") or {}
    matched_policy = alarm_policy.get("matched_comparison") or {}
    window_size = int(
        matched_policy.get(
            "window_size",
            (cfg.get("lstm") or {}).get("window_size", 60),
        )
    )
    stride = int(
        matched_policy.get(
            "stride",
            (cfg.get("lstm") or {}).get("stride", 1),
        )
    )

    # Resample each chronological split independently and never bridge outages.
    numeric_cols = [
        c for c in df_valid.select_dtypes(include=["number"]).columns if c != timestamp_column
    ]
    state_cols = [col for col in DIGITAL_CANDIDATES if col in numeric_cols]
    continuous_cols = [
        col for col in numeric_cols if col not in state_cols
    ]
    splits = {
        **splits,
        **{
            name: (
                prepare_causal_time_series_split(
                    splits[name],
                    timestamp_column=timestamp_column,
                    continuous_columns=continuous_cols,
                    state_columns=state_cols,
                    max_gap_seconds=max_gap_seconds,
                    resampling_rule=resampling_rule,
                    missing_value_strategy=missing_value_strategy,
                )
                if preprocessing_mode == "causal"
                else prepare_time_series_split(
                    splits[name],
                    timestamp_column=timestamp_column,
                    continuous_columns=continuous_cols,
                    state_columns=state_cols,
                    max_gap_seconds=max_gap_seconds,
                    resampling_rule=resampling_rule,
                    missing_value_strategy=missing_value_strategy,
                )
            )
            for name in ("train", "validation", "test")
        },
    }

    configured_scaling_method = preprocessing_cfg.get("scaling_method", "standard")
    scaling_method = args.scaling_method or configured_scaling_method
    exclude_failures = bool(
        preprocessing_cfg.get("exclude_documented_failures_from_training", True)
    )
    scaler_fit_df = splits["train"]
    if scaling_method != "none" and exclude_failures:
        scaler_fit_df = filter_failure_windows(
            scaler_fit_df,
            timestamp_column=timestamp_column,
            failure_windows=DOCUMENTED_FAILURE_REPORTS,
        )

    split_names = ("train", "validation", "test")
    scaled_splits, scaler_parameters = scale_splits(
        {name: splits[name] for name in split_names},
        scaling_method=scaling_method,
        numeric_columns=numeric_cols,
        continuous_columns=continuous_cols,
        scaler_fit_df=scaler_fit_df,
    )
    splits.update(scaled_splits)
    print(
        f"Scaling method {scaling_method!r}; scaled features:",
        list(scaler_parameters),
    )

    for name in split_names:
        paths.processed_dir.mkdir(parents=True, exist_ok=True)
        out_path = paths.processed_dir / f"{name}.csv"
        splits[name].to_csv(out_path, index=False)
        print(f"Wrote {name} -> {out_path}")

    # Prepare summary
    paths.metrics_dir.mkdir(parents=True, exist_ok=True)

    split_ts = splits.get("split_timestamps", {})
    actual_split_timestamps = {
        "train_start": str(splits["train"][timestamp_column].iloc[0]),
        "train_end": str(splits["train"][timestamp_column].iloc[-1]),
        "validation_start": str(splits["validation"][timestamp_column].iloc[0]),
        "validation_end": str(splits["validation"][timestamp_column].iloc[-1]),
        "test_start": str(splits["test"][timestamp_column].iloc[0]),
        "test_end": str(splits["test"][timestamp_column].iloc[-1]),
    }
    summary = {
        "n_rows": int(len(df_valid)),
        "n_columns": int(df_valid.shape[1]),
        "n_features": int(len(numeric_cols)),
        "n_sensor_features": int(len(numeric_cols)),
        "missing_values": {k: int(v) for k, v in report.missing_values_per_column.items()},
        "selected_numeric_features": numeric_cols,
        "split_sizes": {k: int(len(v)) for k, v in splits.items() if k in ("train", "validation", "test")},
        "raw_split_sizes": raw_split_sizes,
        "split_timestamps": {
            **actual_split_timestamps,
            "raw_train_end": split_ts.get("train_end"),
            "raw_validation_end": split_ts.get("validation_end"),
            "raw_test_start": split_ts.get("test_start"),
        },
        "preprocessing": {
            "mode": preprocessing_mode,
            "resampling_rule": resampling_rule,
            "max_contiguous_gap_seconds": max_gap_seconds,
            "missing_value_strategy": (
                "forward_fill_within_recording_segment"
                if preprocessing_mode == "causal"
                and missing_value_strategy != "error"
                else missing_value_strategy
            ),
            "configured_missing_value_strategy": missing_value_strategy,
            "scaling_method": scaling_method,
            "scaled_features": list(scaler_parameters),
            "unscaled_state_features": (
                state_cols if scaling_method in {"continuous_only", "none"} else []
            ),
            "scaler_parameters": scaler_parameters,
            "exclude_documented_failures_from_training": exclude_failures,
            "scaler_fit_on_normal_training_rows": bool(
                scaling_method != "none" and exclude_failures
            ),
            "failure_rows_excluded_from_scaler_fit": int(
                len(splits["train"]) - len(scaler_fit_df)
            ) if scaling_method != "none" else 0,
            "state_features": state_cols,
        },
        "scaling": (
            "No scaling"
            if scaling_method == "none"
            else (
                "StandardScaler on all numeric features"
                if scaling_method == "standard"
                else "StandardScaler on continuous sensors; state features preserved"
            )
            + (
                "; fitted on failure-excluded training rows"
                if exclude_failures
                else "; fitted on all training rows"
            )
        ),
    }

    split_statistics = {}
    resampling_seconds = (
        pd.to_timedelta(resampling_rule).total_seconds()
        if resampling_rule
        else None
    )
    for name in split_names:
        raw_timestamps = pd.to_datetime(raw_splits[name][timestamp_column])
        processed_timestamps = pd.to_datetime(splits[name][timestamp_column])
        raw_gaps = raw_timestamps.diff().dt.total_seconds().dropna()
        processed_gaps = processed_timestamps.diff().dt.total_seconds().dropna()
        recording_gap_count = (
            int((raw_gaps > max_gap_seconds).sum())
            if max_gap_seconds is not None
            else 0
        )
        missing_observations = 0
        if resampling_seconds is not None and max_gap_seconds is not None:
            short_gaps = raw_gaps.loc[raw_gaps <= max_gap_seconds]
            missing_observations = int(
                sum(
                    max(0, round(gap / resampling_seconds) - 1)
                    for gap in short_gaps
                )
            )
        raw_timestamp_set = set(raw_timestamps)
        imputed_grid_rows = int(
            sum(timestamp not in raw_timestamp_set for timestamp in processed_timestamps)
        )
        failure_excluded_rows = int(
            len(splits[name])
            - len(filter_failure_windows(
                    splits[name],
                    timestamp_column=timestamp_column,
                    failure_windows=DOCUMENTED_FAILURE_REPORTS,
                ))
        ) if name == "train" and exclude_failures else 0
        eligible_score_starts = valid_window_start_indices(
            splits[name],
            timestamp_column=timestamp_column,
            window_size=window_size,
            stride=stride,
            max_gap_seconds=max_gap_seconds,
        )
        eligible_training_starts = (
            valid_window_start_indices(
                splits[name],
                timestamp_column=timestamp_column,
                window_size=window_size,
                stride=stride,
                max_gap_seconds=max_gap_seconds,
                failure_windows=(
                    DOCUMENTED_FAILURE_REPORTS if exclude_failures else None
                ),
            )
            if name == "train"
            else None
        )
        all_candidate_windows = (
            max(0, (len(splits[name]) - window_size) // stride + 1)
        )
        interval_coverage = (
            float(
                processed_gaps.loc[processed_gaps <= max_gap_seconds].sum()
                / (processed_timestamps.iloc[-1] - processed_timestamps.iloc[0]).total_seconds()
            )
            if len(processed_timestamps) > 1
            and max_gap_seconds is not None
            and (processed_timestamps.iloc[-1] > processed_timestamps.iloc[0])
            else None
        )
        split_statistics[name] = {
            "raw_observations": int(len(raw_splits[name])),
            "processed_observations": int(len(splits[name])),
            "date_start": str(processed_timestamps.min()),
            "date_end": str(processed_timestamps.max()),
            "raw_missing_cells": int(raw_splits[name].isna().sum().sum()),
            "missing_expected_observations_within_recordings": missing_observations,
            "recording_gaps_over_threshold": recording_gap_count,
            "processed_recording_gaps_over_threshold": int(
                (processed_gaps > max_gap_seconds).sum()
            ) if max_gap_seconds is not None else 0,
            "forward_carried_grid_rows": imputed_grid_rows,
            "forward_carried_feature_cells": int(imputed_grid_rows * len(numeric_cols)),
            "training_observations_excluded_for_documented_failures":
                failure_excluded_rows,
            "eligible_windows": int(
                len(eligible_training_starts)
                if eligible_training_starts is not None
                else len(eligible_score_starts)
            ),
            "eligible_training_windows": (
                int(len(eligible_training_starts))
                if eligible_training_starts is not None
                else None
            ),
            "eligible_score_windows": int(len(eligible_score_starts)),
            "candidate_windows": int(all_candidate_windows),
            "eligible_window_coverage": (
                float(len(eligible_score_starts) / all_candidate_windows)
                if all_candidate_windows
                else 0.0
            ),
            "eligible_training_window_coverage": (
                float(len(eligible_training_starts) / all_candidate_windows)
                if eligible_training_starts is not None and all_candidate_windows
                else None
            ),
            "observed_interval_coverage": interval_coverage,
            "window_size": window_size,
            "stride": stride,
        }
    summary["causal_statistics"] = split_statistics
    summary["matched_window_policy"] = {
        "window_size": window_size,
        "stride": stride,
        "recording_gap_break_seconds": float(
            matched_policy.get("recording_gap_break_seconds", stride * 10)
        ),
        "max_contiguous_gap_seconds": max_gap_seconds,
    }

    if preprocessing_mode == "causal":
        causal_metadata = {
            "dataset_source": str(raw_path),
            "timestamp_semantics": (
                "Each processed timestamp is the simulated data-availability "
                "time. Feature values use only raw observations at or before "
                "that timestamp; carry-forward never crosses a configured "
                "recording gap."
            ),
            "split_strategy": strategy,
            "split_boundaries": summary["split_timestamps"],
            "raw_observation_count": int(len(df_valid)),
            "processed_observation_count": int(sum(
                len(splits[name]) for name in split_names
            )),
            "window_policy": summary["matched_window_policy"],
            "split_statistics": split_statistics,
            "scaling": summary["preprocessing"],
        }
        (paths.metrics_dir / "causal_preprocessing_metadata.json").write_text(
            json.dumps(causal_metadata, indent=2),
            encoding="utf-8",
        )

    save_preprocessing_summary(summary, paths.metrics_dir)
    print("Saved preprocessing summary to", paths.metrics_dir / "preprocessing_summary.json")


if __name__ == "__main__":
    main()
