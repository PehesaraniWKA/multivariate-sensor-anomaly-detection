#!/usr/bin/env python3
"""Run the preprocessing pipeline and write processed splits + summary.

Usage: python scripts/run_preprocessing.py

This script is intentionally conservative: it does not drop records, only
applies scaling (fit on train only) to numeric features and writes outputs.
"""
from pathlib import Path
import sys

import pandas as pd

try:
    from data.loader import load_config, resolve_raw_csv_path, load_raw_data
    from data.preprocessing import (
        validate_dataframe,
        chronological_split,
        timestamp_split,
        TrainOnlyScaler,
        save_preprocessing_summary,
    )
    from data.understanding import ANALOGUE_CANDIDATES, DIGITAL_CANDIDATES
except Exception as exc:
    print("Failed to import project modules:", exc)
    sys.exit(2)


def main():
    repo_root = Path(__file__).resolve().parents[1]
    cfg = load_config(Path(repo_root) / "configs" / "config.yaml")

    raw_dir = cfg.get("data", {}).get("raw_dir", "data/raw")
    dataset_filename = cfg.get("data", {}).get("dataset_filename", None)
    timestamp_column = cfg.get("data", {}).get("timestamp_column", cfg.get("timestamp_column", "timestamp"))

    raw_path = resolve_raw_csv_path(raw_dir, dataset_filename, config_path=Path(repo_root) / "configs" / "config.yaml")
    print("Loading raw CSV:", raw_path)
    df = load_raw_data(raw_path, parse_dates=True, timestamp_column=timestamp_column)

    print("Validating dataframe (no records will be dropped automatically).")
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

    # Determine numeric features to scale (exclude timestamp)
    numeric_cols = [
        c for c in df_valid.select_dtypes(include=["number"]).columns if c != timestamp_column
    ]

    scaler = TrainOnlyScaler()
    print("Fitting scaler on train numeric features:", numeric_cols)
    scaler.fit(splits["train"][numeric_cols])

    for name in ("train", "validation", "test"):
        part = splits[name].copy()
        if numeric_cols:
            scaled = scaler.transform(part[numeric_cols])
            part.loc[:, numeric_cols] = scaled

        out_dir = Path(repo_root) / cfg.get("data", {}).get("processed_dir", "data/processed")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{name}.csv"
        part.to_csv(out_path, index=False)
        print(f"Wrote {name} -> {out_path}")

    # Prepare summary
    metrics_dir = Path(repo_root) / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    split_ts = splits.get("split_timestamps", {})
    summary = {
        "n_rows": int(len(df_valid)),
        "n_features": int(df_valid.shape[1]),
        "missing_values": {k: int(v) for k, v in report.missing_values_per_column.items()},
        "selected_numeric_features": numeric_cols,
        "split_sizes": {k: int(len(v)) for k, v in splits.items() if k in ("train", "validation", "test")},
        "split_timestamps": {
            "train_end": split_ts.get("train_end"),
            "validation_end": split_ts.get("validation_end"),
            "val_end": split_ts.get("validation_end"),
            "test_start": split_ts.get("test_start"),
        },
        "scaling": "StandardScaler (train-only)",
    }

    save_preprocessing_summary(summary, metrics_dir)
    print("Saved preprocessing summary to", metrics_dir / "preprocessing_summary.json")


if __name__ == "__main__":
    main()
