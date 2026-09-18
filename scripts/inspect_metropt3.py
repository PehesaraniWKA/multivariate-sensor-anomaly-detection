#!/usr/bin/env python3
"""Run MetroPT-3 data understanding and write summary artifacts.

Usage (from repository root):

  poetry run python scripts/inspect_metropt3.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data.loader import load_raw_data, resolve_raw_csv_path  # noqa: E402
from data.understanding import (  # noqa: E402
    build_dataset_summary,
    write_summary_outputs,
)
from visualization.plots import create_data_understanding_figures  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional explicit path to MetroPT3(AirCompressor).csv",
    )
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=ROOT / "results" / "metrics",
        help="Directory for dataset_summary.json/.txt",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=ROOT / "results" / "figures" / "data_understanding",
        help="Directory for EDA figures",
    )
    args = parser.parse_args(argv)

    csv_path = args.csv or resolve_raw_csv_path()
    print(f"Loading: {csv_path}")
    df = load_raw_data(csv_path)
    print(f"Loaded shape: {df.shape}")

    summary = build_dataset_summary(df, source_path=csv_path)
    json_path, txt_path = write_summary_outputs(summary, args.metrics_dir)
    figure_paths = create_data_understanding_figures(
        df,
        summary,
        args.figures_dir,
    )

    print(f"Wrote {json_path}")
    print(f"Wrote {txt_path}")
    for name, path in figure_paths.items():
        print(f"Wrote figure [{name}]: {path}")

    samp = summary["sampling_intervals_seconds"]
    print(
        "Sampling intervals (s): "
        f"min={samp['min']}, median={samp['median']}, "
        f"max={samp['max']}, most_common={samp['most_common']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
