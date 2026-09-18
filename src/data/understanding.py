"""Dataset understanding utilities (inspection only; no preprocessing)."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Company-reported failure windows from the MetroPT-3 accompanying
# "Data Description_Metro.pdf" distributed with the UCI archive.
# The CSV itself is unlabeled; these windows are documentation metadata.
DOCUMENTED_FAILURE_REPORTS: list[dict[str, str]] = [
    {
        "id": "1",
        "start": "2020-04-18 00:00:00",
        "end": "2020-04-18 23:59:00",
        "failure": "Air leak",
        "severity": "High stress",
        "report_notes": "",
    },
    {
        "id": "1b",
        "start": "2020-05-29 23:30:00",
        "end": "2020-05-30 06:00:00",
        "failure": "Air Leak",
        "severity": "High stress",
        "report_notes": "Maintenance on 30Apr at 12:00",
    },
    {
        "id": "3",
        "start": "2020-06-05 10:00:00",
        "end": "2020-06-07 14:30:00",
        "failure": "Air Leak",
        "severity": "High stress",
        "report_notes": "Maintenance on 8Jun at 16:00",
    },
    {
        "id": "4",
        "start": "2020-07-15 14:30:00",
        "end": "2020-07-15 19:00:00",
        "failure": "Air Leak",
        "severity": "High stress",
        "report_notes": "Maintenance on 16Jul at 00:00",
    },
]

ANALOGUE_CANDIDATES = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Reservoirs",
    "Oil_temperature",
    "Motor_current",
]
DIGITAL_CANDIDATES = [
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
]


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if np.isnan(value):
            return None
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    return value


def classify_columns(df: pd.DataFrame, timestamp_column: str = "timestamp") -> dict[str, list[str]]:
    """Group columns into timestamp / analogue / digital / other."""
    analogue = [c for c in ANALOGUE_CANDIDATES if c in df.columns]
    digital = [c for c in DIGITAL_CANDIDATES if c in df.columns]
    known = set(analogue) | set(digital) | {timestamp_column}
    other = [c for c in df.columns if c not in known]
    return {
        "timestamp": [timestamp_column] if timestamp_column in df.columns else [],
        "analogue": analogue,
        "digital": digital,
        "other": other,
    }


def compute_sampling_intervals(timestamps: pd.Series) -> dict[str, Any]:
    """Compute sampling-interval statistics from the timestamp column itself."""
    ts = pd.to_datetime(timestamps, errors="coerce")
    if ts.isna().any():
        raise ValueError("Timestamp column contains values that could not be parsed.")
    deltas = ts.sort_values().diff().dropna()
    seconds = deltas.dt.total_seconds()
    if seconds.empty:
        raise ValueError("Not enough timestamps to compute sampling intervals.")

    counts = Counter(seconds.round(6).tolist())
    most_common_seconds, most_common_count = counts.most_common(1)[0]

    return {
        "n_intervals": int(len(seconds)),
        "min_seconds": float(seconds.min()),
        "median_seconds": float(seconds.median()),
        "max_seconds": float(seconds.max()),
        "mean_seconds": float(seconds.mean()),
        "most_common_seconds": float(most_common_seconds),
        "most_common_count": int(most_common_count),
        "most_common_fraction": float(most_common_count / len(seconds)),
        "unique_interval_count": int(seconds.nunique()),
        "interval_value_counts_top10": [
            {"seconds": float(k), "count": int(v)} for k, v in counts.most_common(10)
        ],
        "seconds_series": seconds,
    }


def build_dataset_summary(
    df: pd.DataFrame,
    *,
    source_path: str | Path,
    timestamp_column: str = "timestamp",
) -> dict[str, Any]:
    """Build a machine-readable summary from the loaded dataframe."""
    source_path = Path(source_path)
    ts = pd.to_datetime(df[timestamp_column])
    column_groups = classify_columns(df, timestamp_column=timestamp_column)
    sampling = compute_sampling_intervals(ts)
    seconds_series = sampling.pop("seconds_series")

    missing = df.isna().sum()
    missing_pct = (missing / len(df) * 100.0).round(6)

    duplicate_rows = int(df.duplicated().sum())
    duplicate_timestamps = int(ts.duplicated().sum())

    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

    digital_uniques: dict[str, Any] = {}
    for col in column_groups["digital"]:
        values = sorted(pd.unique(df[col].dropna()).tolist(), key=lambda x: (str(type(x)), x))
        digital_uniques[col] = {
            "n_unique": int(df[col].nunique(dropna=True)),
            "values": [_json_safe(v) for v in values],
            "value_counts": {
                str(_json_safe(k)): int(v) for k, v in df[col].value_counts(dropna=False).items()
            },
        }

    analogue_describe: dict[str, Any] = {}
    if column_groups["analogue"]:
        desc = df[column_groups["analogue"]].describe().to_dict()
        analogue_describe = {
            col: {stat: _json_safe(val) for stat, val in stats.items()}
            for col, stats in desc.items()
        }

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "path": str(source_path),
            "filename": source_path.name,
            "size_bytes": int(source_path.stat().st_size) if source_path.exists() else None,
            "size_mib": round(source_path.stat().st_size / (1024 ** 2), 3)
            if source_path.exists()
            else None,
            "official_dataset_name": "MetroPT-3 Dataset",
            "official_source_url": "https://archive.ics.uci.edu/dataset/791/metropt+3+dataset",
        },
        "shape": {"n_rows": int(df.shape[0]), "n_columns": int(df.shape[1])},
        "columns": list(df.columns),
        "dtypes": dtypes,
        "column_groups": column_groups,
        "timestamp": {
            "column": timestamp_column,
            "min": ts.min().isoformat(),
            "max": ts.max().isoformat(),
            "n_null": int(ts.isna().sum()),
            "n_unique": int(ts.nunique()),
        },
        "missing_values": {
            "total_missing_cells": int(missing.sum()),
            "columns_with_missing": {
                col: {"count": int(missing[col]), "percent": float(missing_pct[col])}
                for col in df.columns
                if missing[col] > 0
            },
            "per_column_counts": {col: int(missing[col]) for col in df.columns},
        },
        "duplicates": {
            "duplicate_rows": duplicate_rows,
            "duplicate_timestamps": duplicate_timestamps,
        },
        "sampling_intervals_seconds": {
            "min": sampling["min_seconds"],
            "median": sampling["median_seconds"],
            "max": sampling["max_seconds"],
            "mean": sampling["mean_seconds"],
            "most_common": sampling["most_common_seconds"],
            "most_common_count": sampling["most_common_count"],
            "most_common_fraction": sampling["most_common_fraction"],
            "n_intervals": sampling["n_intervals"],
            "unique_interval_count": sampling["unique_interval_count"],
            "top10_value_counts": sampling["interval_value_counts_top10"],
        },
        "digital_column_uniques": digital_uniques,
        "analogue_describe": analogue_describe,
        "failure_anomaly_information": {
            "csv_contains_label_column": False,
            "notes": (
                "The MetroPT-3 CSV is unlabeled. Failure windows below are transcribed "
                "from the accompanying UCI 'Data Description_Metro.pdf' failure report table."
            ),
            "documented_failure_reports": DOCUMENTED_FAILURE_REPORTS,
            "n_documented_failure_reports": len(DOCUMENTED_FAILURE_REPORTS),
        },
        "notes": [
            "All numeric statistics were computed from the local CSV contents.",
            "Sampling intervals were derived from successive differences of the timestamp column.",
            "No normalization, resampling, or anomaly removal was applied.",
        ],
        "_interval_seconds_for_plots": seconds_series,
    }
    return summary


def summary_for_serialization(summary: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON-serializable copy (drops in-memory plot helpers)."""
    payload = {k: v for k, v in summary.items() if not k.startswith("_")}
    return json.loads(json.dumps(payload, default=_json_safe))


def format_summary_text(summary: dict[str, Any]) -> str:
    """Render a human-readable dataset summary."""
    src = summary["source"]
    shape = summary["shape"]
    ts = summary["timestamp"]
    samp = summary["sampling_intervals_seconds"]
    miss = summary["missing_values"]
    dups = summary["duplicates"]
    fail = summary["failure_anomaly_information"]

    lines = [
        "MetroPT-3 Dataset Understanding Summary",
        "=" * 40,
        f"Generated (UTC): {summary['generated_at_utc']}",
        "",
        "Source",
        "------",
        f"Dataset name : {src['official_dataset_name']}",
        f"Official URL : {src['official_source_url']}",
        f"Local file   : {src['path']}",
        f"File size    : {src['size_bytes']:,} bytes ({src['size_mib']} MiB)",
        "",
        "Shape",
        "-----",
        f"Rows         : {shape['n_rows']:,}",
        f"Columns      : {shape['n_columns']}",
        f"Column names : {', '.join(summary['columns'])}",
        "",
        "Dtypes",
        "------",
    ]
    for col, dtype in summary["dtypes"].items():
        lines.append(f"  - {col}: {dtype}")

    lines.extend(
        [
            "",
            "Timestamp coverage",
            "------------------",
            f"Column       : {ts['column']}",
            f"Minimum      : {ts['min']}",
            f"Maximum      : {ts['max']}",
            f"Null count   : {ts['n_null']:,}",
            f"Unique count : {ts['n_unique']:,}",
            "",
            "Duplicates",
            "----------",
            f"Duplicate rows       : {dups['duplicate_rows']:,}",
            f"Duplicate timestamps : {dups['duplicate_timestamps']:,}",
            "",
            "Missing values",
            "--------------",
            f"Total missing cells : {miss['total_missing_cells']:,}",
        ]
    )
    if miss["columns_with_missing"]:
        for col, info in miss["columns_with_missing"].items():
            lines.append(f"  - {col}: {info['count']:,} ({info['percent']}%)")
    else:
        lines.append("  No missing values detected in any column.")

    lines.extend(
        [
            "",
            "Sampling intervals (from timestamp diffs)",
            "-----------------------------------------",
            f"N intervals          : {samp['n_intervals']:,}",
            f"Minimum interval     : {samp['min']} seconds",
            f"Median interval      : {samp['median']} seconds",
            f"Maximum interval     : {samp['max']} seconds",
            f"Mean interval        : {samp['mean']} seconds",
            f"Most common interval : {samp['most_common']} seconds "
            f"(count={samp['most_common_count']:,}, "
            f"fraction={samp['most_common_fraction']:.6f})",
            f"Unique interval count: {samp['unique_interval_count']:,}",
            "Top interval value counts:",
        ]
    )
    for item in samp["top10_value_counts"]:
        lines.append(f"  - {item['seconds']} s : {item['count']:,}")

    lines.extend(["", "Digital / state column unique values", "------------------------------------"])
    for col, info in summary["digital_column_uniques"].items():
        lines.append(f"{col}: values={info['values']} n_unique={info['n_unique']}")

    lines.extend(
        [
            "",
            "Failure / anomaly-related information",
            "-------------------------------------",
            f"CSV label column present : {fail['csv_contains_label_column']}",
            fail["notes"],
            f"Documented failure reports: {fail['n_documented_failure_reports']}",
        ]
    )
    for report in fail["documented_failure_reports"]:
        lines.append(
            f"  - #{report['id']}: {report['start']} -> {report['end']} | "
            f"{report['failure']} | {report['severity']}"
            + (f" | {report['report_notes']}" if report.get("report_notes") else "")
        )

    lines.extend(["", "Notes", "-----"])
    lines.extend(f"- {note}" for note in summary["notes"])
    lines.append("")
    return "\n".join(lines)


def write_summary_outputs(
    summary: dict[str, Any],
    metrics_dir: str | Path,
) -> tuple[Path, Path]:
    """Write JSON and text summaries under ``results/metrics``."""
    metrics_dir = Path(metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    json_path = metrics_dir / "dataset_summary.json"
    txt_path = metrics_dir / "dataset_summary.txt"

    serializable = summary_for_serialization(summary)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)
        f.write("\n")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(format_summary_text(summary))

    return json_path, txt_path
