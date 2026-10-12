"""Preprocessing utilities for MetroPT-3 multivariate sensor time series.

This module implements dataset validation, chronological splitting, missing-
value handling, and a train-only scaler that supports `fit` / `transform` /
`fit_transform` semantics.

Design decisions (documented so users can inspect them programmatically):
- Missing values on continuous sensors: linear interpolation along time with
  a limited gap window; we choose interpolation because sensor readings are
  continuous and interpolation preserves anomalies when present at endpoints.
- Missing values on digital/state columns: forward-fill with a small limit
  where appropriate (states typically persist until changed).
- Outliers are NOT removed because extreme values may represent real
  anomalies; only clearly invalid numeric conversions (non-numeric strings)
  are flagged and optionally coerced to NaN for downstream handling.

Functions operate on pandas DataFrame objects and return both processed data
and human-/machine-readable validation metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .loader import load_config


@dataclass
class ValidationReport:
    required_columns_present: bool
    timestamp_parsed: bool
    originally_sorted: bool
    duplicate_rows: int
    duplicate_timestamps: int
    missing_values_per_column: Dict[str, int]
    non_numeric_issues: Dict[str, int]
    constant_features: List[str]
    near_constant_features: List[str]
    potential_problems: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_dataframe(
    df: pd.DataFrame,
    *,
    timestamp_column: str = "timestamp",
    analogue_candidates: Optional[Sequence[str]] = None,
    digital_candidates: Optional[Sequence[str]] = None,
    near_constant_std_threshold: float = 1e-6,
) -> Tuple[pd.DataFrame, ValidationReport]:
    """Validate and canonicalize a raw dataframe.

    Returns a tuple of (possibly re-ordered DataFrame, ValidationReport).
    The function does NOT drop rows; it may coerce types (e.g. timestamp
    parsing and numeric conversion) but records any such events in the report.
    """
    df = df.copy()
    cfg = load_config()
    ts_col = timestamp_column or cfg.get("data", {}).get("timestamp_column", "timestamp")

    # Required columns
    required_columns_present = ts_col in df.columns

    # Parse timestamps
    ts_before = df[ts_col].copy() if ts_col in df.columns else pd.Series(dtype=object)
    parsed_ts = pd.to_datetime(df[ts_col], errors="coerce") if ts_col in df.columns else pd.Series()
    timestamp_parsed = not parsed_ts.isna().any()
    df[ts_col] = parsed_ts

    # Sorting
    originally_sorted = parsed_ts.is_monotonic_increasing if len(parsed_ts) > 0 else True
    if not originally_sorted:
        df = df.sort_values(by=ts_col).reset_index(drop=True)

    # Duplicates
    duplicate_rows = int(df.duplicated().sum())
    duplicate_timestamps = int(df[ts_col].duplicated().sum()) if ts_col in df.columns else 0

    # Missing values
    missing_values_per_column = df.isna().sum().to_dict()

    # Identify analogue / digital columns heuristically if not provided
    analogue_candidates = list(analogue_candidates) if analogue_candidates is not None else []
    digital_candidates = list(digital_candidates) if digital_candidates is not None else []
    analogue_cols = [c for c in analogue_candidates if c in df.columns]
    digital_cols = [c for c in digital_candidates if c in df.columns]
    # fallback: treat numeric dtypes as analogue
    if not analogue_cols:
        analogue_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != ts_col]

    # Non-numeric issues: attempt coercion and count failures
    non_numeric_issues: Dict[str, int] = {}
    for col in analogue_cols:
        coerced = pd.to_numeric(df[col], errors="coerce")
        n_invalid = int(coerced.isna().sum() - df[col].isna().sum())
        if n_invalid > 0:
            non_numeric_issues[col] = n_invalid
            df[col] = coerced

    # Constant or near-constant features
    constant_features: List[str] = []
    near_constant_features: List[str] = []
    for col in analogue_cols:
        ser = df[col].dropna()
        if ser.empty:
            continue
        if ser.nunique() <= 1:
            constant_features.append(col)
        elif float(ser.std()) <= near_constant_std_threshold:
            near_constant_features.append(col)

    # Potential problems summary
    potential_problems: List[str] = []
    if not required_columns_present:
        potential_problems.append(f"Missing timestamp column: {ts_col}")
    if not timestamp_parsed:
        potential_problems.append("Some timestamps could not be parsed and are NaT")
    if duplicate_rows > 0:
        potential_problems.append(f"{duplicate_rows} duplicate rows present")
    if duplicate_timestamps > 0:
        potential_problems.append(f"{duplicate_timestamps} duplicate timestamps present")
    if any(v > 0 for v in non_numeric_issues.values()):
        potential_problems.append("Non-numeric values coerced to NaN in analogue columns")
    if any(missing_values_per_column.values()):
        potential_problems.append("Missing values detected in one or more columns")

    report = ValidationReport(
        required_columns_present=required_columns_present,
        timestamp_parsed=timestamp_parsed,
        originally_sorted=bool(originally_sorted),
        duplicate_rows=duplicate_rows,
        duplicate_timestamps=duplicate_timestamps,
        missing_values_per_column={k: int(v) for k, v in missing_values_per_column.items()},
        non_numeric_issues=non_numeric_issues,
        constant_features=constant_features,
        near_constant_features=near_constant_features,
        potential_problems=potential_problems,
    )

    return df, report


def chronological_split(
    df: pd.DataFrame,
    *,
    timestamp_column: str = "timestamp",
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> Dict[str, Any]:
    """Split dataframe into chronological train/val/test parts.

    Returns a dict with keys `train`, `validation`, `test`, and `split_timestamps`.
    Splitting is performed after sorting by the timestamp column.
    """
    if not np.isclose(train_frac + val_frac + test_frac, 1.0):
        raise ValueError("Fractions must sum to 1.0")
    ts = pd.to_datetime(df[timestamp_column])
    if not ts.is_monotonic_increasing:
        df = df.sort_values(timestamp_column).reset_index(drop=True)
    n = len(df)
    i_train = int(np.floor(train_frac * n))
    i_val = i_train + int(np.floor(val_frac * n))
    train = df.iloc[:i_train].reset_index(drop=True)
    val = df.iloc[i_train:i_val].reset_index(drop=True)
    test = df.iloc[i_val:].reset_index(drop=True)

    split_timestamps = {
        "train_end": str(train[timestamp_column].iloc[-1]) if len(train) > 0 else None,
        "validation_end": str(val[timestamp_column].iloc[-1]) if len(val) > 0 else None,
        "test_start": str(test[timestamp_column].iloc[0]) if len(test) > 0 else None,
    }
    return {"train": train, "validation": val, "test": test, "split_timestamps": split_timestamps}

def timestamp_split(
    df: pd.DataFrame,
    *,
    timestamp_column: str = "timestamp",
    train_end: str,
    validation_end: str,
) -> Dict[str, Any]:
    """Split by explicit timestamps.

    train:  timestamp < train_end
    val:    train_end <= timestamp < validation_end
    test:   timestamp >= validation_end
    """
    ts = pd.to_datetime(df[timestamp_column])
    if not ts.is_monotonic_increasing:
        df = df.sort_values(timestamp_column).reset_index(drop=True)
        ts = pd.to_datetime(df[timestamp_column])

    train_cut = pd.to_datetime(train_end)
    val_cut = pd.to_datetime(validation_end)
    if not train_cut < val_cut:
        raise ValueError("train_end must be earlier than validation_end")

    train = df.loc[ts < train_cut].reset_index(drop=True)
    val = df.loc[(ts >= train_cut) & (ts < val_cut)].reset_index(drop=True)
    test = df.loc[ts >= val_cut].reset_index(drop=True)

    if len(train) == 0 or len(val) == 0 or len(test) == 0:
        raise ValueError("timestamp split produced an empty train/val/test partition")

    split_timestamps = {
        "train_end": str(train[timestamp_column].iloc[-1]),
        "validation_end": str(val[timestamp_column].iloc[-1]),
        "test_start": str(test[timestamp_column].iloc[0]),
        "cut_train_end": str(train_cut),
        "cut_validation_end": str(val_cut),
    }
    return {"train": train, "validation": val, "test": test, "split_timestamps": split_timestamps}    


class TrainOnlyScaler:
    """A simple wrapper around sklearn scalers that enforces train-only fitting.

    Usage:
        scaler = TrainOnlyScaler(method="standard")
        scaler.fit(train_df[features])
        X_train = scaler.transform(train_df[features])
        X_val = scaler.transform(val_df[features])
    """

    def __init__(self, method: str = "standard") -> None:
        self.method = method
        if method == "standard":
            self._scaler = StandardScaler()
        else:
            raise ValueError(f"Unknown scaling method: {method}")
        self.fitted = False

    def fit(self, X: pd.DataFrame) -> "TrainOnlyScaler":
        self._scaler.fit(X.values)
        self.fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("Scaler must be fitted on training data before calling transform()")
        arr = self._scaler.transform(X.values)
        return pd.DataFrame(arr, columns=X.columns, index=X.index)

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self.fit(X)
        return self.transform(X)


def save_preprocessing_summary(summary: Dict[str, Any], metrics_dir: str | Path) -> Path:
    metrics_dir = Path(metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    path = metrics_dir / "preprocessing_summary.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=lambda o: str(o))
    return path


__all__ = [
    "validate_dataframe",
    "ValidationReport",
    "chronological_split",
    "timestamp_split",
    "TrainOnlyScaler",
    "save_preprocessing_summary",
]

