"""Dataset loading utilities for MetroPT-3 and related raw CSVs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

DEFAULT_TIMESTAMP_COLUMN = "timestamp"
DEFAULT_DATASET_FILENAME = "MetroPT3(AirCompressor).csv"
INDEX_LIKE_COLUMNS = {"Unnamed: 0"}


def repo_root() -> Path:
    """Return the repository root (parent of ``src/``)."""
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load ``configs/config.yaml`` (or a provided path)."""
    path = Path(config_path) if config_path else repo_root() / "configs" / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_raw_csv_path(
    raw_dir: str | Path | None = None,
    dataset_filename: str | None = None,
    config_path: str | Path | None = None,
) -> Path:
    """Resolve the expected MetroPT-3 CSV path from config defaults."""
    cfg = load_config(config_path)
    data_cfg = cfg.get("data", {}) or {}
    root = repo_root()
    directory = Path(raw_dir) if raw_dir else root / data_cfg.get("raw_dir", "data/raw")
    if not directory.is_absolute():
        directory = root / directory
    filename = dataset_filename or data_cfg.get("dataset_filename", DEFAULT_DATASET_FILENAME)
    return directory / filename


def load_raw_data(
    path: str | Path | None = None,
    *,
    parse_dates: bool = True,
    timestamp_column: str | None = None,
    drop_index_like: bool = True,
    nrows: int | None = None,
    config_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load the raw MetroPT-3 CSV without applying ML preprocessing.

    Args:
        path: Explicit CSV path. If omitted, uses config / default location.
        parse_dates: Parse the timestamp column to datetime.
        timestamp_column: Name of the timestamp column.
        drop_index_like: Drop leftover index columns such as ``Unnamed: 0``.
        nrows: Optional row limit for lightweight inspection.
        config_path: Optional path to ``config.yaml``.

    Returns:
        Raw dataframe as stored on disk (aside from optional timestamp parsing
        and dropping of index-like columns).

    Raises:
        FileNotFoundError: If the CSV is missing.
    """
    cfg = load_config(config_path)
    data_cfg = cfg.get("data", {}) or {}
    csv_path = Path(path) if path else resolve_raw_csv_path(config_path=config_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {csv_path}. "
            "Place MetroPT3(AirCompressor).csv under data/raw/ "
            "(see data/raw/README.md)."
        )

    ts_col = timestamp_column or data_cfg.get("timestamp_column", DEFAULT_TIMESTAMP_COLUMN)
    parse_kwargs: dict[str, Any] = {"nrows": nrows}
    if parse_dates:
        parse_kwargs["parse_dates"] = [ts_col]

    df = pd.read_csv(csv_path, **parse_kwargs)

    if drop_index_like:
        drop_cols = [c for c in df.columns if c in INDEX_LIKE_COLUMNS or str(c).startswith("Unnamed:")]
        if drop_cols:
            df = df.drop(columns=drop_cols)

    return df
