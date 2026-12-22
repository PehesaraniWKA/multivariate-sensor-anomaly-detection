"""Smoke tests for project foundation and Phase-2 data utilities."""

import importlib
from pathlib import Path


def test_python_package_imports():
    modules = [
        "data",
        "data.loader",
        "data.preprocessing",
        "data.understanding",
        "features",
        "features.sequence_generator",
        "models",
        "models.isolation_forest",
        "models.lstm_autoencoder",
        "evaluation",
        "evaluation.metrics",
        "evaluation.thresholding",
        "evaluation.event_detection",
        "inference",
        "inference.pipeline",
        "inference.registry",
        "inference.exports",
        "visualization",
        "visualization.plots",
    ]
    for name in modules:
        importlib.import_module(name)


def test_core_dependencies_importable():
    import numpy  # noqa: F401
    import pandas  # noqa: F401
    import scipy  # noqa: F401
    import sklearn  # noqa: F401
    import yaml  # noqa: F401
    import matplotlib  # noqa: F401
    import seaborn  # noqa: F401
    import torch  # noqa: F401
    import streamlit  # noqa: F401


def test_resolve_raw_csv_path_points_to_expected_filename():
    from data.loader import resolve_raw_csv_path

    path = resolve_raw_csv_path()
    assert path.name == "MetroPT3(AirCompressor).csv"
    assert "data/raw" in path.as_posix()


def test_documented_failure_reports_present():
    from data.understanding import DOCUMENTED_FAILURE_REPORTS

    assert len(DOCUMENTED_FAILURE_REPORTS) == 4
    assert all({"start", "end", "failure"} <= set(r) for r in DOCUMENTED_FAILURE_REPORTS)


def test_inspect_script_and_raw_readme_exist():
    root = Path(__file__).resolve().parents[1]
    assert (root / "scripts" / "inspect_metropt3.py").is_file()
    assert (root / "data" / "raw" / "README.md").is_file()
