"""Smoke tests for Phase 1 project foundation."""

import importlib


def test_python_package_imports():
    modules = [
        "data",
        "data.loader",
        "data.preprocessing",
        "features",
        "features.sequence_generator",
        "models",
        "models.isolation_forest",
        "models.lstm_autoencoder",
        "evaluation",
        "evaluation.metrics",
        "evaluation.thresholding",
        "evaluation.event_detection",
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
