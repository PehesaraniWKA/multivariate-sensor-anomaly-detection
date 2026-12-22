from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from inference.registry import ModelRegistryError, load_inference_registry


ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_navigation_exposes_inference_and_preserves_replay():
    try:
        load_inference_registry(ROOT)
    except (ModelRegistryError, OSError, ValueError) as error:
        pytest.skip(f"Local frozen causal artifacts are unavailable: {error}")

    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py")).run(
        timeout=60
    )
    assert not app.exception
    assert app.sidebar.radio[0].options == [
        "Overview",
        "Historical Replay",
        "New Data Inference",
        "Event Investigation",
        "Model Comparison",
        "Methodology & Limitations",
    ]

    app.sidebar.radio[0].set_value("New Data Inference").run(timeout=60)
    assert not app.exception
    assert any(
        button.label == "Run offline inference"
        for button in app.button
    )

    for page in (
        "Event Investigation",
        "Model Comparison",
        "Methodology & Limitations",
    ):
        app.sidebar.radio[0].set_value(page).run(timeout=60)
        assert not app.exception

    app.sidebar.radio[0].set_value("Historical Replay").run(timeout=60)
    assert not app.exception
    assert any(item.value == "Replay controls" for item in app.sidebar.header)
