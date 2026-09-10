# An End-to-End Multivariate Time-Series Anomaly Detection and Failure Warning System for Industrial Equipment

CS5998 Master's Capstone Project

## Project objective

Build a reproducible end-to-end system that:

1. Ingests multivariate industrial sensor time series
2. Detects anomalies using classical and deep learning approaches
3. Groups detections into failure-relevant warning events
4. Exposes results through a Streamlit dashboard

Target methods include Isolation Forest and an LSTM autoencoder, with evaluation, thresholding, and event grouping layered on top.

## Current implementation status

**Phase 1 (this commit): project foundation only.**

- Poetry-managed Python environment and dependencies
- Repository layout (`src/`, `app/`, `configs/`, `data/`, `tests/`, etc.)
- Placeholder modules (no trained models or ML logic yet)
- Placeholder `configs/config.yaml`
- Minimal Streamlit app scaffold
- Smoke tests for package imports

**Not implemented yet:** data pipeline, model training, evaluation, dashboard analytics, or results.

## Environment setup

Requirements:

- Python 3.12+
- [Poetry](https://python-poetry.org/)

```bash
# From the repository root
poetry install
```

This creates a virtual environment and installs runtime plus development dependencies.

## Poetry commands

```bash
# Activate / use the project environment
poetry shell          # optional interactive shell
poetry run python --version
poetry run pytest

# Run the Streamlit scaffold
poetry run streamlit run app/streamlit_app.py

# Add a dependency later (prefer Poetry over pip)
poetry add <package>
poetry add --group dev <package>
```

## High-level project structure

```text
.
├── pyproject.toml          # Poetry project and dependencies
├── poetry.lock             # Locked dependency versions
├── README.md
├── .gitignore
├── configs/
│   └── config.yaml         # Placeholder experiment configuration
├── data/
│   ├── raw/                # Raw datasets (not committed)
│   ├── processed/          # Processed artifacts (not committed)
│   └── README.md
├── notebooks/              # Exploratory notebooks
├── src/
│   ├── data/               # Loading and preprocessing stubs
│   ├── features/           # Sequence generation stubs
│   ├── models/             # Isolation Forest / LSTM stubs
│   ├── evaluation/         # Metrics, thresholding, events stubs
│   └── visualization/      # Plotting stubs
├── app/
│   └── streamlit_app.py    # Dashboard scaffold
├── models/                 # Saved model artifacts (gitignored content)
├── results/
│   ├── figures/
│   ├── metrics/
│   └── predictions/
└── tests/                  # pytest smoke tests
```

## Data note

Large raw datasets are intentionally excluded from version control. Place raw files under `data/raw/` when you begin Phase 2. Do not commit dataset binaries in this phase.
