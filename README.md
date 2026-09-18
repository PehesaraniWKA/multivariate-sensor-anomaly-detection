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

**Phase 1:** Poetry environment, repository layout, module stubs, placeholder config.

**Phase 2 (current): MetroPT-3 data understanding.**

- Official UCI MetroPT-3 CSV expected in `data/raw/` (gitignored)
- Raw-data loader (`src/data/loader.py`)
- Inspection CLI (`scripts/inspect_metropt3.py`)
- Dataset summaries under `results/metrics/`
- EDA figures under `results/figures/data_understanding/`
- Notebook: `notebooks/01_data_understanding.ipynb`

**Not implemented yet:** preprocessing pipeline, model training, thresholding/event detection logic, or dashboard analytics.

## Environment setup

Requirements:

- Python 3.12+
- [Poetry](https://python-poetry.org/)

```bash
# From the repository root
poetry install
```

## Dataset (MetroPT-3)

Official source: https://archive.ics.uci.edu/dataset/791/metropt+3+dataset

Place `MetroPT3(AirCompressor).csv` in `data/raw/` (already present locally; not committed).

```bash
poetry run python scripts/inspect_metropt3.py
```

See [`data/raw/README.md`](data/raw/README.md).

## Poetry commands

```bash
poetry run python --version
poetry run pytest
poetry run streamlit run app/streamlit_app.py
poetry run jupyter notebook notebooks/01_data_understanding.ipynb
```

## High-level project structure

```text
.
├── pyproject.toml
├── poetry.lock
├── README.md
├── configs/config.yaml
├── data/
│   ├── raw/                  # MetroPT-3 CSV (not committed)
│   └── processed/
├── notebooks/
│   └── 01_data_understanding.ipynb
├── scripts/
│   └── inspect_metropt3.py
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   └── visualization/
├── app/streamlit_app.py
├── results/
│   ├── figures/data_understanding/
│   ├── metrics/
│   └── predictions/
└── tests/
```
