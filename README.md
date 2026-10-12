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

### Completed

**Phase 1 — Project foundation**

- Poetry-managed Python 3.12 environment and dependencies
- Repository layout (`src/`, `app/`, `configs/`, `data/`, `scripts/`, `tests/`)
- Placeholder module stubs for models, evaluation, and dashboard

**Phase 2 — MetroPT-3 data understanding**

- Official UCI MetroPT-3 CSV loaded from `data/raw/` (gitignored)
- Raw loader and inspection utilities (`src/data/loader.py`, `src/data/understanding.py`)
- Inspection CLI: `scripts/inspect_metropt3.py`
- Dataset summaries: `results/metrics/dataset_summary.json` / `.txt`
- Understanding figures: `results/figures/data_understanding/`
- Notebook: `notebooks/01_data_understanding.ipynb`

**Phase 3 — Validation and preprocessing**

- Dataset validation, chronological train/validation/test split, train-only `StandardScaler`
- Implementation: `src/data/preprocessing.py`
- CLI: `scripts/run_preprocessing.py`
- Processed splits written to `data/processed/` (`train.csv`, `validation.csv`, `test.csv`)
- Summary: `results/metrics/preprocessing_summary.json`
- Tests: `tests/test_preprocessing.py`

**Phase 4 — Exploratory data analysis**

- EDA CLI: `scripts/run_eda.py`
- Notebook: `notebooks/02_eda.ipynb`
- Figures: `results/figures/eda/` (distributions, correlation matrix, key time series)
- Findings write-up: `results/metrics/eda_findings.md`

**Phase 5 — Models (baselines implemented)**

- Isolation Forest baseline (classical): implemented in `src/models/isolation_forest.py`.
	- Config-driven initialization, fit/score/predict, save/load, and validation-output export.
	- Tests: `tests/test_isolation_forest.py`.
	- Example outputs written to `results/predictions/isolation_forest/` when running evaluation scripts.

- LSTM Autoencoder baseline (deep learning): implemented in `src/models/lstm_autoencoder.py`.
	- Simple LSTM encoder → latent projection → LSTM decoder architecture with configurable `input_dim`, `hidden_dim`, `latent_dim`, `num_layers`, and `dropout`.
	- Training loop with reproducible seeds, early stopping, checkpointing, and training-history export.
	- Reconstruction-error utilities and training-loss plotting saved under `results/figures/lstm/`.
	- Tests: `tests/test_lstm_autoencoder.py`.

- Sequence generation utilities: `src/features/sequence_generator.py` — sliding-window generators that produce train/validation/test sequences separately and avoid leakage across splits.

Notes on training-data hygiene:
- The LSTM autoencoder is trained only on normal operating windows. Windows overlapping documented failure periods are removed from the training set to avoid teaching the model to reconstruct abnormal behaviour as normal.
- Validation and test splits are used for model selection and final evaluation respectively; do not tune thresholds on the test set.

### Current status

- Multi-window anomaly scoring and threshold selection are implemented in `src/evaluation/thresholding.py`.
- Point-wise detection metrics and contiguous event grouping are available in `src/evaluation/metrics.py` and `src/evaluation/event_detection.py`.
- The end-to-end evaluation script is `scripts/evaluate_lstm.py`.
- Streamlit dashboard analytics remain scaffold-only.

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

Place `MetroPT3(AirCompressor).csv` in `data/raw/` (local only; not committed).

Verified inspection highlights (from the real CSV):

- **1,516,948** rows × **16** columns
- Time range: **2020-02-01** → **2020-09-01**
- No missing values; no duplicate timestamps
- Most common sampling interval: **10 seconds**
- CSV is unlabeled; **4** documented air-leak windows in the accompanying PDF

See [`data/raw/README.md`](data/raw/README.md).

## Reproducible commands

```bash
poetry run python --version
poetry run pytest

# Phase 2 — inspect raw MetroPT-3 CSV
poetry run python scripts/inspect_metropt3.py

# Phase 3 — validate, chronologically split, scale (train-only), write processed CSVs
poetry run python scripts/run_preprocessing.py

# Phase 4 — generate EDA figures and findings
poetry run python scripts/run_eda.py

# Notebooks
poetry run jupyter notebook notebooks/01_data_understanding.ipynb
poetry run jupyter notebook notebooks/02_eda.ipynb

# Train the LSTM on normal windows only (failure windows removed from train)
CUDA_VISIBLE_DEVICES=0 poetry run python scripts/train_lstm.py --stride 6

# or run on CPU only
CUDA_VISIBLE_DEVICES= poetry run python scripts/train_lstm.py --stride 6

# Evaluate the best model on validation/test and freeze a threshold
poetry run python scripts/evaluate_lstm.py --stride 6

# Start TensorBoard 
poetry run tensorboard --logdir results/tensorboard --bind_all
# then open http://localhost:6006

# Streamlit scaffold (UI only for now)
poetry run streamlit run app/streamlit_app.py
```

## High-level project structure

```text
.
├── pyproject.toml
├── poetry.lock
├── README.md
├── configs/config.yaml
├── data/
│   ├── raw/                      # MetroPT-3 CSV (not committed)
│   └── processed/                # train/validation/test splits (local)
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   └── 02_eda.ipynb
├── scripts/
│   ├── inspect_metropt3.py
│   ├── run_preprocessing.py
│   └── run_eda.py
├── src/
│   ├── data/                     # loader, understanding, preprocessing
│   ├── features/                 # sequence stubs (next phases)
│   ├── models/                   # IF / LSTM stubs (next phases)
│   ├── evaluation/               # metrics / threshold / events stubs
│   └── visualization/            # EDA and understanding plots
├── app/streamlit_app.py
├── results/
│   ├── figures/
│   │   ├── data_understanding/
│   │   └── eda/
│   ├── metrics/
│   └── predictions/
└── tests/
```
