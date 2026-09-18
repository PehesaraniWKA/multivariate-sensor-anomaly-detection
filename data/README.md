# Data directory

## Layout

| Path | Purpose |
|------|---------|
| `raw/` | Original, unmodified dataset files |
| `processed/` | Cleaned, resampled, or feature-ready artifacts produced by the pipeline |

## Conventions

- Do **not** commit large raw or processed data files.
- Keep small documentation or empty-directory placeholders (for example `.gitkeep`) under version control.
- Pipeline code should read paths from `configs/config.yaml` rather than hard-coding locations.

## Status

Phase 2 uses the real **MetroPT-3** dataset from UCI (local CSV under `data/raw/`).

- Details: [`data/raw/README.md`](raw/README.md)
- Inspection: `poetry run python scripts/inspect_metropt3.py`

Raw CSV files remain gitignored.
