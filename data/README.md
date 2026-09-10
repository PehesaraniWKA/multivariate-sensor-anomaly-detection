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

Dataset acquisition and loading are deferred to a later phase. This folder exists so the project layout is ready before any ML work begins.
