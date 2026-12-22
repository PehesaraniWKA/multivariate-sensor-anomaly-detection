# Final Reproducibility Checklist

## Code and environment

- [x] Dependencies are declared in `pyproject.toml` and `poetry.lock`.
- [x] The supported interpreter is Python 3.12.
- [x] A short-path isolated Poetry main environment installed successfully and
  core package imports plus artifact verification passed.
- [ ] Original GPU/CPU wall-clock hardware is independently reproducible; the
  saved metadata records CPU counts and platform, and peak memory was not
  captured.
- [x] Fixed seed 42 is documented for model and experiment configurations.
- [x] Artifact and metric verification commands are documented.

## Data

- [x] MetroPT-3 is public through the UCI official dataset page.
- [x] The exact raw filename, official URL and known raw SHA-256 are recorded
  in `ARTIFACT_MANIFEST.json` and `scripts/download_metropt3.py`.
- [x] Chronological train/validation/test boundaries are saved in causal
  preprocessing metadata.
- [x] Causal resampling, within-segment forward-fill, gap limits and training
  scaler fitting are documented in code and metadata.
- [ ] A fresh checkout is not a one-command fully offline experiment package:
  data, model and result artifacts remain Git-ignored. The public raw CSV can
  be acquired only when network access to UCI is available and terms permit.

## Model and training

- [x] Isolation Forest architecture and 200-estimator configuration are saved.
- [x] Temporal Isolation Forest window, stride and 79 temporal features are saved.
- [x] LSTM architecture, input/latent/hidden dimensions, learning rate,
  batch size, epochs/patience and seed are saved in model configuration.
- [x] Thresholds are p99 validation thresholds calibrated outside test scores.
- [x] Alarm policy is 60 windows, stride 6, one hit, one bridged normal window,
  five-minute cooldown and a 30-minute warning horizon.
- [ ] Independent untouched test-set reproduction is not claimed; test findings
  are explicitly retrospective/exploratory.

## Execution

- [x] 101 complete automated tests passed before the alarm-policy refactor.
- [x] The alarm-policy and inference focused suite passed after refactoring.
- [x] Final local runs: `scripts/verify_artifacts.py`, full suite, consistency,
  `poetry check`, compilation and `git diff --check` were executed.
- [x] Inference consistency verification matched 57,414 eligible windows and
  alarm-event tables for all four causal models.

## Scientific interpretation

- [x] Raw-threshold, alarm-policy, event and average-precision metrics are
  separated in the metric dictionary.
- [x] Unmatched alarms are not described as confirmed false alarms.
- [x] Notification times are described as simulated and latency-excluded.
- [x] Sparse labels and one documented test failure are listed as limitations.
