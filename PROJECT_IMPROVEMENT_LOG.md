# Project Improvement Log

## Phase 1 — Repository Audit

- Status: completed.
- Created `PROJECT_AUDIT.md`.
- Audited active and legacy scripts, saved results, leakage risks, metric
  inconsistencies and reproducibility blockers.
- Verified 59 tests passed.
- No model artifacts or saved metrics were modified.

## Phase 2 — Causal Preprocessing

- Status: completed.
- Added a separate `causal` preprocessing implementation.
- Retrospective preprocessing remains the default and existing baseline behavior
  remains unchanged.
- Added a `--preprocessing-mode` CLI option.
- Added `preprocessing.mode` to the configuration and summary metadata.
- Added tests for:
  - preventing future-observation leakage;
  - preserving recording gaps;
  - deterministic duplicate-timestamp aggregation.
- Verified by the focused preprocessing suite: 10 tests passed.

## Phase 8 — Experimental Protocol

- Status: in progress.
- Added centralized alarm-policy settings to `configs/config.yaml`.
- Added `src/evaluation/experiment_registry.py`.
- Added validation-only selected-policy JSON and experiment registry writing for
  the Isolation Forest evaluation flow.
- Added tests preventing test-based policy selection and test-derived fields in
  frozen policies.

## Phase 7 — Event Evaluation

- Status: completed.
- Added `evaluate_failure_warnings()` to the event-evaluation module.
- Added configurable warning horizons.
- Separates valid early warnings, post-onset detections and missed failures.
- Labels unmatched alarm events without claiming confirmed false alarms.

## Phase 4 — Fair Model Comparison

- Status: completed.
- Added a centralized `AlarmPolicyConfig` loader for budgets, calibration
  percentiles, persistence, bridging, cooldown and warning-horizon settings.
- Updated LSTM and Isolation Forest evaluation entry points to consume these
  settings where applicable.

## Phase 3 — Advanced EDA

- Status: completed.
- Added reusable operating-state, drift, failure-context and autocorrelation
  utilities.
- Extended the EDA script to generate advanced metric CSVs and failure-context
  plots while preserving existing outputs.

