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

- Status: completed.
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

## Phase 5 — Temporal Isolation Forest

- Status: completed.
- Added vectorized 60-row temporal feature extraction for continuous and state
  sensors.
- Added 9 continuous-window statistics per continuous feature and 2 state
  statistics per state feature.
- Added a separate Temporal Isolation Forest experiment under
  `models/temporal_isolation_forest_mixed_scaling/`.
- Temporal features are standardized using training-only fitted statistics.
- Threshold p99 is calibrated on failure-free validation temporal windows.
- Matched policy: 1 anomalous window, bridge 1 normal window, cooldown 5 minutes.
- Test metrics are report-only and were not used for policy selection.
- Actual saved experiment summary:
  - p99 threshold: 0.6251455384765374;
  - validation false alarms: 3.5184 per 24 hours;
  - validation point recall: 26.725%;
  - test point recall: 3.371%;
  - test false alarms: 0.6307 per 24 hours.
- These results indicate that temporal features did not improve held-out test
  recall in this experiment. This is not a causal or broad deployment finding.

## Critical Examiner Review

- Status: completed.
- Scientific correctness: retrospective preprocessing remains the reference
  implementation, while the separate causal mode is explicitly documented and
  not used to alter historical saved results.
- Leakage control:
  - chronological train/validation/test splitting is retained;
  - temporal training windows exclude documented failure overlap;
  - temporal feature scaling is fitted only on normal training windows;
  - percentile calibration uses failure-free validation windows;
  - test features and test metrics are report-only;
  - no test threshold or test alarm policy was used for selection.
- Existing functionality: full test suite passes, and the historical dashboard
  remains independent of the new temporal model.
- Result integrity: the temporal experiment was executed, and its threshold,
  metrics, score timelines and policy were written to separate model/result
  directories.
- Configuration: matched policy settings remain centralized in
  `configs/config.yaml`.
- Examined issue fixed: the temporal experiment no longer hard-codes p99; it
  reads the matched percentile from the centralized alarm-policy config.
- Edge case fixed: single-observation windows receive a zero linear slope.
- Remaining limitations:
  - the test split has one documented failure and cannot support broad
    generalization claims;
  - outside-failure alarms remain unverified, not confirmed false alarms;
  - the causal preprocessing mode has not yet been evaluated by retraining;
  - the Temporal Isolation Forest result is later than some failures and is
    not evidence of successful early warning;
  - explainability, new-data inference and live deployment remain outside the
    current implementation;
  - the operating-state heuristic is descriptive and is not an official state
    label.

## Phase — Causal Preprocessing Integration and Controlled Evaluation

- Status: completed; test-period results are retrospective/exploratory.
- Regenerated causal splits directly from the original raw MetroPT-3 CSV in
  `data/processed_causal_v1/`. Historical retrospective datasets, scores, and
  model artifacts were retained.
- Causal processing uses backward-as-of values at their grid-availability
  timestamps, forward-fills only within recording segments, retains gaps, and
  preserves 0/1 state features. Failure-overlapping training rows/windows are
  excluded from eligible training/scaler fitting; validation/test remain
  chronological and separate.
- Dataset facts: 1,516,948 raw rows and 1,514,495 causal processed rows. Split
  raw/processed counts are train 887,178/884,399, validation 278,650/281,136,
  and test 351,120/348,960. Raw cells had no missing values; missing expected
  grid observations within recording segments were 14/9/13, and preserved
  recording gaps were 191/61/79. Causal forward-carried grid counts were
  795,564/253,286/313,715. The training scaler excluded 10,940 failure rows;
  143,805 training windows remained eligible. There were 46,274 eligible
  validation windows and 57,414 eligible test windows, with 98.8% and 98.7%
  candidate-window coverage. The retrospective run has no preserved
  imputation-provenance record, so that comparison is reported as unavailable.
- Retrained the original Isolation Forest and LSTM Autoencoder architectures
  and trained the existing Temporal Isolation Forest on causal inputs. Seeds,
  feature order, configuration, scaler parameters, runtimes, and available
  resource information are saved with the versioned artifacts.
- Centrally configured matched policy: 60-row window, stride 6, failure-free
  validation p99 threshold per model, one anomalous window to activate, one
  normal window bridged, five-minute cooldown, 60-second gap break, and a
  predeclared 30-minute warning horizon. The horizon is an operational
  reporting assumption, not test-selected, and requires maintenance-domain
  confirmation.
- Actual causal test results (all retrospective/exploratory): Isolation Forest
  window F1 0.3851, PR-AUC 0.1884, event F1 0.2727, and 0.401 unmatched alarms
  per observed day; Temporal Isolation Forest F1 0.0443, PR-AUC 0.2214, event
  F1 0.1481, and 0.577 unmatched alarms/day; LSTM Autoencoder F1 0.0558,
  PR-AUC 0.0352, event F1 0.0291, and 6.697 unmatched alarms/day. Unmatched
  alarms are not confirmed false alarms.
- On the common 57,414 test timestamps, causal versus retrospective window F1
  was 0.3851 versus 0.3776 for Isolation Forest, 0.0443 versus 0.0389 for
  Temporal Isolation Forest, and 0.0558 versus 0.1365 for the LSTM. These
  differences do not establish causal preprocessing as generally superior;
  notably, the LSTM result declined.
- Actual simulated notifications for test failure #4 were: Isolation Forest
  5.92 minutes after onset under both modes; Temporal Isolation Forest 231.15
  minutes after onset causal and 261.15 minutes retrospective; LSTM 27.08
  minutes before onset causal and 25.08 minutes before onset retrospective.
  The LSTM notifications meet the fixed 30-minute horizon in this single
  documented event, but one failure is insufficient evidence of reliable
  warning performance. Computational, network, and actuator latency were not
  measured.
- Validation/test common timestamp counts were 46,274/57,414 across all models
  and preprocessing modes. Threshold calibration used failure-free validation
  scores only; the previously inspected test period did not select thresholds
  or policies.
- Generated `causal_dataset_summary.csv`, `causal_model_comparison.csv`,
  `causal_vs_retrospective_comparison.csv`, `causal_failure_event_analysis.csv`,
  `causal_alarm_policy_config.json`, `causal_preprocessing_metadata.json`,
  `causal_experiment_summary.md`, and six figures under the causal versioned
  result paths. The failure analysis includes both preprocessing modes and
  uses actual simulated notification timestamps for lead/delay classification.
- Review found and fixed a matched-policy schema defect: model policy records
  now include window size and stride, and the evaluator verifies exact policy
  equivalence. Legacy retrospective policy rows are hydrated from their saved
  LSTM configuration and gap setting without rewriting historical artifacts.
- Review also verified future-data invariance for pre-cutoff causal features,
  anomaly scores, and issued notifications; recording-gap/window boundaries;
  binary state features; notification/persistence timing; cooldown; and
  warning-horizon boundary behavior.
- Historical model artifact hashes matched their pre-phase values. The existing
  dashboard passed a Streamlit `AppTest` smoke run with no exceptions and
  rendered its title and nine subheaders using the frozen retrospective files.
- Validation: 90 automated tests passed; the full suite also passed with
  `DeprecationWarning` reporting enabled; Python compilation passed. The
  executed suite produced no deprecation warnings. A Streamlit AppTest
  bare-mode `ScriptRunContext` warning was observed; it is a harness/runtime
  warning, not a deprecation warning. The earlier reported batch of 40
  deprecation warnings was not reproduced in this phase, and no current project
  NumPy timedelta deprecation was observed.
- Limitations: labels cover only a small number of documented failures, the
  test period has prior exposure, and “unmatched” does not mean “false.” The
  comparison is offline, simulated, and does not include end-to-end inference
  or transport latency. Peak process memory was not captured. Do not claim
  generalization or deployment readiness.
- Recommended next phase: pause new model changes until the causal results and
  notification timing have been reviewed with the examiner/domain stakeholder;
  if continuing, prioritize documenting a defensible operational warning
  horizon and acquiring a genuinely untouched labeled evaluation period.

## Phase — Model Explainability and Weighted-LSTM Ablation

- Status: completed; test-period findings are retrospective/exploratory.
- Added isolated explainability outputs under
  `results/metrics/model_explainability_v1/` and
  `results/figures/model_explainability_v1/`. The analysis includes validation
  threshold sensitivity, test score/PR distributions, per-sensor LSTM
  reconstruction errors, temporal-feature correlation, Isolation Forest
  single-feature sensitivity, and an exact failure-#4 notification timeline.
  Historical and `causal_v1` results were not overwritten.
- Reproduced the causal test LSTM's saved average precision (0.035216), raw
  threshold F1 (0.055848), alarm-policy F1 (0.051948), and event F1 (0.029091)
  from persisted scores. PR-AUC in the project is
  `average_precision_score`, not trapezoidal area under the PR curve.
- Training-only diagnostics from 143,805 eligible windows showed that
  DV_pressure and Towers contributed 35.45% and 17.07% of original LSTM
  reconstruction error, while LPS contributed 0.14%. These standardized-input
  errors are model diagnostics, not evidence of physical causality. TP3 and
  Reservoirs temporal features are highly redundant (top correlation above
  0.99999).
- Executed one bounded inverse-residual feature-weighted LSTM ablation. Weights
  were derived exclusively from the original model's failure-excluded
  eligible training windows, bounded to [0.5, 2.0], and normalized to mean
  one. Architecture, features, seed, training settings, split, and alarm
  policy were held constant; validation alone drove early stopping and p99
  threshold calibration. The weighted model is isolated under
  `models/lstm_autoencoder_causal_weighted_v1/`.
- Both LSTMs were evaluated on the same 57,414 eligible test timestamps and
  956.9 observed hours. The original versus weighted results were: average
  precision 0.03522/0.01852; raw-threshold F1 0.05585/0.05425; alarm-policy
  window F1 0.05195/0.04735; event F1 0.02909/0.02036; and 267/385 unmatched
  alarms, or 6.697/9.656 per total observed day. Raw-threshold recall rose
  from 0.2584 to 0.2809, but other principal metrics and alarm burden worsened.
  Unmatched alarms are not confirmed false alarms. The result does not support
  claiming an improvement from weighting.
- Failure #4 simulated notification was 14:02:55 for the original causal LSTM
  (27.08 minutes before onset) and 14:04:55 for the weighted LSTM (25.08
  minutes before onset). Both meet the configured 30-minute horizon in this
  single documented event. Notification times use data availability after
  window completion and exclude compute, network, and actuator latency.
- Generated `model_explainability_summary.md`, training-only sensor error
  reference, per-sensor error tables, sensitivity/correlation tables, a
  failure-4 case-study CSV/timeline, and a weighted-ablation CSV/figure.
  `scripts/run_weighted_lstm_experiment.py --summarize-only` reproduces the
  comparison from saved scores without retraining and checks equivalent window
  timestamps. The alarm-rate summary uses the same total-observed-hours
  denominator for both LSTMs; metadata retains the separate normal-hours rate
  and documents the denominator distinction.
- Critical review: original causal and retrospective model artifacts remain
  isolated from the weighted model. The three historical model SHA-256 values
  matched their pre-phase values (original mixed-scaling LSTM, Isolation
  Forest, and Temporal Isolation Forest). The existing Streamlit AppTest
  rendered the dashboard title and nine subheaders with zero exceptions.
- Validation: full suite **94 passed** with `DeprecationWarning` reporting
  enabled; `compileall` for `scripts`, `src`, and `tests` passed; `git diff
  --check` passed. No deprecation warnings appeared in the test run. AppTest
  emitted the known bare-mode Streamlit `ScriptRunContext` warning, which is
  not a deprecation warning. The current weighted summary regenerated
  successfully from persisted scores.
- Limitations: the test period had prior exposure, labels are sparse, and only
  one documented test failure supports warning-timing analysis. The experiment
  is an offline single ablation, not an independent holdout, live inference
  test, or deployment validation. Training used CPU (8 reported cores,
  PyTorch 2.14.0+cpu) for 1,603.71 seconds; peak memory and real-world
  notification latency were not measured.
- Recommended next step: do not promote the weighted model or tune against the
  inspected test period. Seek a genuinely untouched labeled evaluation period
  and domain review of the 30-minute warning horizon before making broader
  reliability claims.

## Phase — Offline Inference and Dashboard

- Status: completed and reviewed.
- Added a local frozen-model registry for causal Isolation Forest, Temporal
  Isolation Forest, original LSTM Autoencoder, and the experimental weighted
  LSTM. Thresholds, schemas, scaler parameters, gap rules, and alarm settings
  are loaded from existing artifacts; uploaded data cannot refit models,
  scalers, or thresholds.
- Added CSV size/row/schema/numeric/timestamp/state validation, stable timestamp
  sorting and duplicate diagnostics, causal gap-aware preprocessing, training-
  fitted continuous scaling, binary-state checks, model scoring, matched alarm
  event construction, inference provenance, and CSV/JSON/Markdown exports.
- Added Overview, New Data Inference, Event Investigation, Model Comparison,
  and Methodology pages while preserving the original Historical Replay page.
  Updated the README and system architecture diagram. Added the `inference`
  source package to Poetry packaging.
- Browser-tested a 60-row synthetic sensor CSV through the live Streamlit
  upload flow using the frozen causal Isolation Forest: schema validation
  passed, 60 processed observations produced one eligible window (100%
  coverage), inference completed in 0.72 seconds, and all applicable
  score/event/metadata/summary downloads rendered. The issued notification
  timestamp was 00:09:50, the completed window's data-availability timestamp;
  it was not backdated. This is a UI smoke test, not a measured deployment
  latency result.
- Executed `scripts/verify_inference_consistency.py` on 351,120 raw observations
  from the original MetroPT-3 test segment. All four models exactly matched
  saved eligible-window counts (57,414 each), timestamps, threshold decisions,
  and alarm event tables. Maximum preprocessed feature delta was 3.55e-15.
  Maximum score deltas were 5.55e-17 (both Isolation Forests), 4.47e-8
  (original LSTM), and 2.82e-8 (weighted LSTM); all were within the frozen
  1e-6 score tolerance. Notification counts matched at 19, 25, 271, and 389,
  respectively. The report is saved at
  `results/metrics/inference_validation_v1/inference_consistency_report.json`.
- Bounded Isolation Forest inference to one scikit-learn worker after an
  initial upload smoke attempt exposed severe process oversubscription from
  the artifact's training-time `n_jobs=-1` setting. This affects execution
  parallelism only; it does not retrain the artifact or change score values.
  Runtime settings and measured inference seconds are included in export
  metadata.
- Validation: complete automated suite passed (**101 passed**); Python
  compilation passed for `src`, `scripts`, `app`, and `tests`; `git diff
  --check` passed. Focused inference/dashboard tests passed with
  `DeprecationWarning` treated as an error (12 passed). AppTest rendered New
  Data Inference and Historical Replay without exceptions. `poetry check`
  passed but reported existing Poetry metadata deprecations for `name`,
  `version`, `description`, `readme`, and `authors`; these were not changed as
  they are unrelated to the inference feature.
- Limitations: model weights, model metadata, raw MetroPT-3 data, and saved
  experiment outputs are local artifacts ignored by Git; the dashboard requires
  those artifacts to be present. Upload inference has no labels and cannot
  measure precision, recall, failure-warning reliability, or real-world
  notification latency. Test-period comparisons remain retrospective and
  exploratory. The shared alarm-event helper still resides in the evaluation
  script module, which is an architectural coupling to consider separately.
- Recommended next step: document or provide a reproducible way to obtain the
  Git-ignored model/data artifacts, then validate warning performance on a
  genuinely untouched labeled period before making deployment claims.

## Final Technical Audit and Submission Freeze

- Status: completed.
- Added the artifact manifest/checker and official MetroPT-3 retrieval script.
- Added a reusable source alarm builder and removed the inference pipeline's
  dependency on an evaluation script implementation.
- Refreshed Poetry metadata and lock configuration; `poetry check` passed.
- Verified 65 listed artifacts, including the synthetic demo.
- Reran consistency for all four causal models after the alarm refactor:
  57,414 windows and matching alarm events for each model.
- Complete suite passed 101 tests; alarm/inference focused suite passed 26
  tests; compileall and `git diff --check` passed.
- An isolated Poetry main-environment installation succeeded in a short
  Windows path. Core imports and artifact verification passed.
- Added the final audit, verified metrics CSV, metric dictionary, experiment
  registry, reproducibility checklist, demo guide and completion summary.
- No external artifact publication was performed. The external UCI download
  test timed out; existing raw-data checksum verification remains successful.
- Remaining blockers are genuine artifact locality, the lack of an untouched
  holdout period, sparse failure labels and the need for domain validation of
  warning-horizon and real-world latency assumptions.

