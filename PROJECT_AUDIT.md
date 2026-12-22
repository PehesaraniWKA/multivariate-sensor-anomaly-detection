# PROJECT_AUDIT.md

## Scope

This audit verifies the current repository implementation and distinguishes:

- the active mixed-scaling experiment pipeline;
- saved frozen experiment artifacts;
- legacy or overlapping scripts;
- implementation findings that require correction;
- documentation inconsistencies that need report updates.

No model results were changed or regenerated during this audit.

## Executive summary

The project has a complete offline experimental pipeline and a working Streamlit
historical replay. The central mixed-scaling implementation is reusable and the
test suite previously passed 59 tests.

The highest-priority scientific issue is that the retrospective preprocessing
resamples continuous values using within-bin means and time interpolation.
Those operations are suitable for retrospective analysis but can use future
information when interpreted as a simulated real-time process.

The principal documentation inconsistency is that the repository distinguishes
between an individually selected policy and a matched-policy comparison:

| Item | Individually selected | Matched 5-minute comparison |
|---|---:|---:|
| LSTM cooldown | 0 minutes | 5 minutes |
| Isolation Forest cooldown | 5 minutes | 5 minutes |
| Selection basis | Validation only | Validation plus fixed matched policy |

These are not contradictory outcomes; they describe two separate comparisons.
Documentation must label the comparison clearly.

## Active pipeline

The active mixed-scaling pipeline is:

1. `scripts/run_preprocessing.py`
2. `scripts/train_lstm.py`
3. `scripts/calibrate_lstm_thresholds.py`
4. `scripts/evaluate_lstm_alarm_policies.py`
5. `scripts/evaluate_isolation_forest.py`
6. `scripts/audit_isolation_forest_events.py`
7. `app/streamlit_app.py`

Supporting implementations include:

- `src/data/preprocessing.py`: validation, splitting, resampling and scaling;
- `src/data/window_dataset.py`: gap-aware and failure-aware sliding windows;
- `src/models/isolation_forest.py`: Isolation Forest wrapper;
- `src/models/lstm_autoencoder.py`: LSTM training and reconstruction scores;
- `src/evaluation/thresholding.py`: threshold strategies;
- `app/dashboard_data.py`: frozen dashboard data loading.

## Findings

| Severity | Finding | Evidence | Recommended correction |
|---|---|---|---|
| High | Retrospective resampling can introduce temporal leakage | `prepare_time_series_split()` uses resampling-bin `.mean()` and time interpolation. The implementation is in `src/data/preprocessing.py`. | Add a separate causal preprocessing mode. Timestamp observations by availability and prohibit within-bin future values. |
| High | Split and window boundaries are not embedded in every resampling result | Splits are processed separately, but mode and validation need explicit split-boundary checks and tests. | Add explicit boundary IDs and tests that no window spans a split or long recording gap. |
| High | Duplicate timestamps are reported but not resolved | `validate_dataframe()` counts duplicates and sorts rows, but does not define an aggregation policy. | Add an explicit policy to reject, de-duplicate or aggregate duplicates, and test each case. |
| High | Test data is already inspected | The repository contains test scores and alarm-policy outputs. The test period must not be relabeled as an untouched holdout for later experiments. | Preserve historical test outputs and label any revised analysis as retrospective or exploratory. |
| Medium | Documentation mixes individually optimized and matched policies | The LSTM and Isolation Forest are individually selected in `lstm_isolation_forest_comparison.csv`, while `lstm_isolation_forest_matched_policy_comparison.csv` fixes five-minute cooldown. | Use separate report sections and labels for individual and matched policies. |
| Medium | LSTM and report cooldown values are not inherently contradictory | `PROVISIONAL_LSTM_POLICY` sets a 0-minute cooldown in `scripts/evaluate_isolation_forest.py`; the matched comparison sets 5 minutes. | State the policy configuration whenever reporting LSTM metrics. |
| Medium | Alarm budget inconsistency is resolved in the code | `VALIDATION_FALSE_ALARM_BUDGET = 5.0` in `scripts/evaluate_isolation_forest.py` and `validation_false_alarm_budget_per_24h: 5.0` in saved metadata. | Use five events per 24 hours as the active reference budget unless a future experiment states otherwise. |
| Medium | Legacy scripts use a separate threshold protocol | `scripts/run_capstone_experiments.py` uses label-aware test-threshold experiments and is not the main percentile/alarm-policy pipeline. | Mark it as legacy or experimental. Keep it out of the final matched policy comparison. |
| Medium | Test recall is sensitive to which policy table is quoted | The Isolation Forest test recall is 69.66% in the matched-policy and individual saved comparison. The 66.99% value is not the active matched-table value. | Verify the source table before publication and retain the exact corresponding threshold/policy. |
| Medium | Warning-delay values describe different populations | 4.13 minutes appears for validation failure #3 under an individually selected LSTM policy; 4.08 minutes appears for test failure #4. | Present split and failure IDs explicitly and round consistently. |
| Medium | Event matching may classify a sustained alarm as repeated detections | `_build_alarm_events()` and `_failure_event_metrics()` record candidate clusters and cooldown behavior. A single failure may have repeated notifications. | Define a documented early-warning horizon and one-to-one or many-to-one matching protocol. |
| Medium | Streamlit uses machine-specific absolute paths in saved JSON | The LSTM configuration contains absolute Windows paths for `checkpoint_path` and TensorBoard log directory. | Replace machine-specific paths with repository-relative paths or treat them as run metadata only. |
| Low | README has extensive but potentially stale narrative values | The README contains multiple policy descriptions and historical findings. | Consolidate numerical results in a generated final comparison table and review against saved CSV artifacts. |
| Low | Repository includes duplicate/legacy experimental data | Both `data/processed/` and `data/processed_mixed_scaling/` exist, and baseline plus mixed-scaling artifacts coexist. | Document which directories belong to each experiment; retain only for reproducibility, not as competing active outputs. |
| Low | Result generation has no central experiment registry | Scripts write independent CSV/JSON artifacts. | Add experiment IDs, commit IDs, dataset versions and selected-policy records in a future registry. |

## Verified metric inconsistencies

### LSTM cooldown

The source code supports the 0-minute and 5-minute policies:

- `PROVISIONAL_LSTM_POLICY` selects 0 minutes:
  `scripts/evaluate_isolation_forest.py:35-40`.
- `MATCHED_COMPARISON_POLICY` fixes 5 minutes:
  `scripts/evaluate_isolation_forest.py:41-46`.

The active saved tables contain:

- individual comparison in
  `results/metrics/mixed_scaling/lstm_isolation_forest_comparison.csv`;
- matched comparison in
  `results/metrics/mixed_scaling/lstm_isolation_forest_matched_policy_comparison.csv`.

Conclusion: 0 versus 5 minutes is two separate policy comparisons, not one
unresolved numerical inconsistency.

### Isolation Forest test recall

The matched comparison reports Isolation Forest test recall as **69.66%**.
The saved file `lstm_isolation_forest_matched_policy_comparison.csv` is the
authoritative matched result.

The **66.99%** value should not be used without identifying an exact source
table and policy. It is not the value in the active matched-policy CSV.

### LSTM early-warning timing

The active files distinguish:

- validation failure #3 delay: **-4.13 minutes** in the matched table;
- test failure #4 delay: **-4.08 minutes** in the matched table.

Conclusion: 4.13 and 4.08 are not the same split/failure. Report the correct
value beside its failure and split.

### Validation alarm budget

The implementation and metadata use a **five false-alarm events per 24-hour**
budget. The M2 report says five in the current repository context, while
historical narrative may mention four. Use five for all final active
comparisons.

## Preprocessing and leakage findings

`prepare_time_series_split()` groups rows into segments separated by gaps longer
than the configured threshold. Within each segment it:

- averages continuous values into resampling bins;
- takes the last state observation in each bin;
- interpolates continuous values with `method="time"`;
- forward-fills state values.

This is retrospective and may be scientifically appropriate for the historical
archive. It is not sufficient for a claim of causal or real-time preprocessing.

Missing timestamp handling currently:

- validates timestamp parseability;
- sorts the frame;
- reports duplicates;
- does not remove duplicates or define a duplicate aggregation rule.

Scale fitting is train-only and supports a mixed continuous/state design. The
active `mixed_scaling` run recorded:

- 884,399 total training rows;
- 873,459 normal training rows;
- 10,940 failure rows excluded from the fit;
- seven standardized continuous features;
- eight retained state features.

## Window and scoring findings

`valid_window_start_indices()` prevents windows from crossing:

- invalid timestamps;
- non-positive or overly large timestamp gaps;
- documented failure intervals when explicitly supplied.

The implementation checks each 60-row window, but it does not separately
manifest an experiment-level split-boundary identifier. Tests cover some failure
and gap behavior.

Isolation Forest scores every row and averages row scores over valid windows.
LSTM scores reconstruction error for valid 60-row windows. Both active
mixed-scaling scripts set window size 60 and stride 6.

Potential improvement: centralize the window size, stride, gap threshold and
feature list in one validated experiment configuration rather than reading them
from model/config plus preprocessing summary combinations.

## Threshold and policy findings

The active percentile calibration script derives p95/p97/p99 from validation
window scores outside documented failure intervals. Test scores are used only
for reporting.

The alarm policy implementation:

- clusters threshold hits;
- allows persistence of 1, 2 or 3 anomaly windows;
- bridges 0 or 1 normal window;
- applies 0 or 5-minute cooldown options;
- resets cooldown-related candidate handling at recording gaps.

The 36-policy grid is scientifically traceable, but final policy selection must
remain visibly separate from test metrics. The LSTM no-cooldown provisional
policy and the Isolation Forest five-minute individually selected policy are
documented in code.

The legacy `evaluate_lstm.py` and `run_capstone_experiments.py` use label-aware
threshold selection. They should not be described as the active validation-
percentile alarm-policy protocol.

## Event evaluation findings

The event implementation distinguishes:

- candidate start;
- first notification;
- alarm end;
- alarm-clear observation;
- cooldown suppression;
- unmatched/outside-failure events.

This is more defensible than calling every outside-failure event a false alarm.

However, the current matching considers alarm overlap with a failure event.
There is no explicit configurable warning horizon and no separately implemented
one-to-one/one-to-many policy. That is required before claiming formal early-
warning performance.

## Dashboard findings

`app/streamlit_app.py` is a historical replay application. It:

- loads frozen score timelines;
- loads frozen alarm events;
- displays raw sensor context;
- distinguishes candidate events from notifications;
- displays model-comparison and clear-status information.

It does not retrain or connect to live equipment.

Required dashboard dependencies are listed and missing inputs produce an
application error. New-data upload and live inference are proposed features,
not implemented functionality.

## Reproducibility findings

Verified positive:

- `pyproject.toml` and `poetry.lock` are present;
- frozen model and preprocessing configuration artifacts exist;
- split sizes and timestamps are recorded;
- seed 42 is used in LSTM and Isolation Forest configurations;
- 59 tests previously passed;
- the Streamlit app returned HTTP 200 in a smoke check.

Verified blockers or cautions:

- a previous LSTM rerun was interrupted at epoch 8 by a TensorBoard
  `PermissionError` under OneDrive;
- later outputs in that log should be treated as existing/saved artifacts until
  a clean completed rerun is verified;
- the LSTM config contains absolute Windows paths;
- a standalone `requirements.txt` is not present;
- hardware should be reported as CPU-only in the final report.

## Legacy and active script classification

| Script | Classification | Recommended use |
|---|---|---|
| `scripts/run_preprocessing.py` | Active | Mixed-scaling preprocessing |
| `scripts/train_lstm.py` | Active | LSTM training |
| `scripts/calibrate_lstm_thresholds.py` | Active | Percentile calibration |
| `scripts/evaluate_lstm_alarm_policies.py` | Active | LSTM alarm-policy grid |
| `scripts/evaluate_isolation_forest.py` | Active | Isolation Forest fit, calibration and comparison |
| `scripts/audit_isolation_forest_events.py` | Active | Isolation Forest event audit |
| `scripts/evaluate_lstm.py` | Legacy/secondary | Legacy label-aware evaluation |
| `scripts/run_capstone_experiments.py` | Legacy/secondary | Controlled historical experiments |
| `scripts/analyze_lstm_validation_scores.py` | Supporting analysis | Distribution and sensor investigation |
| `scripts/compare_lstm_scaling_runs.py` | Supporting analysis | Scaling comparison |

## Prioritized implementation plan

### Priority 1 — Correctness and validation

1. Resolve OneDrive/TensorBoard writing issues.
2. Complete a clean LSTM rerun.
3. Freeze final model, threshold and policy artifacts.
4. Add explicit experiment and selected-policy metadata.
5. Document all split and window boundaries.

### Priority 2 — Causal preprocessing

1. Add a causal resampling and imputation mode.
2. Add out-of-order and duplicate timestamp handling.
3. Add tests for future-information absence.
4. Compare retrospective and causal outputs separately.

### Priority 3 — Fair model comparison

1. Centralize alarm policy configuration.
2. Fix a consistent validation false-alarm budget.
3. Run matched and individually optimized policy comparisons again.
4. Recalculate metrics using the same event matching rules.
5. Add cooldown sensitivity analysis.

### Priority 4 — Event methodology

1. Add configurable warning horizons.
2. Define repeated alarms and matching cardinality.
3. Produce per-failure detection and delay tables.
4. Calculate exposure time and unmatched alarm rates consistently.

### Priority 5 — Reproducibility and reporting

1. Add `PROJECT_IMPROVEMENT_LOG.md`.
2. Add `REPRODUCIBILITY_CHECKLIST.md`.
3. Replace saved machine-specific paths with portable metadata.
4. Update README numerical claims to named active and matched policies.
5. Generate a clean final report table directly from saved verified artifacts.

## Dependencies between phases

- Causal preprocessing precedes new model retraining.
- Final policy centralization precedes dashboard and comparison updates.
- Warning-horizon definitions precede event-level report improvements.
- Clean final model artifacts precede report and reproducibility evidence.
- Dashboard can be improved after final policy artifacts are frozen.

## Experiments requiring significant compute

- LSTM retraining and hyperparameter experiments are the most compute-intensive
  based on the saved CPU run.
- Temporal Isolation Forest and weighted-LSTM experiments can be evaluated
  after the causal and standard reference runs are stabilized.
- Cooldown and percentile grid evaluation is relatively lightweight once scores
  and valid windows are frozen.

