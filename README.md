# An End-to-End Multivariate Time-Series Anomaly Detection and Failure Warning System for Industrial Equipment

CS5998 Master's Capstone Project

## Project objective

Build a reproducible end-to-end system that:

1. Ingests multivariate industrial sensor time series
2. Detects anomalies using classical and deep learning approaches
3. Groups detections into failure-relevant warning events
4. Exposes results through a Streamlit dashboard

Target methods include Isolation Forest and an LSTM autoencoder, with evaluation, thresholding, and event grouping layered on top.

## Milestone 2 technical checkpoint

| Submission item | Status | Evidence |
|---|---|---|
| Data preprocessing | Complete | [Preprocessing implementation](src/data/preprocessing.py), [preprocessing command](scripts/run_preprocessing.py) |
| Exploratory data analysis | Complete | [EDA findings](docs/eda_findings.md), [reproduction script](scripts/run_eda.py) |
| Baseline and second method | Complete | [Frozen experiment comparison](#frozen-experiment-record): Isolation Forest baseline and LSTM Autoencoder |
| System architecture diagram | Complete | [Architecture diagram](docs/system_architecture.md) |
| Code/system link | Complete | [GitHub repository](https://github.com/PehesaraniWKA/multivariate-sensor-anomaly-detection) |
| Demo video (maximum 6 minutes) | **To record** | [Timed demo guide](docs/milestone2_demo.md); the video itself is not in this repository |

The demo is a replay of saved experiment outputs, not a live equipment connection.
Record and submit the video separately after following the timed guide.

## Current implementation status

### Completed

**Phase 1 — Project foundation**

- Poetry-managed Python 3.12 environment and dependencies
- Repository layout (`src/`, `app/`, `configs/`, `data/`, `scripts/`, `tests/`)
- Model and evaluation modules, plus the Streamlit dashboard entry point

**Phase 2 — MetroPT-3 data understanding**

- Official UCI MetroPT-3 CSV loaded from `data/raw/` (gitignored)
- Raw loader and inspection utilities (`src/data/loader.py`, `src/data/understanding.py`)
- Inspection CLI: `scripts/inspect_metropt3.py`
- Dataset summaries: `results/metrics/dataset_summary.json` / `.txt`
- Understanding figures: `results/figures/data_understanding/`
- Notebook: `notebooks/01_data_understanding.ipynb`

**Phase 3 — Validation and preprocessing**

- Dataset validation and chronological train/validation/test split
- Segment-aware 10-second resampling; long timestamp gaps are never interpolated across
- Continuous sensors are time-interpolated within segments; state features use last-value resampling and forward-fill
- Train-only `StandardScaler`, fitted on training rows outside documented failure windows
- Implementation: `src/data/preprocessing.py`
- CLI: `scripts/run_preprocessing.py`
- Processed splits written to `data/processed/` (`train.csv`, `validation.csv`, `test.csv`)
- Summary: `results/metrics/preprocessing_summary.json`
- Tests: `tests/test_preprocessing.py`

Documented failure rows remain in their chronological CSV split. They are excluded
from scaler and Isolation Forest fitting when configured; LSTM windows also
exclude them when the same setting is enabled. They are not moved between splits.
With the current cutoffs, failures #1/#1b are in the training period, #3 is in
validation, and #4 is in test; therefore only #4 is an independent test failure.
LSTM windows are also prevented from crossing gaps larger than the configured
`preprocessing.max_contiguous_gap_seconds`.

**Phase 4 — Exploratory data analysis**

- EDA CLI: `scripts/run_eda.py`
- Notebook: `notebooks/02_eda.ipynb`
- Figures are generated under `results/figures/eda/` (distributions, correlation matrix, key time series)
- Findings write-up: `docs/eda_findings.md`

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
- Historical Streamlit monitoring dashboard is implemented in
  `app/streamlit_app.py`; it replays the frozen model outputs without retraining.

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

# Phase 3 — validate, chronologically split, resample within continuous segments,
#           scale from normal training rows, and write processed CSVs
poetry run python scripts/run_preprocessing.py

# Causal/offline-simulation preprocessing: resampled values use only observations
# available at or before each timestamp and are never interpolated across gaps.
# This is separate from the existing retrospective mixed-scaling experiment.
poetry run python scripts/run_preprocessing.py --run-name causal_mixed_scaling --scaling-method continuous_only --preprocessing-mode causal

# Phase 4 — generate EDA figures and findings
poetry run python scripts/run_eda.py

# Notebooks
poetry run jupyter notebook notebooks/01_data_understanding.ipynb
poetry run jupyter notebook notebooks/02_eda.ipynb

# Train on normal training windows; use normal-only validation for early stopping.
# Full validation scores, including documented failures, are saved with window timestamps.
CUDA_VISIBLE_DEVICES=0 poetry run python scripts/train_lstm.py --stride 6

# or run on CPU only
CUDA_VISIBLE_DEVICES= poetry run python scripts/train_lstm.py --stride 6

# Inspect validation score distributions, per-sensor errors, and top outside-failure windows
poetry run python scripts/analyze_lstm_validation_scores.py

# Controlled Experiment B — scale continuous sensors and preserve state features as 0/1.
# The run name isolates processed data, scores, model, figures, and TensorBoard logs;
# Experiment A's baseline artifacts remain in their original locations.
poetry run python scripts/run_preprocessing.py --run-name mixed_scaling --scaling-method continuous_only
poetry run python scripts/train_lstm.py --run-name mixed_scaling --stride 6
poetry run python scripts/analyze_lstm_validation_scores.py --run-name mixed_scaling
# Analyze the baseline first if its sensor-error summary is not already present.
poetry run python scripts/compare_lstm_scaling_runs.py --run-name mixed_scaling
# Creates matched score timelines/distributions, raw sensor-context plots and summaries,
# and comparison CSVs. Recording gaps are shown as breaks; no threshold is selected.

# Legacy evaluation: searches 200 thresholds between the full validation score
# minimum/maximum and selects the one maximizing F1 against validation labels
# (including documented failure #3). This is not normal-only calibration.
poetry run python scripts/evaluate_lstm.py --stride 6
poetry run python scripts/evaluate_lstm.py --run-name mixed_scaling --stride 6

# Calibrate p95/p97/p99 on validation windows outside documented failures only;
# evaluate those frozen thresholds on test and group alarms into events.
poetry run python scripts/calibrate_lstm_thresholds.py --run-name mixed_scaling

# Test fixed alarm policies: 1/2/3 alert windows, bridge 0/1 normal window,
# and 0/5 minute notification cooldowns. Test labels are for reporting only.
poetry run python scripts/evaluate_lstm_alarm_policies.py --run-name mixed_scaling

# Fit and compare Isolation Forest on the same mixed-scaling data/windows,
# with normal-only validation percentile calibration and report-only test metrics.
poetry run python scripts/evaluate_isolation_forest.py --run-name mixed_scaling

# Audit matched failures and the largest outside-report Isolation Forest bursts
# against raw sensors, state signals, recording gaps, and one-feature perturbations.
poetry run python scripts/audit_isolation_forest_events.py --run-name mixed_scaling

# Optional separate temporal-feature Isolation Forest experiment.
# It does not overwrite the original row-level Isolation Forest model.
poetry run python scripts/evaluate_temporal_isolation_forest.py --run-name mixed_scaling

# Causal preprocessing integration and matched causal evaluation.
# This reads the original raw CSV, writes versioned outputs, and leaves the
# retrospective mixed_scaling datasets/models/results unchanged.
poetry run python scripts/run_preprocessing.py --run-name causal_v1 --scaling-method continuous_only --preprocessing-mode causal
poetry run python scripts/train_lstm.py --run-name causal_v1 --stride 6
poetry run python scripts/evaluate_lstm.py --run-name causal_v1
poetry run python scripts/calibrate_lstm_thresholds.py --run-name causal_v1
poetry run python scripts/evaluate_lstm_alarm_policies.py --run-name causal_v1
poetry run python scripts/evaluate_temporal_isolation_forest.py --run-name causal_v1
poetry run python scripts/evaluate_isolation_forest.py --run-name causal_v1
poetry run python scripts/summarize_causal_experiment.py --run-name causal_v1

# Causal timestamps represent when the backward-as-of values are available.
# Imputation carries the last observation forward only within each recording
# segment; digital features remain 0/1. Thresholds are model-specific p99 values
# calibrated from validation windows outside documented failures. Alarm policy
# settings, including a 60-second recording-gap break, are centralized in
# configs/config.yaml. All test-period results are retrospective/exploratory.
# Outputs are isolated under data/processed_causal_v1/,
# models/*_causal_v1/, results/metrics/causal_v1/, and
# results/figures/causal_v1/.

# LSTM settings are read from configs/config.yaml. Score CSVs contain
# window_start, window_end, and reconstruction_error columns.
# The controlled scaling comparison does not select a threshold. Its outputs are
# saved under results/metrics/mixed_scaling/.
# Calibration writes lstm_threshold_calibration.csv and
# lstm_test_events_by_threshold.csv under the run's metrics directory.
# Test scores report performance only; they never select thresholds.
# Event detection delay uses the first alert window's end time.
# Alarm events break at the centrally configured 60-second recording-gap limit
# for this matched run, and clear after bridge_normal_windows + 1 normal windows.
# Cooldown suppresses repeat notifications without merging candidate events.
# Policy results are in lstm_alarm_policy_comparison.csv,
# lstm_validation_alarm_events.csv, and lstm_test_alarm_events.csv.
# Point-wise alarm-active predictions begin only once the persistence requirement
# is met; pre-trigger anomaly windows are not counted as already alarmed.
# In event files, start_time is the first threshold-hit window start;
# notification_time is the window-end availability time when persistence confirms.
# Notification timestamps are simulated; compute and transport latency are excluded.
# At a split/gap boundary, an unconfirmed alarm remains active through the last
# observed window and alarm_clear_observed is false.
```

For the causal comparison, the warning horizon is fixed at 30 minutes as a
predeclared operational reporting assumption, not tuned against the test period.
It should be confirmed with maintenance-domain stakeholders before deployment.
The executed metrics, notification-based failure analysis, policy parameters, and
figures are recorded under `results/metrics/causal_v1/` and
`results/figures/causal_v1/`; all test-period results are exploratory because
that period was previously inspected.

### Causal model explainability and weighted-LSTM ablation

The explainability run reads the saved causal data, model scores, alarms, and
model artifacts without changing the historical retrospective or `causal_v1`
outputs. Reproduce the analysis and the separate weighted-loss run with:

```bash
poetry run python scripts/analyze_model_explainability.py
poetry run python scripts/run_weighted_lstm_experiment.py
poetry run python scripts/run_weighted_lstm_experiment.py --summarize-only
```

The `--summarize-only` option regenerates the ablation CSV and figure from the
saved baseline and weighted-model scores without retraining. The analysis
summary is in
`results/metrics/model_explainability_v1/model_explainability_summary.md`.

The analysis artifacts are versioned under
`results/metrics/model_explainability_v1/` and
`results/figures/model_explainability_v1/`. They include validation threshold
sensitivity, exploratory test score/PR distributions, LSTM sensor error by
failure overlap, descriptive compressor state and month, temporal-feature
correlations, Isolation Forest single-feature sensitivity, and an exact
failure-#4 notification case study. PR-AUC in the project means average
precision (`average_precision_score`).

On eligible causal LSTM training windows, DV_pressure accounted for 35.45% of
the original model's mean feature reconstruction error and Towers 17.07%,
while LPS accounted for 0.14%. These errors are in model input space: continuous
sensors are standardized and state signals remain binary. The single weighted
run therefore uses inverse per-feature training residuals, bounded to [0.5, 2]
and normalized to mean one. The weights come only from the original LSTM's
failure-excluded training windows; validation is reserved for early stopping
and p99 threshold calibration. Architecture, seed, data splits, feature order,
and matched alarm policy remain fixed. This is one controlled ablation, not a
hyperparameter search.

The original causal LSTM's failure-#4 warning was issued at 14:02:55, after a
60-observation window ending at that data-availability timestamp and with the
one-window persistence rule satisfied. The documented onset was 14:30, so the
simulated lead was 27.08 minutes. That alarm cleared at 14:10:55 (clear
confirmed at 14:12:55), before failure onset; it is not an alarm whose later
interval overlap creates an apparent early warning. Inference and transport
latency were not measured. The test period was previously inspected, so all
new test results remain retrospective/exploratory.

The weighted-loss ablation did not improve overall test performance: average
precision decreased from 0.03522 to 0.01852, alarm-policy window F1 from 0.05195
to 0.04735, and event F1 from 0.02909 to 0.02036. Unmatched alarms increased
from 267 (6.697 per observed day) to 385 (9.656 per observed day); the
denominator is the same 956.9 observed test hours for both models. Raw-threshold
recall rose from 0.2584 to 0.2809, but raw-threshold F1 declined from 0.05585
to 0.05425. The single documented failure-#4 warning remained within the
configured 30-minute horizon for both models: simulated notifications at
14:02:55 (27.08 minutes before onset) for the original LSTM and 14:04:55
(25.08 minutes before onset) for the weighted LSTM. These sparse-label,
previously-inspected test findings are exploratory, not evidence that the
weighted model generalizes or is deployable. The training run took 1,603.71
seconds on CPU (8 reported cores; PyTorch 2.14.0+cpu); peak memory was not
recorded.

### Mixed-scaling LSTM alarm-policy findings

Historical wording such as “false alarm” below means an issued event that did
not match a documented failure interval. Since the dataset has sparse,
incomplete labels, these are unmatched alarms, not confirmed false alarms.

The frozen candidate uses the mixed-scaling run: 15 features (seven continuous
features standardized on normal training rows; eight state features preserved),
60-row windows with stride 6, and a 60-second maximum source-data gap. The
LSTM configuration is hidden size 64, latent size 16, one layer, dropout 0,
batch size 64, learning rate 0.001, and seed 42. Training stopped at epoch 17;
the best checkpoint was epoch 9 (validation loss 0.034456).

Thresholds 0.186836, 0.195787, and 0.235773 are the 95th, 97th, and 99th
percentiles of normal-only validation scores. The alarm-policy run evaluated
all 36 combinations of those thresholds, persistence (1/2/3 anomalous windows),
normal-window bridging (0/1), and notification cooldown (0/5 minutes).

Across the grid, validation normal-period false alarm events ranged from 1.29
to 16.13 per 24 hours; the held-out test period ranged from 5.78 to 13.57 per
24 hours. Every configuration generated at least one event overlapping the
single documented failure in each evaluated period, but this does not imply
continuous failure coverage: validation point recall was only about 0.39% to
0.67%. The p99 / three-hit / one-normal-window-bridge setting had 0.46%
validation recall; its 60.3% recall and 5.78 false alarm events per 24 hours
are **test** results. This is an illustrative operating point, not a selected
deployment policy. Test results are reported only and were not used to select
a threshold or policy.

The provisional maximum is five false-alarm events per 24 hours, applied to
validation only. Among policies within that budget that detected validation
failure #3, the p99 threshold (0.235773), one-hit persistence, one-window
bridging, and no cooldown had the highest validation point recall: 0.67%, with
1.96 normal-period false alarm events per 24 hours, 100% event recall for #3,
and a first alert 4.13 minutes before onset. This is a provisional selection
under the explicit objective of maximizing validation point recall subject to
the budget, not a deployment-ready policy.

Held-out test results are report-only: this setting produced 9.38 false alarm
events per 24 hours, 65.9% point recall, and detected failure #4 about 4.08
minutes before onset. Its test false-alarm rate exceeds the provisional budget,
so generalization is not established; do not retune against this test result.
There is only one documented failure in each evaluated period. `alarm_clear_observed`
is false when a split or recording gap ends before clear confirmation; the
alarm remains active through the last observed window and its true clear time
is unknown.

### Alarm timestamp audit

The event files distinguish candidate support from an actual notification:
`start_time` is the first threshold-hit window start, while `notification_time`
is the window-end/data-availability timestamp at which persistence is satisfied.
No notification is backdated to a window start; measured inference and transport
latency is not included in this simulation. For validation failure #3 (onset June 5 at
10:00), p95/p97/p99 with three hits and one-window bridging first notified at
09:54:52, 09:56:52, and 09:57:52 respectively. Their alarm-clear times were all
10:00:52, so the alerts remained active just after onset.

Bridging did not make the p97 alert trigger earlier. With bridging disabled, the
candidate support and notification times were still 09:45:02 and 09:56:52, but
the alert cleared at 09:59:52, eight seconds before failure onset. Allowing one
normal window moved its clear time to 10:00:52, which made it overlap the
failure. Thus the apparent early-detection improvement is sustained alarm
duration, not earlier anomaly evidence or a faster trigger.

Each percentile also generated a separate notification on June 6 around 19:54
while failure #3 was still documented, so this one failure maps to multiple
alarms.

For test failure #4 (onset July 15 at 14:30), p95/p97 notified at 14:26:55 and
p99 at 14:27:55. The 5-minute cooldown did not prevent repeated notifications
during this one documented failure: the three-hit/one-bridge policies produced
three matched alarm events at p95/p97 and six at p99. Those are repeated alerts
within one failure, not separate failure detections.

The July 8 validation burst is outside documented failure periods. At p95/p97,
the largest candidate alarm ran from support at 17:34:31 to clear at 19:23:21;
p99 split it into two alerts, clearing at 18:20:21 and 19:23:21. Further alerts
occurred around 21:00–21:47 and 22:15–22:30. Other concentrated false-alarm
days included June 23–24 in validation (74/69 events at p95, 44/40 at p97) and
August 21 in test (16/15/14 events at p95/p97/p99).

The evaluator now saves both split timelines. Regression tests also verify
that persistence cannot accumulate across a recording gap, bridging is bounded
by its configured normal-window limit, and cooldown may suppress a separate
failure notification. A five-minute cooldown is therefore a suppression rule,
not event merging or protection against alarm fragmentation.

### Isolation Forest baseline and comparison

Run `poetry run python scripts/evaluate_isolation_forest.py --run-name
mixed_scaling` to fit Isolation Forest on the same 15 mixed-scaled features and
chronological splits. The fit excluded 10,940 documented-failure rows, leaving
873,459 normal training rows. Row-level anomaly scores were averaged over the
same 60-row windows (stride 6) used by the LSTM, and window timestamps were
checked for exact alignment. The p95/p97/p99 thresholds were calibrated from
failure-free validation windows only. The validation-only policy rule was to
maximize point recall while keeping false alarms at or below five events per
24 hours and detecting validation failure #3.

That rule selected p99 (threshold 0.603086), one-hit persistence, one-window
bridging, and a five-minute cooldown for Isolation Forest. On validation it
had 1.00 point recall and 3.19 false alarm events per 24 hours; event recall
was 1.00, but event F1 was only 0.059 because many separate alarms were false.
The LSTM provisional policy remains p99, one hit, one-window bridging, and no
cooldown; its validation point recall is 0.67% (not 60%). The `1.00` validation
recall belongs to Isolation Forest, not to an LSTM five-minute-cooldown run.

Those independently selected policies use different cooldowns (LSTM 0 minutes,
Isolation Forest 5 minutes), so they are not a controlled policy comparison.
Both models use the same window-level label definition, shared alarm evaluator,
and aligned validation/test window timestamps. For a direct comparison, the
following table fixes both to p99, one-hit persistence, one-window bridging,
and five-minute cooldown. Each model's score threshold is its own p99 of
failure-free validation scores; test results remain report-only.

| Model / split | Cooldown | False alarms/day | Point precision | Point recall | Point F1 | Event recall | Event F1 | Failure # delay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LSTM validation | 5 min | 1.96 | 0.033 | 0.0067 | 0.011 | 1.00 | 0.092 | -4.13 min |
| Isolation Forest validation | 5 min | 3.19 | 0.810 | 1.00 | 0.895 | 1.00 | 0.059 | -2.13 min |
| LSTM test (report only) | 5 min | 9.01 | 0.069 | 0.659 | 0.124 | 1.00 | 0.033 | -4.08 min |
| Isolation Forest test (report only) | 5 min | 0.45 | 0.255 | 0.697 | 0.373 | 1.00 | 0.250 | +5.92 min |

With the matched five-minute cooldown, LSTM validation recall is still 0.67%;
cooldown does not change it because the matching policy's validation failure
alarm is not suppressed. The two models therefore use comparable definitions
and timestamps, and their large validation-recall difference is present in
the saved policy grid rather than caused by comparing different cooldowns.

The test period contains only one documented failure. Isolation Forest met the
validation budget, but its test detection was later than the failure onset;
the test results do not alter its selected policy. The comparison and full
policy grids are saved as `lstm_isolation_forest_comparison.csv` and
`lstm_isolation_forest_matched_policy_comparison.csv` and
`isolation_forest_alarm_policy_comparison.csv` under
`results/metrics/mixed_scaling/`. Isolation Forest fit and scoring wall times
are recorded in `models/isolation_forest_mixed_scaling/experiment_metadata.json`;
they are hardware-specific and not directly comparable to an LSTM timing
benchmark.

### Isolation Forest event and sensor audit

Reproduce the event audit with:

```bash
poetry run python scripts/audit_isolation_forest_events.py --run-name mixed_scaling
```

It audits every selected alarm matched to a documented failure and the outside-
report events ranked by anomalous-window count or peak score. For each event, it
maps overlapping score windows to unique raw sensor rows, compares raw sensor
profiles with normal training data, measures state occupancy and transitions,
checks sampling continuity, and makes a one-feature-at-a-time score perturbation.
The perturbation replaces a continuous feature with its normal-training median
or a state feature with its normal-training mode in model-input space. A score
reduction is model sensitivity to that replacement, not a causal attribution;
the replacement may also create a sensor combination that never occurred.

Outputs are written under `results/metrics/mixed_scaling/` as validation/test
event audits and sensor profiles, and under
`results/figures/isolation_forest_mixed_scaling_event_audit/` as raw sensor,
state, score, threshold, and alert timelines. The figures break both raw traces
and score traces at their respective recording-gap limits.

For validation failure #3, the first anomalous score window began at 09:48:02
on June 5, while the first emitted notification was at 09:57:52. The documented
failure began at 10:00, so the notification was 2 minutes 8 seconds early; the
earlier score-window start is not itself an alarm. The first alarm burst had
1,798 anomalous windows. Its raw profile included median TP2 8.28 (normal
training median -0.012), DV_pressure 2.204 (-0.022), H1 -0.008 (8.81), and oil
temperature 75.7 (58.95). Resetting DV_pressure to its normal-training model
reference reduced mean row score by 0.0308 in the sampled rows. All three
failure-matched notifications ended at recording discontinuities without an
observed normal clear.

For test failure #4, the first anomalous score window began at 14:26:05, before
the 14:30 documented onset, but the first notification was not emitted until
14:35:55 (5 minutes 55 seconds after onset). The first event's raw profile had
median TP2 10.21, H1 -0.004, oil temperature 86.88, and motor current 5.95;
resetting oil temperature reduced mean row score by 0.0227. These describe
associated readings, not causes. Three notifications matched this one failure.
The second event had no observed clear: its next score window began 13.23
minutes after the last anomalous window.

The July 8 validation burst ran from anomalous-window start 17:43:31 to
18:22:21 (30 windows). TP2 had median 3.904, and Towers changed state about
60.5 times per hour. This burst had no raw sampling gap over 10 seconds, so the
selected anomalous readings are not explained by an in-burst recording dropout.
Another notable validation event ran June 8 from 11:48 to 13:06, before a
documented maintenance note at 16:00. It is outside the failure interval, but
the timing means it should not automatically be treated as a benign false
alarm.

The largest selected test burst was July 22, 06:40–13:07 (379 anomalous
windows). Its largest raw sampling gap was 27 seconds. Relative to normal
training, the event had higher DV_eletric on-fraction (0.781 vs 0.134) and much
lower MPG (0.017 vs 0.861), Oil_level (0.024 vs 0.988), and Caudal_impulses
(0.024 vs 0.899) on-fractions. Several state signals changed about 101 times
per hour. Resetting Caudal_impulses, Oil_level, and MPG to their normal modes
reduced mean row score by 0.0456, 0.0428, and 0.0389 respectively. This is a
distinct operating-state signature worth contextual review, not proof of an
equipment failure. The July 31 burst also had a state shift and no raw sampling
gap over 10 seconds, but its alarm clear was unobserved after a 239.75-minute
gap in score starts.

The gap audit distinguishes continuity *within* anomalous raw rows from the
score-stream gap after an event. No selected event had a raw sampling gap over
60 seconds inside its anomalous-window row union, but several alarms ended
where score recording stopped. For example, the three validation failure #3
notifications were followed by score-start gaps of 237.95, 63.27, and 1299.32
minutes; their clear times are unknown, not confirmed recoveries. Alarm policy
handling resets persistence at these recording gaps, and the saved figures
show the score-stream breaks.

“Outside-report” means only that an alarm did not overlap a documented failure
interval. MetroPT-3 has incomplete event labels, so these alarms may represent
unreported anomalies, mode changes, maintenance, or artifacts. Review raw
context before calling them false alarms. All test-period observations here
remain report-only and were not used to select the model or policy.

### Frozen experiment record

The historical `mixed_scaling` model artifacts remain frozen. The dashboard and
historical report continue to use them; opening the dashboard does not train
models or select thresholds. The separate causal weighted-loss ablation is
versioned under `models/lstm_autoencoder_causal_weighted_v1/` and
`results/metrics/lstm_weighted_causal_v1/`.

| Item | LSTM Autoencoder | Isolation Forest |
|---|---|---|
| Preprocessing | 15 features; seven continuous features standardized on normal training rows, eight state features preserved | Same mixed-scaling data |
| Temporal scoring | 60-row windows, stride 6, 60-second source-gap limit | Mean row score over the same 60-row windows, stride 6 |
| Model settings | Hidden 64, latent 16, one layer, dropout 0; Adam, learning rate 0.001, batch 64, seed 42; best epoch 9, stopped at 17 | 200 trees, automatic contamination and max-sample settings, seed 42; fit on 873,459 normal training rows |
| Frozen threshold | Normal-validation p99: 0.235773 | Normal-validation p99: 0.603086 |
| Alarm policy | One hit, bridge one normal window, cooldown 0 min | One hit, bridge one normal window, cooldown 5 min |
| Validation result | 1.96 outside-failure alarm events/day; point recall 0.67%; event recall 1.00 | 3.19 outside-failure alarm events/day; point recall 1.00; point F1 0.895; event recall 1.00 |
| Held-out test (report only) | 9.38 outside-failure alarm events/day; point recall 0.659; point F1 0.119; event recall 1.00 | 0.45 outside-failure alarm events/day; point recall 0.697; point F1 0.373; event recall 1.00 |

Validation selected the policies under the provisional limit of five
outside-failure alarm events per 24 hours while requiring detection of
validation failure #3. Test observations did not select either threshold or
policy. The test period contains only one documented failure; test event recall
of 1.00 means only that this one labeled event was detected. The LSTM and
Isolation Forest first-notification delays on failure #4 were -4.08 and +5.92
minutes respectively; their test event F1 values were 0.031 and 0.250.
Configurations, thresholds, selected policy grids, and model comparison
outputs remain under `models/` and `results/metrics/mixed_scaling/`.

### Reproducible artifacts and verification

The repository distinguishes source code from large or licensed/authorized
artifacts:

- `ARTIFACT_MANIFEST.json` lists key raw, processed, model and metric artifacts
  with versions, sizes, SHA-256 checksums and retrieval instructions.
- `scripts/download_metropt3.py` downloads the official UCI archive and accepts
  the raw CSV only if it matches the manifest checksum.
- `scripts/verify_artifacts.py` reports missing or modified required artifacts
  and never silently substitutes a replacement.
- `EXPERIMENT_REGISTRY.json`, `METRIC_DATA_DICTIONARY.md`, and
  `FINAL_RESULTS_VERIFIED.csv` provide the final experiment and metric
  provenance.
- `examples/metropt3_offline_inference_demo.csv` is a synthetic demonstration
  file, clearly separate from the real MetroPT-3 dataset.

Run:

```bash
poetry run python scripts/verify_artifacts.py
poetry run python scripts/verify_inference_consistency.py
```

Missing model or result artifacts will produce a direct error with the required
path. The consistency script also requires the exact raw MetroPT-3 test split.

### Streamlit dashboard

Start the dashboard with:

```bash
poetry run streamlit run app/streamlit_app.py
```

The **Historical Replay** page replays saved validation/test scores and frozen
mixed-scaling policies. It retains the historical summary metrics, raw sensor
and anomaly-score timelines, notification/clear/gap status, event profiles,
and matched-cooldown comparisons. Raw plots use the local
`data/raw/MetroPT3(AirCompressor).csv`; missing inputs are reported in the app.

The **New Data Inference** page accepts a raw CSV up to 200 MiB and 2,000,000
rows. It must include `timestamp` and all 15 required features:
`TP2`, `TP3`, `H1`, `DV_pressure`, `Reservoirs`, `Oil_temperature`,
`Motor_current`, `COMP`, `DV_eletric`, `Towers`, `MPG`, `LPS`,
`Pressure_switch`, `Oil_level`, and `Caudal_impulses`. Timestamps are parsed
and sorted; duplicate timestamps are combined by averaging continuous sensors
and taking the last binary state. Leading missing values are rejected, and
forward-fill never crosses a recording gap. The eight state sensors
(`COMP`, `DV_eletric`, `Towers`, `MPG`, `LPS`, `Pressure_switch`, `Oil_level`,
`Caudal_impulses`) must contain only 0/1 values.

Inference uses the saved causal-v1 preprocessing settings, training-only
scaler parameters, frozen causal Isolation Forest, Temporal Isolation Forest,
original LSTM, or experimental weighted LSTM, and their validation-calibrated
thresholds. No uploaded data are used to refit a scaler, model, or threshold.
Isolation Forest scoring is constrained to one CPU worker to avoid
oversubscribing local machines; this changes execution parallelism, not the
fitted model or its score definition.
The application provides anomaly scores, alarm candidates, coverage and input
validation diagnostics, sensor context (and LSTM reconstruction contributions
where available), and CSV/JSON/Markdown downloads. Alarm times are **simulated**
at the persistence-confirming window's data-availability timestamp; compute,
transport, and actuator latency are not measured. Uploaded data are unlabeled:
alarms are not confirmed failures, and no performance metrics are inferred for
an upload.

The **Overview**, **Event Investigation**, **Model Comparison**, and
**Methodology & Limitations** pages expose the frozen registry, saved
experimental results, event details, and evaluation boundaries. Test-period
results are retrospective/exploratory because the period was previously
inspected; unmatched alarms are not confirmed false alarms. The dashboard is
an offline analysis/inference tool, not a live equipment connection or
deployment validation.

```bash
# Start TensorBoard 
poetry run tensorboard --logdir results/tensorboard --bind_all
# then open http://localhost:6006

# Launch the offline dashboard (historical replay and new-data inference)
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
│   ├── features/                 # gap-aware sequence generation
│   ├── models/                   # Isolation Forest and LSTM autoencoder
│   ├── evaluation/               # metrics, thresholds, event/alarm policies
│   ├── inference/                # frozen registry, causal inference and exports
│   └── visualization/            # EDA and understanding plots
├── app/
│   ├── streamlit_app.py
│   ├── dashboard_data.py
│   └── inference_views.py
├── results/
│   ├── figures/
│   │   ├── data_understanding/
│   │   └── eda/
│   ├── metrics/
│   └── predictions/
└── tests/
```
