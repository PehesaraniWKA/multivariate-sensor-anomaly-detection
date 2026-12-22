# Metric and Artifact Data Dictionary

## Outcome levels

- **Raw-threshold window metric:** a 60-observation window receives a positive
  label if it overlaps a documented failure. It is positive as a model decision
  only when one window's score meets the frozen p99 validation threshold.
- **Alarm-policy window metric:** raw threshold hits are grouped by persistence,
  normal-window bridging, recording gaps and cooldown. The active alarm interval
  is used for the window-level metric.
- **Event metric:** alarm clusters are compared with documented failure intervals
  using the saved event-matching implementation. Event recall, precision and F1
  are not point detections.
- **Average precision:** `sklearn.metrics.average_precision_score` over window
  scores and window failure-overlap labels. It is reported under the `pr_auc`
  column in saved tables for historical compatibility. It is not trapezoidal
  PR-AUC.
- **Unmatched alarm:** an alarm cluster not matching a documented failure
  interval. It is not a confirmed false alarm because the dataset label is
  incomplete.
- **Alarm-state occupancy:** fraction of eligible monitoring time spent in the
  effective alarm state.
- **Signed warning lead/delay:** notification time minus documented failure
  onset. Negative means before onset; positive means after onset. It uses
  simulated notification time, not measured real latency.

## Verified test-period columns

`FINAL_RESULTS_VERIFIED.csv` contains:

| Column | Meaning |
|---|---|
| `model` | Causal or weighted-ablation model |
| `evaluation_status` | Always `retrospective_exploratory` for test rows |
| `threshold_type` | Validation p99 threshold calibration |
| `threshold` | Frozen numerical model threshold |
| `eligible_windows` | Number of gap-valid test windows |
| `raw_threshold_*` | Independent score threshold metrics |
| `alarm_policy_*` | Persistence/bridging/cooldown window metrics |
| `average_precision` | sklearn average precision |
| `event_*` | Saved event-matching metrics |
| `unmatched_alarm_events` | Count of unmatched alarm clusters |
| `unmatched_alarm_events_per_observed_day` | Alarm burden normalized by full observed period |
| `failure4_signed_lead_or_delay_minutes` | Negative is an early warning |
| `training_seconds` | Saved model training execution time |
| `inference_seconds` | Saved model test-split inference time |
| `source_scores` | Persisted score file supporting the row |

## Sources of truth

- `results/metrics/causal_v1/causal_model_comparison.csv`
- `results/metrics/causal_v1/*_test_scores.csv`
- `results/metrics/causal_v1/causal_failure_event_analysis.csv`
- `results/metrics/lstm_weighted_causal_v1/lstm_weighted_ablation.csv`
- `results/metrics/lstm_weighted_causal_v1/weighted_lstm_test_scores.csv`
- `results/metrics/inference_validation_v1/inference_consistency_report.json`

The final CSV is a verification projection of these files. It does not replace
the detailed source tables.
