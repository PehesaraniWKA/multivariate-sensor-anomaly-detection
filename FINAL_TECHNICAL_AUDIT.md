# Final Technical Audit

**Audit date:** 2026-12-16

## 1. Executive conclusion

The implementation is internally consistent and suitable for MSc submission
inspection. It contains real executed experiments, preserved saved artifacts,
matching inference consistency and a tested offline dashboard. Credible claims
must remain constrained by sparse labels, the inspected test period and
simulated notification timing.

## 2. Files created or modified

Primary final additions:

- `ARTIFACT_MANIFEST.json` and `scripts/verify_artifacts.py`
- `scripts/download_metropt3.py`
- `EXPERIMENT_REGISTRY.json`
- `FINAL_RESULTS_VERIFIED.csv`
- `METRIC_DATA_DICTIONARY.md`
- `REPRODUCIBILITY_CHECKLIST.md`
- `DEMONSTRATION_GUIDE.md`
- `PROJECT_COMPLETION_SUMMARY.md`
- `examples/metropt3_offline_inference_demo.csv`
- Shared alarm implementation in `src/evaluation/alarm_policy.py`
- Offline registry/inference/export modules under `src/inference/`
- Dashboard view module under `app/inference_views.py`
- Dashboard/AppTest coverage under `tests/test_inference_dashboard.py`

Existing historical artifacts were not retrained or replaced.

## 3. Artifact availability

The final manifest records key raw, processed, model and metric files with
sizes and SHA-256 checksums. The official MetroPT-3 CSV checksum is
`db30ccb4ea402e3c8bf2c99db06e288d4f2a772f6928f9dbe26a920d69793e24`.

No external artifact upload was performed. The public CSV is not committed;
`scripts/download_metropt3.py` has documented official-UCI acquisition logic
and exact checksum verification. Git-ignored model and metric artifacts remain
explicitly local and are identified as blockers for a completely self-contained
fresh checkout.

An external download test was attempted and timed out, so successful external
network acquisition is not claimed. The existing raw CSV checksum is verified
against the manifest.

## 4. Alarm-policy refactor

Alarm clustering, persistence, bridging, recording-gap handling, cooldown,
notification timestamp assignment and effective alarm-state calculation now use
`build_alarm_events()` in `src/evaluation/alarm_policy.py`.

The evaluation script retains `_build_alarm_events = build_alarm_events` for
compatibility, while inference imports the reusable source module directly.
Twenty-six focused alarm-policy/inference tests passed after the refactor.

## 5. Actual consistency execution

The four-model consistency script was rerun after the refactor.

| Model | Windows | Saved windows | Feature max delta | Score max delta | Notifications |
|---|---:|---:|---:|---:|---:|
| Causal Isolation Forest | 57,414 | 57,414 | 3.55e-15 | 5.55e-17 | 19 |
| Causal Temporal Isolation Forest | 57,414 | 57,414 | 3.55e-15 | 5.55e-17 | 25 |
| Causal original LSTM | 57,414 | 57,414 | 3.55e-15 | 4.47e-8 | 271 |
| Causal weighted LSTM | 57,414 | 57,414 | 3.55e-15 | 2.82e-8 | 389 |

For every model: feature values, window timestamps, threshold decisions and
alarm-event tables matched. This establishes implementation consistency with
saved causal-v1 inference artifacts, not independent predictive validity.

## 6. Verified test metrics

`FINAL_RESULTS_VERIFIED.csv` is derived from persisted test score/comparison
tables. Test-period values remain retrospective/exploratory.

Key causal test rows:

- Isolation Forest: raw-threshold/alarm-policy window F1 0.385093, average
  precision 0.188419, event F1 0.272727, 16 unmatched alarms.
- Temporal Isolation Forest: window F1 0.044321, average precision 0.221380,
  event F1 0.148148, 23 unmatched alarms.
- Causal LSTM: window F1 0.055848, average precision 0.035216, event F1
  0.029091, 267 unmatched alarms.
- Weighted LSTM ablation: raw-threshold F1 0.054250, alarm-policy window F1
  0.047351, average precision 0.018522, event F1 0.020356, 385 unmatched alarms.

The weighted ablation did not improve the principal saved test metrics.
Unmatched alarms are not confirmed false alarms.

## 7. Scientific validity

Training and validation responsibilities remain separated. Test periods were
already inspected and did not independently select the final configuration.
The 99th-percentile reference threshold and matched policy parameters are
preserved. Window-level and event-level metrics are distinct. Notification
timestamps use window-end/data availability and persistence confirmation;
they are not backdated.

The results support an offline, exploratory anomaly-detection comparison.
They do not support claims of reliable real-world early warning, deployment
readiness or confirmed failure detection.

## 8. Final validation

- Complete pytest suite: **101 passed**.
- Post-refactor alarm/inference focused suite: **26 passed**.
- Deprecation-sensitive focused suite: previously passed.
- Python compileall: passed.
- `git diff --check`: passed.
- `poetry check`: passed after lock refresh.
- Artifact verification: **65 verified** after including the synthetic demo
  entry.
- Isolated Poetry main-environment installation: passed in `C:\tmp`.
- Core imports and artifact verification passed in the isolated environment.

The isolated environment's optional Jupyter/dev install failed in a long
Windows path but succeeded with `--only main` in a short path. This is an
environment/layout issue, not a project dependency-resolution failure.

## 9. Scientific limitations

- Sparse failure labels and incomplete outside-failure evidence.
- Only one documented test failure supports timing conclusions.
- Test metrics are retrospective/exploratory.
- Small, single-process or local timing measurements are not real-world latency.
- Missing peak-memory capture.
- Weighted-LSTM ablation is not recommended.
- Raw or model artifacts are Git-ignored and may not exist in a fresh checkout.

## 10. Remaining blockers

Implementation blockers:

- The external UCI download test timed out; it was not claimed successful.
- The fully offline development environment still needs local artifacts or
  successful public raw acquisition.
- The synthetic demo is not real equipment data.

Unavoidable scientific limitations:

- An untouched labeled holdout period is still required for independent
  generalization evidence.
- A domain review is required for the 30-minute warning horizon.
- Industrial deployment requires live latency, sensor reliability and label
  validation.

No external artifact was published.
