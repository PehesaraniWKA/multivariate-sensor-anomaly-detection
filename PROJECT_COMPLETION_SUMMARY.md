# Project Completion Summary

## Outcome

The MSc project now provides a complete source implementation covering causal
preprocessing, three frozen causal models plus one bounded weighted-LSTM
ablation, offline evaluation artifacts, alarm-policy simulation, explainability
outputs, historical replay, and offline CSV inference through Streamlit.

The implementation is feature-complete for the requested final audit scope.
It is not a claim of industrial validation or generalization.

## Implemented surfaces

- Gap-aware causal preprocessing and frozen training scalers.
- Isolation Forest, Temporal Isolation Forest and LSTM causal inference.
- Shared alarm-generation implementation in `src/evaluation/alarm_policy.py`.
- Frozen registry, upload validation, exports and dashboard navigation.
- Artifact manifest/checker and official raw-data retrieval script.
- Synthetic demonstration CSV and reproduction instructions.
- Final metric, experiment, data-dictionary and reproducibility documents.

## Verified evidence

- Complete automated suite: **101 passed**.
- Post-refactor alarm/inference focused suite: **26 passed**.
- Python compilation and `git diff --check`: passed.
- `poetry check`: passed after lock refresh.
- Artifact verifier: passed for all currently listed required artifacts.
- Clean isolated Poetry main-environment installation: passed in a short
  Windows path; core imports and artifact verification passed.
- Four-model raw test-split consistency: every model matched saved window
  count, timestamps, threshold decisions and alarm events. Maximum feature
  delta was `3.55e-15`; score maxima were `5.55e-17`, `5.55e-17`,
  `4.47e-8`, and `2.82e-8`.

## Scientific interpretation

Test findings remain retrospective/exploratory. Saved causal test metrics
should not be presented as independent holdout performance. Labels cover
few documented failures, unmatched alarms are not confirmed false alarms,
and notification lead times exclude real computation, network and actuator
latency.

## Remaining blockers

- Git-ignored raw/model/result artifacts still require an authorized local
  checkout or documented regeneration. The raw dataset can be acquired through
  the public UCI script, but the external download test timed out and was not
  marked successful.
- The test period was previously inspected, so it cannot support an
  independent holdout claim.
- The warning horizon is an operational assumption requiring domain validation.
- The weighted LSTM did not improve the principal saved test metrics.

No external artifact was published.
