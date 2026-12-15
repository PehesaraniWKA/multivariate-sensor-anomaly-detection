# System architecture

```mermaid
flowchart TD
    A["MetroPT-3 raw CSV"] --> B["Validate and inspect timestamps and sensor values"]
    B --> C["EDA: distributions, correlations, timeline and sensor statistics"]
    B --> D["Chronological train / validation / test split"]
    D --> E["Segment-aware preprocessing<br/>10-second resampling; do not interpolate across long gaps"]
    E --> F{"Prepared data splits"}
    F --> G["Normal training rows and windows"]
    F --> H["Validation rows and windows"]
    F --> I["Held-out test rows and windows"]

    G --> J["Isolation Forest<br/>fit on normal training rows"]
    G --> K["LSTM Autoencoder<br/>fit on normal 60-row windows"]
    H --> L["Validation scores<br/>IF: mean row score per 60-row window<br/>LSTM: reconstruction error per window"]
    I --> M["Test scores<br/>same model-specific window scoring"]
    J --> L
    J --> M
    K --> L
    K --> M

    L --> N["Per-model p99 threshold<br/>from normal-validation scores"]
    N --> O["Validation-only alarm-policy selection<br/>persistence, bridging, cooldown and gap rules"]
    H --> O
    O --> P["Freeze model, threshold and alarm policy"]
    P --> Q["Held-out test evaluation<br/>report-only; no selection or tuning"]
    M --> Q

    O --> R["Validation point, alarm-event and failure-event metrics"]
    Q --> S["Test point, alarm-event and failure-event metrics"]
    R --> T["Event audit<br/>compare detections with failure intervals and raw sensor context"]
    S --> T
    T --> U["Offline Streamlit dashboard"]
    R --> U
    S --> U
    A --> U
```

## Evaluation boundaries

- The dataset is split chronologically. Resampling and window generation respect
  recording gaps so synthetic continuity is not introduced across long gaps.
- Isolation Forest is the classical baseline; it is fitted on normal training
  rows and its row scores are averaged within 60-row windows. The LSTM
  Autoencoder is the sequence-based method; it is fitted on normal training
  windows and uses reconstruction error. Both use stride 6 for comparison.
- Each model's score threshold is the 99th percentile of its normal-validation
  scores. Alarm policy selection uses validation only, including a provisional
  limit of five outside-failure alarm events per 24 hours and detection of
  validation failure #3.
- The frozen policies currently have different cooldowns. A separate
  matched-cooldown comparison is available; do not treat the selected-policy
  table alone as a perfectly controlled cooldown comparison.
- Test metrics are report-only. The test period contains only one documented
  failure, and the reference failure intervals are incomplete; an event outside
  those intervals is not necessarily a confirmed false alarm.
- The dashboard is an offline historical replay. It reads saved scores,
  evaluation outputs, and local raw sensor data; it does not retrain models or
  connect to equipment.
