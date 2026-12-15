# Milestone 2 demo recording guide

**Target runtime: 5 minutes 45 seconds.** This is a recording outline, not a
recorded video. Submit the finished video separately and keep the final runtime
under six minutes.

## Before recording

- Start the dashboard from the repository root with
  `poetry run streamlit run app/streamlit_app.py`.
- Confirm the local MetroPT-3 CSV and saved `mixed_scaling` model/evaluation
  outputs are available.
- Open the dashboard and the README sections for preprocessing, EDA and the
  frozen experiment comparison. Avoid showing terminals containing personal
  paths or unrelated windows.
- Keep the architecture diagram handy at `docs/system_architecture.md`.

## Timed run of show

| Time | Show | Talking points |
|---|---|---|
| 0:00–0:25 | Title / project objective | “This project evaluates whether multivariate compressor sensor data can produce useful failure warnings. The demo is an offline replay of saved results.” |
| 0:25–1:05 | Dataset and preprocessing summary | Show the MetroPT-3 summary: 1,516,948 observations, 15 sensor features, chronological train/validation/test splits, segment-aware 10-second resampling, and training-only scaling. Explain that documented failure rows remain in their time split but are excluded from normal training where configured. |
| 1:05–1:45 | EDA figures | Show the timeline, top sensor time series, distributions and correlation matrix. Point out that the EDA describes operating data and is not itself a failure classifier. |
| 1:45–2:30 | Architecture diagram | Trace the normal-only training paths for Isolation Forest and LSTM Autoencoder, per-model p99 calibration on normal validation scores, validation-only alarm-policy selection, and report-only test evaluation. |
| 2:30–3:55 | Streamlit dashboard | Show the score timeline and threshold, sensor timeline, alarm table, and selected-event sensor profile. Select a documented failure and one outside-report alarm; describe the latter as an investigation candidate, not a confirmed false alarm. |
| 3:55–4:45 | Event findings | Show the failure #4 alarm timing and explain how persistence, bridging, cooldown and recording gaps affect notifications. Mention that only one documented failure occurs in the held-out test period. |
| 4:45–5:25 | Model comparison | Contrast the frozen validation results: LSTM point recall 0.00669 and Isolation Forest point recall 1.00; Isolation Forest validation point F1 is 0.895. Note the selected cooldowns differ (0 versus 5 minutes), and use the matched-cooldown view for a controlled policy comparison. |
| 5:25–5:45 | Limitations / close | “Test results were not used to select policies. Incomplete failure labels mean events outside documented intervals are not confirmed negatives. The dashboard is a historical prototype, not a live monitoring deployment.” |

## Recording check

- Stop before 6:00; leave a small margin for transitions.
- Keep test metrics explicitly report-only.
- Do not describe the 100% test event recall as broad evidence: it represents
  one documented test failure.
- Submit the recorded video through the course's required submission channel;
  no video file is currently included in this repository.
