# Demonstration Guide

## Synthetic offline-inference demonstration

The repository includes
`examples/metropt3_offline_inference_demo.csv`. It is **synthetic**, not the
MetroPT-3 dataset and not evidence of real equipment behavior. It has 60
timestamped rows at 10-second cadence and all 15 required sensor columns.

Run:

```bash
poetry run streamlit run app/streamlit_app.py
```

If `poetry` is not on your PATH, use the installed Poetry executable or activate
the project virtual environment. In the app:

1. Select **New Data Inference**.
2. Select the causal Isolation Forest as the default demonstration model.
3. Upload `examples/metropt3_offline_inference_demo.csv`.
4. Select **Run offline inference**.
5. Inspect eligible-window coverage, the anomaly-score timeline, alarm
   candidates, notification timing and export buttons.

The synthetic file should produce one candidate window under the 60-row
window rule. The exact event count depends on the frozen threshold and is not
a claim of real anomaly or failure detection.

## Historical replay demonstration

Select **Historical Replay** to inspect the existing retrospective dashboard
without uploading data. This page does not alter or retrain the frozen
artifacts.

## Artifact setup

For the first fresh checkout:

```bash
python scripts/download_metropt3.py
python scripts/verify_artifacts.py
```

The download script obtains only the official public UCI archive URL and
verifies the exact raw CSV SHA-256 before accepting it. It does not publish or
mirror artifacts. If Git-ignored model/result artifacts are missing, use
`ARTIFACT_MANIFEST.json` to identify them and the documented project
regeneration instructions. Do not substitute unverified model weights or metric
files.

## Important interpretation

- Output alarms are model/policy anomalies, not confirmed failures.
- Notifications are simulated at a window's data-availability time.
- Compute, network and actuator latency are not included.
- Test-period metrics are retrospective/exploratory.
