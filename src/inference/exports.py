"""Portable download payloads for one offline inference result."""

from __future__ import annotations

import json
from typing import NamedTuple

import pandas as pd

from .pipeline import InferenceResult


class DownloadPayload(NamedTuple):
    filename: str
    mime: str
    data: str


def build_inference_summary(result: InferenceResult) -> str:
    """Create a factual Markdown summary without fault or accuracy claims."""
    metadata = result.metadata
    issued = (
        result.events["notification_issued"].fillna(False).astype(bool)
        if "notification_issued" in result.events
        else pd.Series(dtype=bool)
    )
    return "\n".join([
        "# Offline inference summary",
        "",
        f"- Input file: `{metadata['uploaded_file']}`",
        f"- Model: {metadata['model_display_name']} (`{metadata['model_version']}`)",
        f"- Raw observations: {metadata['input_observations']:,}",
        f"- Raw period: {metadata['raw_period_start']} to {metadata['raw_period_end']}",
        f"- Eligible windows: {metadata['eligible_windows']:,}",
        f"- Window coverage: {metadata['inference_coverage']:.2%}",
        f"- Threshold: {metadata['threshold']:.8f} "
        f"({metadata['threshold_source']})",
        f"- Notifications: {int(issued.sum())}",
        f"- Preprocessing: {metadata['preprocessing_mode']}",
        f"- Execution time (UTC): {metadata['execution_time_utc']}",
        "",
        "Notifications indicate model/policy anomalies, not confirmed equipment failures. "
        "No ground-truth labels were used during inference.",
        "",
        metadata["notification_timing_note"],
        "",
        metadata["test_period_warning"],
    ])


def build_download_payloads(result: InferenceResult) -> dict[str, DownloadPayload]:
    """Serialize scores, alarms, optional sensor diagnostics, and provenance."""
    payloads = {
        "scores": DownloadPayload(
            "anomaly_scores.csv",
            "text/csv",
            result.scores.to_csv(index=False),
        ),
        "events": DownloadPayload(
            "alarm_events.csv",
            "text/csv",
            result.events.to_csv(index=False),
        ),
        "metadata": DownloadPayload(
            "inference_metadata.json",
            "application/json",
            json.dumps(result.metadata, indent=2, default=str),
        ),
        "summary": DownloadPayload(
            "inference_summary.md",
            "text/markdown",
            build_inference_summary(result),
        ),
    }
    if not result.sensor_contributions.empty:
        payloads["sensor_contributions"] = DownloadPayload(
            "sensor_contributions.csv",
            "text/csv",
            result.sensor_contributions.to_csv(index=False),
        )
    return payloads
