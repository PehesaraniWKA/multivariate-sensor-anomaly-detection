#!/usr/bin/env python3
"""Verify frozen inference against the saved causal test evaluation."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from inference.pipeline import run_inference
from inference.registry import load_inference_model, load_inference_registry


MODEL_SAVED_FILES = {
    "causal_isolation_forest_v1": (
        "isolation_forest_test_scores.csv",
        "isolation_forest_test_alarm_events.csv",
        "anomaly_score",
    ),
    "causal_temporal_isolation_forest_v1": (
        "temporal_isolation_forest_test_scores.csv",
        "temporal_isolation_forest_test_alarm_events.csv",
        "anomaly_score",
    ),
    "causal_lstm_v1": (
        "lstm_test_scores.csv",
        "lstm_test_alarm_events.csv",
        "reconstruction_error",
    ),
    "causal_weighted_lstm_v1": (
        "../lstm_weighted_causal_v1/weighted_lstm_test_scores.csv",
        "../lstm_weighted_causal_v1/weighted_lstm_test_alarm_events.csv",
        "reconstruction_error",
    ),
}
EVENT_COLUMNS = (
    "event_id",
    "start_time",
    "first_alert_time",
    "notification_time",
    "end_time",
    "alarm_clear_time",
    "alarm_clear_observed",
    "notification_issued",
)


def _saved_events_for_model(
    path: Path,
    model_id: str,
    threshold: float,
) -> pd.DataFrame:
    events = pd.read_csv(path)
    if "threshold" in events.columns:
        selected = np.isclose(
            pd.to_numeric(events["threshold"], errors="coerce"),
            threshold,
            rtol=0.0,
            atol=1e-10,
        )
        for column, value in (
            ("normal_validation_percentile", 99.0),
            ("min_anomalous_windows", 1),
            ("bridge_normal_windows", 1),
            ("cooldown_minutes", 5.0),
        ):
            if column in events.columns:
                selected &= np.isclose(
                    pd.to_numeric(events[column], errors="coerce"),
                    value,
                    rtol=0.0,
                    atol=1e-10,
                )
        events = events.loc[selected].copy()
    for column in EVENT_COLUMNS:
        if column in events and column.endswith("_time"):
            events[column] = pd.to_datetime(events[column], errors="raise")
    if not set(EVENT_COLUMNS).issubset(events.columns):
        raise ValueError(f"Saved event file has an incompatible schema: {path}")
    return events.sort_values("event_id").reset_index(drop=True)


def _event_tables_match(actual: pd.DataFrame, expected: pd.DataFrame) -> bool:
    left = actual.loc[:, EVENT_COLUMNS].sort_values("event_id").reset_index(drop=True)
    right = expected.loc[:, EVENT_COLUMNS].sort_values("event_id").reset_index(drop=True)
    if len(left) != len(right):
        return False
    for column in EVENT_COLUMNS:
        if column.endswith("_time"):
            if not pd.to_datetime(left[column]).equals(pd.to_datetime(right[column])):
                return False
        elif not left[column].equals(right[column]):
            return False
    return True


def verify_consistency(
    repo_root: str | Path = ROOT,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    causal_metrics = root / "results" / "metrics" / "causal_v1"
    preprocessing = json.loads(
        (causal_metrics / "causal_preprocessing_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    raw_path = Path(preprocessing["dataset_source"])
    if not raw_path.is_absolute():
        raw_path = (root / raw_path).resolve()
    if not raw_path.is_file():
        raise FileNotFoundError(
            "The original raw MetroPT-3 file is required for consistency "
            f"verification: {raw_path}"
        )
    feature_schema = list(
        preprocessing["scaling"]["scaled_features"]
        + preprocessing["scaling"]["unscaled_state_features"]
    )
    test_start = pd.Timestamp(preprocessing["split_boundaries"]["raw_test_start"])
    raw = pd.read_csv(
        raw_path,
        usecols=["timestamp", *feature_schema],
        parse_dates=["timestamp"],
    )
    raw = raw.loc[raw["timestamp"] >= test_start].reset_index(drop=True)
    if raw.empty:
        raise ValueError(f"No raw observations found at or after {test_start}.")

    reference_processed = pd.read_csv(
        root / "data" / "processed_causal_v1" / "test.csv",
        parse_dates=["timestamp"],
    )
    registry = load_inference_registry(root)
    report: dict[str, Any] = {
        "status": "verified",
        "raw_segment": {
            "file": str(raw_path.relative_to(root)),
            "observations": len(raw),
            "start": raw["timestamp"].min().isoformat(),
            "end": raw["timestamp"].max().isoformat(),
        },
        "models": {},
        "tolerance": {
            "score_rtol": 1e-6,
            "score_atol": 1e-6,
            "preprocessed_feature_atol": 1e-12,
        },
    }

    for model_id, spec in registry.items():
        score_relative, event_relative, score_column = MODEL_SAVED_FILES[model_id]
        result = run_inference(
            raw,
            spec,
            load_inference_model(spec),
            source_filename="original raw MetroPT-3 test split",
        )
        processed_timestamps_match = result.processed_data["timestamp"].equals(
            reference_processed["timestamp"]
        )
        feature_max_delta = float(
            np.max(
                np.abs(
                    result.processed_data.loc[:, spec.raw_feature_schema].to_numpy(
                        dtype=float
                    )
                    - reference_processed.loc[:, spec.raw_feature_schema].to_numpy(
                        dtype=float
                    )
                )
            )
        )
        features_match = (
            processed_timestamps_match
            and len(result.processed_data) == len(reference_processed)
            and feature_max_delta <= 1e-12
        )

        score_path = (causal_metrics / score_relative).resolve()
        saved_scores = pd.read_csv(
            score_path,
            parse_dates=["window_start", "window_end"],
        )
        timestamps_match = result.scores[
            ["window_start", "window_end"]
        ].equals(saved_scores[["window_start", "window_end"]])
        score_delta = float(
            np.max(
                np.abs(
                    result.scores[score_column].to_numpy(dtype=float)
                    - saved_scores[score_column].to_numpy(dtype=float)
                )
            )
        )
        decisions_match = np.array_equal(
            result.scores["threshold_exceeded"].to_numpy(dtype=bool),
            saved_scores[score_column].to_numpy(dtype=float) >= spec.threshold,
        )

        event_path = (causal_metrics / event_relative).resolve()
        saved_events = _saved_events_for_model(
            event_path,
            model_id,
            spec.threshold,
        )
        events_match = _event_tables_match(result.events, saved_events)
        checks = {
            "feature_order_match": (
                list(result.processed_data.loc[:, spec.raw_feature_schema].columns)
                == list(spec.raw_feature_schema)
            ),
            "preprocessed_values_match": features_match,
            "eligible_window_count_match": (
                len(result.scores) == len(saved_scores)
            ),
            "window_timestamps_match": timestamps_match,
            "scores_within_tolerance": bool(
                np.allclose(
                    result.scores[score_column].to_numpy(dtype=float),
                    saved_scores[score_column].to_numpy(dtype=float),
                    rtol=1e-6,
                    atol=1e-6,
                )
            ),
            "threshold_decisions_match": decisions_match,
            "alarm_events_match": events_match,
        }
        report["models"][model_id] = {
            **checks,
            "eligible_windows": len(result.scores),
            "saved_windows": len(saved_scores),
            "max_preprocessed_feature_abs_delta": feature_max_delta,
            "max_score_abs_delta": score_delta,
            "notification_count": result.metadata["notification_count"],
            "saved_notification_count": int(
                saved_events["notification_issued"].fillna(False).sum()
            ),
            "inference_seconds": result.metadata["inference_seconds"],
        }
        if not all(checks.values()):
            report["status"] = "failed"
            raise AssertionError(
                f"Inference consistency failed for {model_id}: {checks}"
            )

    output_dir = root / "results" / "metrics" / "inference_validation_v1"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "inference_consistency_report.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    report = verify_consistency()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
