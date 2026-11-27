#!/usr/bin/env python3
"""Audit selected Isolation Forest alarms against raw sensor observations."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.experiment_paths import resolve_experiment_paths
from data.loader import load_config
from data.understanding import DOCUMENTED_FAILURE_REPORTS
from models.isolation_forest import IsolationForestBaseline


def _failure_mask(
    timestamps: pd.Series,
    failure_windows: list[dict[str, str]],
) -> np.ndarray:
    values = pd.to_datetime(timestamps).to_numpy(dtype="datetime64[ns]")
    mask = np.zeros(len(values), dtype=bool)
    for failure in failure_windows:
        start = np.datetime64(pd.Timestamp(failure["start"]), "ns")
        end = np.datetime64(pd.Timestamp(failure["end"]), "ns")
        mask |= (values >= start) & (values <= end)
    return mask


def _select_audit_events(events: pd.DataFrame, *, top_n: int) -> pd.DataFrame:
    if top_n < 1:
        raise ValueError("top_n must be at least one.")
    if events.empty:
        raise ValueError("No notified alarm events are available to audit.")

    notified = events.loc[events["notification_issued"].astype(bool)].copy()
    notified["audit_selection_reason"] = ""
    notified["audit_role"] = np.where(
        notified["matched_failure_id"].notna(),
        "documented_failure",
        "outside_failure_burst",
    )
    selected: dict[int, set[str]] = {}

    for _, row in notified.loc[notified["matched_failure_id"].notna()].iterrows():
        selected.setdefault(int(row["event_id"]), set()).add(
            "matched_documented_failure"
        )

    false_alarms = notified.loc[notified["false_alarm"].astype(bool)]
    rankings = (
        (
            "largest_anomaly_window_count",
            false_alarms.sort_values(
                ["anomalous_windows", "max_score"],
                ascending=[False, False],
                kind="stable",
            ),
        ),
        (
            "highest_peak_score",
            false_alarms.sort_values(
                ["max_score", "anomalous_windows"],
                ascending=[False, False],
                kind="stable",
            ),
        ),
    )
    for reason, ranked in rankings:
        for event_id in ranked.head(top_n)["event_id"]:
            selected.setdefault(int(event_id), set()).add(reason)

    focus = notified.loc[notified["event_id"].isin(selected)].copy()
    focus["audit_selection_reason"] = focus["event_id"].map(
        lambda event_id: ";".join(sorted(selected[int(event_id)]))
    )
    return focus.sort_values(
        ["start_time", "event_id"],
        kind="stable",
    ).reset_index(drop=True)


def _score_windows_for_event(
    scores: pd.DataFrame,
    event: pd.Series,
    *,
    threshold: float,
) -> pd.DataFrame:
    starts = pd.to_datetime(scores["window_start"])
    event_start = pd.Timestamp(event["start_time"])
    event_end = pd.Timestamp(event["end_time"])
    windows = scores.loc[
        (starts >= event_start)
        & (starts <= event_end)
        & (scores["anomaly_score"] >= threshold)
    ].copy()
    if len(windows) != int(event["anomalous_windows"]):
        raise RuntimeError(
            f"Event {event['event_id']} lists {event['anomalous_windows']} "
            f"anomalous windows but {len(windows)} score rows matched."
        )
    return windows


def _row_indices_covered_by_windows(
    timestamps: pd.Series,
    windows: pd.DataFrame,
) -> np.ndarray:
    time_values = pd.to_datetime(timestamps).to_numpy(dtype="datetime64[ns]")
    if len(time_values) == 0:
        raise ValueError("Cannot map windows to an empty sensor timeline.")
    if not pd.Series(time_values).is_monotonic_increasing:
        raise ValueError("Sensor timeline must be sorted before window mapping.")

    ranges: list[tuple[int, int]] = []
    for window in windows.itertuples(index=False):
        start = np.datetime64(pd.Timestamp(window.window_start), "ns")
        end = np.datetime64(pd.Timestamp(window.window_end), "ns")
        left = int(np.searchsorted(time_values, start, side="left"))
        right = int(np.searchsorted(time_values, end, side="right"))
        if right > left:
            ranges.append((left, right))
    if not ranges:
        raise ValueError("No sensor observations overlap the selected score windows.")

    ranges.sort()
    merged: list[list[int]] = []
    for left, right in ranges:
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    return np.concatenate(
        [np.arange(left, right, dtype=np.int64) for left, right in merged]
    )


def _transition_rate_per_hour(
    timestamps: pd.Series,
    values: pd.Series,
    *,
    max_gap_seconds: float,
) -> float:
    time_deltas = pd.to_datetime(timestamps).diff().dt.total_seconds().to_numpy()
    value_array = values.to_numpy()
    valid = (
        np.isfinite(time_deltas)
        & (time_deltas > 0)
        & (time_deltas <= max_gap_seconds)
    )
    valid_seconds = float(time_deltas[valid].sum())
    if valid_seconds == 0:
        return 0.0
    transitions = int(np.count_nonzero(
        (value_array[1:] != value_array[:-1]) & valid[1:]
    ))
    return float(transitions * 3600.0 / valid_seconds)


def _values_with_gap_breaks(
    values: np.ndarray,
    timestamps: pd.Series,
    *,
    max_gap_seconds: float,
) -> np.ndarray:
    plotted = np.asarray(values, dtype=float).copy()
    gaps = pd.to_datetime(timestamps).diff().dt.total_seconds().to_numpy()
    gap_indices = np.flatnonzero(gaps[1:] > max_gap_seconds) + 1
    plotted[gap_indices] = np.nan
    return plotted


def _failure_id_key(value: object) -> str:
    text = str(value)
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


def _feature_reference_values(
    normal_training: pd.DataFrame,
    *,
    feature_columns: list[str],
    state_features: list[str],
) -> dict[str, float]:
    references: dict[str, float] = {}
    for feature in feature_columns:
        values = normal_training[feature]
        if feature in state_features:
            modes = values.mode(dropna=True)
            if modes.empty:
                raise ValueError(f"No normal-training mode is available for {feature}.")
            references[feature] = float(modes.iloc[0])
        else:
            references[feature] = float(values.median())
    return references


def _normal_sensor_statistics(
    normal_training: pd.DataFrame,
    *,
    feature_columns: list[str],
    state_features: list[str],
    max_gap_seconds: float,
) -> dict[str, dict[str, float]]:
    statistics: dict[str, dict[str, float]] = {}
    for feature in feature_columns:
        values = normal_training[feature].to_numpy(dtype=float)
        q25, median, q75 = np.quantile(values, [0.25, 0.50, 0.75])
        sensor_stats = {
            "q25": float(q25),
            "median": float(median),
            "q75": float(q75),
        }
        if feature in state_features:
            sensor_stats["on_fraction"] = float(np.mean(values > 0))
            sensor_stats["transitions_per_hour"] = _transition_rate_per_hour(
                normal_training["timestamp"],
                normal_training[feature],
                max_gap_seconds=max_gap_seconds,
            )
        statistics[feature] = sensor_stats
    return statistics


def _sensor_profile_rows(
    *,
    split_name: str,
    event: pd.Series,
    raw_event: pd.DataFrame,
    processed_event: pd.DataFrame,
    model: IsolationForestBaseline,
    feature_columns: list[str],
    state_features: list[str],
    normal_sensor_statistics: dict[str, dict[str, float]],
    model_references: dict[str, float],
    max_gap_seconds: float,
    max_perturbation_rows: int,
    seed: int,
) -> list[dict[str, object]]:
    sample_count = min(len(processed_event), max_perturbation_rows)
    rng = np.random.default_rng(seed)
    if len(processed_event) > sample_count:
        sample_indices = np.sort(
            rng.choice(len(processed_event), sample_count, replace=False)
        )
        perturbation_sample = processed_event.iloc[sample_indices][feature_columns]
    else:
        perturbation_sample = processed_event[feature_columns]

    original_scores = model.anomaly_score(perturbation_sample)
    perturbation_effects: dict[str, tuple[float, float, float]] = {}
    for feature in feature_columns:
        perturbed = perturbation_sample.copy()
        perturbed.loc[:, feature] = model_references[feature]
        score_reduction = original_scores - model.anomaly_score(perturbed)
        perturbation_effects[feature] = (
            float(np.mean(score_reduction)),
            float(np.median(score_reduction)),
            float(np.mean(score_reduction > 0)),
        )

    rows: list[dict[str, object]] = []
    timestamps = raw_event["timestamp"]
    for feature in feature_columns:
        event_values = raw_event[feature].to_numpy(dtype=float)
        normal_stats = normal_sensor_statistics[feature]
        event_q25, event_median, event_q75 = np.quantile(
            event_values,
            [0.25, 0.50, 0.75],
        )
        iqr = normal_stats["q75"] - normal_stats["q25"]
        effect = perturbation_effects[feature]
        row: dict[str, object] = {
            "split": split_name,
            "event_id": int(event["event_id"]),
            "audit_role": event["audit_role"],
            "matched_failure_id": event["matched_failure_id"],
            "sensor": feature,
            "sensor_kind": "state" if feature in state_features else "continuous",
            "normal_training_median": normal_stats["median"],
            "normal_training_q25": normal_stats["q25"],
            "normal_training_q75": normal_stats["q75"],
            "event_median": float(event_median),
            "event_q25": float(event_q25),
            "event_q75": float(event_q75),
            "event_median_shift_iqr": (
                float((event_median - normal_stats["median"]) / iqr)
                if iqr > 0
                else None
            ),
            "model_space_reset_value": model_references[feature],
            "mean_row_score_reduction_after_reset": effect[0],
            "median_row_score_reduction_after_reset": effect[1],
            "fraction_sample_rows_score_reduced": effect[2],
            "perturbation_sample_rows": sample_count,
            "event_raw_rows": len(raw_event),
        }
        if feature in state_features:
            row["normal_training_on_fraction"] = normal_stats["on_fraction"]
            row["event_on_fraction"] = float(np.mean(event_values > 0))
            row["normal_training_transitions_per_hour"] = (
                normal_stats["transitions_per_hour"]
            )
            row["event_transitions_per_hour"] = _transition_rate_per_hour(
                timestamps,
                raw_event[feature],
                max_gap_seconds=max_gap_seconds,
            )
        else:
            row["normal_training_on_fraction"] = None
            row["event_on_fraction"] = None
            row["normal_training_transitions_per_hour"] = None
            row["event_transitions_per_hour"] = None
        rows.append(row)
    return rows


def _event_audit_row(
    *,
    split_name: str,
    event: pd.Series,
    score_windows: pd.DataFrame,
    all_scores: pd.DataFrame,
    raw_event: pd.DataFrame,
    processed_event: pd.DataFrame,
    threshold: float,
) -> dict[str, object]:
    time_gaps = (
        pd.to_datetime(raw_event["timestamp"]).diff().dt.total_seconds().dropna()
    )
    gaps_over_60 = time_gaps > 60.0
    first_window = score_windows["window_start"].min()
    last_window = score_windows["window_end"].max()
    last_anomalous_start = pd.to_datetime(score_windows["window_start"]).max()
    later_scores = all_scores.loc[
        pd.to_datetime(all_scores["window_start"]) > last_anomalous_start
    ]
    next_score_start = (
        pd.Timestamp(later_scores.iloc[0]["window_start"])
        if not later_scores.empty
        else None
    )
    next_score_gap_minutes = (
        float((next_score_start - last_anomalous_start).total_seconds() / 60.0)
        if next_score_start is not None
        else None
    )
    return {
        "split": split_name,
        "event_id": int(event["event_id"]),
        "audit_role": event["audit_role"],
        "audit_selection_reason": event["audit_selection_reason"],
        "matched_failure_id": event["matched_failure_id"],
        "false_alarm": bool(event["false_alarm"]),
        "first_anomalous_window_start": first_window,
        "first_alert_time": event["first_alert_time"],
        "last_anomalous_window_end": last_window,
        "next_score_window_start": next_score_start,
        "next_score_start_gap_minutes": next_score_gap_minutes,
        "recording_gap_break_after_alarm": (
            next_score_gap_minutes is not None
            and next_score_gap_minutes * 60.0
            > float(event["recording_gap_break_seconds"])
        ),
        "alarm_clear_time": event["alarm_clear_time"],
        "alarm_clear_observed": bool(event["alarm_clear_observed"]),
        "anomalous_windows": int(event["anomalous_windows"]),
        "alarm_duration_minutes": float(event["alarm_duration_minutes"]),
        "threshold": threshold,
        "max_window_score": float(score_windows["anomaly_score"].max()),
        "mean_window_score": float(score_windows["anomaly_score"].mean()),
        "raw_sensor_rows_in_anomalous_windows": len(raw_event),
        "processed_rows_in_anomalous_windows": len(processed_event),
        "raw_rows_with_gaps_over_60_seconds": int(gaps_over_60.sum()),
        "maximum_raw_sampling_gap_seconds": (
            float(time_gaps.max()) if not time_gaps.empty else None
        ),
        "raw_sensor_start": raw_event["timestamp"].min(),
        "raw_sensor_end": raw_event["timestamp"].max(),
    }


def _plot_case(
    *,
    title: str,
    output_path: Path,
    raw: pd.DataFrame,
    scores: pd.DataFrame,
    alarm_events: pd.DataFrame,
    normal_sensor_statistics: dict[str, dict[str, float]],
    continuous_features: list[str],
    state_features: list[str],
    threshold: float,
    max_gap_seconds: float,
    max_start_gap_seconds: float,
    failure_window: dict[str, str] | None = None,
) -> None:
    if failure_window is not None:
        start = pd.Timestamp(failure_window["start"]) - timedelta(minutes=15)
        end = pd.Timestamp(failure_window["end"]) + timedelta(minutes=15)
    else:
        start = pd.to_datetime(alarm_events["start_time"]).min() - timedelta(
            minutes=15
        )
        end = pd.to_datetime(alarm_events["alarm_clear_time"]).max() + timedelta(
            minutes=15
        )
    raw_case = raw.loc[raw["timestamp"].between(start, end)]
    scores_case = scores.loc[
        pd.to_datetime(scores["window_start"]).between(start, end)
    ]
    if raw_case.empty or scores_case.empty:
        raise ValueError(f"No raw sensor or score data found for plot: {title}")

    figure, axes = plt.subplots(
        3,
        1,
        figsize=(15, 10),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 2.2, 1.3]},
    )
    axes[0].plot(
        pd.to_datetime(scores_case["window_start"]),
        _values_with_gap_breaks(
            scores_case["anomaly_score"].to_numpy(dtype=float),
            scores_case["window_start"],
            max_gap_seconds=max_start_gap_seconds,
        ),
        color="black",
        linewidth=0.8,
    )
    axes[0].axhline(threshold, color="red", linestyle="--", label="p99 threshold")
    axes[0].set_ylabel("Window\nanomaly score")
    axes[0].legend(loc="upper right")

    for feature in continuous_features:
        sensor_stats = normal_sensor_statistics[feature]
        median = sensor_stats["median"]
        iqr = sensor_stats["q75"] - sensor_stats["q25"]
        if iqr > 0:
            axes[1].plot(
                raw_case["timestamp"],
                _values_with_gap_breaks(
                    (raw_case[feature].to_numpy(dtype=float) - median) / iqr,
                    raw_case["timestamp"],
                    max_gap_seconds=max_gap_seconds,
                ),
                linewidth=0.7,
                label=feature,
            )
    axes[1].axhline(0, color="black", linewidth=0.5, alpha=0.4)
    axes[1].set_ylabel("Continuous sensor\nshift (training IQR)")
    axes[1].legend(loc="upper left", ncol=2, fontsize=8)

    offsets = np.arange(len(state_features), dtype=float) * 1.25
    for offset, feature in zip(offsets, state_features):
        axes[2].step(
            raw_case["timestamp"],
            _values_with_gap_breaks(
                raw_case[feature].to_numpy(dtype=float),
                raw_case["timestamp"],
                max_gap_seconds=max_gap_seconds,
            ) + offset,
            where="post",
            linewidth=0.7,
            label=feature,
        )
    axes[2].set_yticks(offsets + 0.5)
    axes[2].set_yticklabels(state_features)
    axes[2].set_ylabel("State sensors")
    axes[2].set_xlabel("Timestamp")

    if failure_window is not None:
        failure_start = pd.Timestamp(failure_window["start"])
        failure_end = pd.Timestamp(failure_window["end"])
        for axis in axes:
            axis.axvspan(
                failure_start,
                failure_end,
                color="red",
                alpha=0.08,
                label="documented failure",
            )
    for _, event in alarm_events.iterrows():
        alert = pd.Timestamp(event["first_alert_time"])
        axes[0].axvline(alert, color="tab:green", linewidth=0.8, alpha=0.8)
        for axis in axes[1:]:
            axis.axvline(alert, color="tab:green", linewidth=0.7, alpha=0.6)

    axes[0].set_title(title)
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    figure.autofmt_xdate()
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Audit the validation-selected Isolation Forest alarm events against "
            "raw sensor traces and feature perturbations."
        )
    )
    parser.add_argument("--run-name", default="mixed_scaling")
    parser.add_argument("--top-events", type=int, default=3)
    parser.add_argument("--max-perturbation-rows", type=int, default=1000)
    args = parser.parse_args()
    if args.max_perturbation_rows < 1:
        raise ValueError("max-perturbation-rows must be at least one.")

    root = REPO_ROOT
    config = load_config(root / "configs" / "config.yaml")
    paths = resolve_experiment_paths(
        root,
        args.run_name,
        baseline_processed_dir=config.get("data", {}).get(
            "processed_dir",
            "data/processed",
        ),
    )
    preprocessing = json.loads(
        (paths.metrics_dir / "preprocessing_summary.json").read_text(
            encoding="utf-8"
        )
    )
    metadata = json.loads(
        (
            root
            / "models"
            / f"isolation_forest_{args.run_name}"
            / "experiment_metadata.json"
        ).read_text(encoding="utf-8")
    )
    feature_columns = list(metadata["feature_columns"])
    if feature_columns != list(preprocessing["selected_numeric_features"]):
        raise ValueError("Model and preprocessing feature lists do not match.")
    policy = metadata["selected_policy"]
    threshold = float(policy["threshold"])
    max_gap_seconds = float(metadata["max_gap_seconds"])
    max_start_gap_seconds = float(metadata["stride"]) * max_gap_seconds

    raw_path = (
        root
        / config["data"]["raw_dir"]
        / config["data"]["dataset_filename"]
    )
    print(f"Loading original sensor observations from {raw_path}", flush=True)
    raw = pd.read_csv(
        raw_path,
        usecols=["timestamp", *feature_columns],
        parse_dates=["timestamp"],
        dtype={feature: np.float32 for feature in feature_columns},
    )
    if not raw["timestamp"].is_monotonic_increasing:
        raise ValueError("Raw sensor timestamps must be chronological.")
    if raw[feature_columns].isna().any().any():
        raise ValueError("Raw sensor values contain missing values.")

    raw_timestamps = raw["timestamp"]
    train_start = pd.Timestamp(preprocessing["split_timestamps"]["train_start"])
    train_end = pd.Timestamp(preprocessing["split_timestamps"]["train_end"])
    in_train_period = raw_timestamps.between(train_start, train_end).to_numpy()
    normal_raw_mask = in_train_period & ~_failure_mask(
        raw_timestamps,
        DOCUMENTED_FAILURE_REPORTS,
    )
    raw_normal_training = raw.loc[normal_raw_mask].reset_index(drop=True)
    if raw_normal_training.empty:
        raise ValueError("No normal raw training observations are available.")

    state_features = list(
        preprocessing["preprocessing"]["unscaled_state_features"]
    )
    continuous_features = [
        feature for feature in feature_columns if feature not in state_features
    ]
    model = IsolationForestBaseline.load(
        root / "models" / f"isolation_forest_{args.run_name}"
    )
    if model.feature_names_ != feature_columns:
        raise ValueError("Saved model feature order differs from metadata.")

    processed_train = pd.read_csv(
        paths.processed_dir / "train.csv",
        parse_dates=["timestamp"],
    )
    processed_train_mask = ~_failure_mask(
        processed_train["timestamp"],
        DOCUMENTED_FAILURE_REPORTS,
    )
    processed_normal_training = processed_train.loc[processed_train_mask]
    model_references = _feature_reference_values(
        processed_normal_training,
        feature_columns=feature_columns,
        state_features=state_features,
    )
    normal_sensor_statistics = _normal_sensor_statistics(
        raw_normal_training,
        feature_columns=feature_columns,
        state_features=state_features,
        max_gap_seconds=max_gap_seconds,
    )

    metrics_dir = paths.metrics_dir
    figures_dir = root / "results" / "figures" / (
        f"isolation_forest_{args.run_name}_event_audit"
    )
    audit_paths: list[Path] = []
    profile_paths: list[Path] = []
    for split_name in ("validation", "test"):
        print(f"Auditing {split_name} alarms...", flush=True)
        scores = pd.read_csv(
            metrics_dir / f"isolation_forest_{split_name}_scores.csv",
            parse_dates=["window_start", "window_end"],
        )
        events = pd.read_csv(
            metrics_dir / f"isolation_forest_{split_name}_alarm_events.csv",
            parse_dates=[
                "start_time",
                "first_alert_time",
                "end_time",
                "alarm_clear_time",
            ],
        )
        policy_mask = (
            events["normal_validation_percentile"].eq(
                float(metadata["selected_policy"]["normal_validation_percentile"])
            )
            & events["min_anomalous_windows"].eq(
                int(metadata["selected_policy"]["min_anomalous_windows"])
            )
            & events["bridge_normal_windows"].eq(
                int(metadata["selected_policy"]["bridge_normal_windows"])
            )
            & events["cooldown_minutes"].eq(
                float(metadata["selected_policy"]["cooldown_minutes"])
            )
        )
        focus_events = _select_audit_events(
            events.loc[policy_mask],
            top_n=args.top_events,
        )
        split_data = pd.read_csv(
            paths.processed_dir / f"{split_name}.csv",
            parse_dates=["timestamp"],
        )
        if not split_data["timestamp"].is_monotonic_increasing:
            raise ValueError(f"{split_name} processed timestamps are not sorted.")

        audit_rows: list[dict[str, object]] = []
        profile_rows: list[dict[str, object]] = []
        for _, event in focus_events.iterrows():
            windows = _score_windows_for_event(
                scores,
                event,
                threshold=threshold,
            )
            raw_indices = _row_indices_covered_by_windows(
                raw_timestamps,
                windows,
            )
            processed_indices = _row_indices_covered_by_windows(
                split_data["timestamp"],
                windows,
            )
            raw_event = raw.iloc[raw_indices][["timestamp", *feature_columns]]
            processed_event = split_data.iloc[processed_indices][feature_columns]
            audit_rows.append(_event_audit_row(
                split_name=split_name,
                event=event,
                score_windows=windows,
                all_scores=scores,
                raw_event=raw_event,
                processed_event=processed_event,
                threshold=threshold,
            ))
            profile_rows.extend(_sensor_profile_rows(
                split_name=split_name,
                event=event,
                raw_event=raw_event,
                processed_event=processed_event,
                model=model,
                feature_columns=feature_columns,
                state_features=state_features,
                normal_sensor_statistics=normal_sensor_statistics,
                model_references=model_references,
                max_gap_seconds=max_gap_seconds,
                max_perturbation_rows=args.max_perturbation_rows,
                seed=42 + int(event["event_id"]),
            ))

        audit_path = metrics_dir / f"isolation_forest_{split_name}_event_audit.csv"
        profile_path = (
            metrics_dir / f"isolation_forest_{split_name}_sensor_profiles.csv"
        )
        audit_frame = pd.DataFrame(audit_rows)
        profile_frame = pd.DataFrame(profile_rows)
        audit_frame.to_csv(audit_path, index=False)
        profile_frame.to_csv(profile_path, index=False)
        audit_paths.append(audit_path)
        profile_paths.append(profile_path)

        failures = focus_events.loc[focus_events["matched_failure_id"].notna()]
        for failure_id, failure_events in failures.groupby("matched_failure_id"):
            failure_key = _failure_id_key(failure_id)
            failure = next(
                item for item in DOCUMENTED_FAILURE_REPORTS
                if item["id"] == failure_key
            )
            _plot_case(
                title=(
                    f"{split_name.title()} documented failure #{failure_key}: "
                    "raw sensor context and Isolation Forest scores"
                ),
                output_path=figures_dir / f"{split_name}_failure_{failure_key}.png",
                raw=raw,
                scores=scores,
                alarm_events=failure_events,
                normal_sensor_statistics=normal_sensor_statistics,
                continuous_features=continuous_features,
                state_features=state_features,
                threshold=threshold,
                max_gap_seconds=max_gap_seconds,
                max_start_gap_seconds=max_start_gap_seconds,
                failure_window=failure,
            )
        false_alarms = focus_events.loc[focus_events["false_alarm"].astype(bool)]
        for _, event in false_alarms.iterrows():
            safe_reason = re.sub(
                r"[^A-Za-z0-9_-]+",
                "_",
                str(event["audit_selection_reason"]),
            ).strip("_")
            _plot_case(
                title=(
                    f"{split_name.title()} false alarm event {int(event['event_id'])}: "
                    f"{event['anomalous_windows']} anomalous windows"
                ),
                output_path=(
                    figures_dir
                    / f"{split_name}_false_alarm_{int(event['event_id']):03}_{safe_reason}.png"
                ),
                raw=raw,
                scores=scores,
                alarm_events=event.to_frame().T,
                normal_sensor_statistics=normal_sensor_statistics,
                continuous_features=continuous_features,
                state_features=state_features,
                threshold=threshold,
                max_gap_seconds=max_gap_seconds,
                max_start_gap_seconds=max_start_gap_seconds,
            )

        display_columns = [
            "event_id",
            "audit_role",
            "audit_selection_reason",
            "matched_failure_id",
            "first_alert_time",
            "end_time",
            "anomalous_windows",
            "max_score",
        ]
        print(focus_events[display_columns].to_string(index=False))

    print("\nSaved event audits:")
    for path in audit_paths + profile_paths:
        print(path)
    print(f"Saved sensor timeline figures: {figures_dir}")
    print(
        "Feature resets replace one sensor with its normal-training median/mode. "
        "These score changes are diagnostic perturbations, not causal explanations."
    )


if __name__ == "__main__":
    main()
