"""Streamlit views for the frozen offline causal-inference workflow."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from data.understanding import DOCUMENTED_FAILURE_REPORTS
from evaluation.metrics import compute_metrics
from inference.exports import build_download_payloads
from inference.pipeline import (
    InferenceResult,
    InferenceValidationError,
    MAX_UPLOAD_BYTES,
    read_uploaded_sensor_csv,
    run_inference,
)
from inference.registry import (
    InferenceModelSpec,
    ModelRegistryError,
    load_inference_model,
    load_inference_registry,
)


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"
CAUSAL_METRICS = METRICS / "causal_v1"
MAX_PLOT_POINTS = 50_000
CAUSAL_SCORE_FILES = {
    "causal_isolation_forest_v1": (
        "isolation_forest_test_scores.csv",
        "anomaly_score",
        "Isolation Forest",
    ),
    "causal_temporal_isolation_forest_v1": (
        "temporal_isolation_forest_test_scores.csv",
        "anomaly_score",
        "Temporal Isolation Forest",
    ),
    "causal_lstm_v1": (
        "lstm_test_scores.csv",
        "reconstruction_error",
        "LSTM Autoencoder",
    ),
}


@st.cache_resource(show_spinner=False)
def _cached_registry(root: str) -> dict[str, InferenceModelSpec]:
    return load_inference_registry(root)


@st.cache_resource(show_spinner=False)
def _cached_model(root: str, model_id: str):
    registry = _cached_registry(root)
    if model_id not in registry:
        raise ModelRegistryError(f"Unknown frozen model ID: {model_id}")
    return load_inference_model(registry[model_id])


@st.cache_data(show_spinner=False)
def _cached_json(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _cached_csv(path: str, **kwargs: Any) -> pd.DataFrame:
    return pd.read_csv(path, **kwargs)


def _role_label(role: str) -> str:
    return {
        "recommended_primary": "Recommended primary",
        "alternative": "Alternative",
        "experimental_ablation": "Experimental ablation only",
    }.get(role, role.replace("_", " ").title())


def _render_registry_cards(
    registry: dict[str, InferenceModelSpec],
    *,
    include_protocol: bool,
) -> None:
    for spec in registry.values():
        with st.container(border=True):
            heading = st.columns([3, 1])
            heading[0].markdown(f"**{spec.display_name}**")
            heading[1].caption(_role_label(spec.role))
            facts = st.columns(3)
            facts[0].caption(f"Version: `{spec.version}`")
            facts[1].caption(f"Training data: `{spec.training_dataset_version}`")
            facts[2].caption(f"Features: {len(spec.raw_feature_schema)} sensors")
            if include_protocol:
                st.markdown("**Evaluation protocol**")
                st.write(spec.evaluation_protocol)
            st.markdown("**Known limitations**")
            st.write(spec.known_limitations)


def _insert_plot_gaps(
    timestamps: pd.Series,
    values: pd.Series | np.ndarray,
    *,
    gap_seconds: float,
) -> tuple[list[pd.Timestamp], list[float]]:
    times = pd.to_datetime(timestamps).reset_index(drop=True)
    numeric = np.asarray(values, dtype=float)
    if len(times) > MAX_PLOT_POINTS:
        stride = int(math.ceil(len(times) / MAX_PLOT_POINTS))
        keep = np.unique(
            np.concatenate([
                np.arange(0, len(times), stride),
                np.array([len(times) - 1]),
            ])
        )
        times = times.iloc[keep].reset_index(drop=True)
        numeric = numeric[keep]

    plot_times: list[pd.Timestamp] = []
    plot_values: list[float] = []
    for index, (timestamp, value) in enumerate(zip(times, numeric)):
        if index:
            gap = (timestamp - times.iloc[index - 1]).total_seconds()
            if gap > gap_seconds:
                plot_times.append(timestamp)
                plot_values.append(float("nan"))
        plot_times.append(timestamp)
        plot_values.append(float(value))
    return plot_times, plot_values


def _score_figure(
    result: InferenceResult,
    spec: InferenceModelSpec,
) -> plt.Figure:
    score_column = (
        "reconstruction_error"
        if spec.model_type == "lstm_autoencoder"
        else "anomaly_score"
    )
    figure, axis = plt.subplots(figsize=(12, 4))
    scores = result.scores
    if scores.empty:
        axis.text(0.5, 0.5, "No complete gap-contiguous windows to score", ha="center")
        axis.set_axis_off()
        return figure

    x_values, y_values = _insert_plot_gaps(
        scores["window_end"],
        scores[score_column],
        gap_seconds=float(spec.alarm_policy["recording_gap_break_seconds"]),
    )
    axis.plot(x_values, y_values, linewidth=1.0, label="Window anomaly score")
    axis.axhline(
        spec.threshold,
        color="darkorange",
        linestyle="--",
        label=f"Frozen threshold ({spec.threshold:.5f})",
    )
    exceedances = scores.loc[scores["threshold_exceeded"]]
    axis.scatter(
        exceedances["window_end"],
        exceedances[score_column],
        color="crimson",
        s=12,
        label="Threshold exceedance",
        zorder=3,
    )
    issued = result.events.loc[
        result.events["notification_issued"].fillna(False)
    ] if "notification_issued" in result.events else pd.DataFrame()
    for index, event in issued.iterrows():
        event_end = pd.Timestamp(event["alarm_clear_time"])
        notification = pd.Timestamp(event["notification_time"])
        axis.axvspan(
            notification,
            event_end,
            color="firebrick",
            alpha=0.08,
            label="Alarm active" if index == issued.index[0] else None,
        )
        axis.axvline(
            notification,
            color="purple",
            linestyle=":",
            linewidth=1.1,
            label="Simulated notification" if index == issued.index[0] else None,
        )
    starts = pd.to_datetime(scores["window_start"])
    gap_indexes = np.flatnonzero(
        starts.diff().dt.total_seconds().to_numpy()
        > float(spec.alarm_policy["recording_gap_break_seconds"])
    )
    for index, gap_index in enumerate(gap_indexes):
        axis.axvline(
            starts.iloc[int(gap_index)],
            color="gray",
            alpha=0.45,
            linestyle="--",
            label="Recording gap" if index == 0 else None,
        )
    axis.set_title(f"{spec.display_name} · offline score and notification timeline")
    axis.set_xlabel("Data availability time (window end)")
    axis.set_ylabel("Model-specific anomaly score (unitless)")
    axis.grid(alpha=0.2)
    axis.legend(loc="upper left", ncol=2, fontsize="small")
    figure.autofmt_xdate()
    figure.tight_layout()
    return figure


def _raw_sensor_figure(
    result: InferenceResult,
    spec: InferenceModelSpec,
    feature: str,
    event: pd.Series | None,
) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(12, 3.5))
    raw = result.raw_data
    x_values, y_values = _insert_plot_gaps(
        raw["timestamp"],
        raw[feature],
        gap_seconds=spec.max_contiguous_gap_seconds,
    )
    if feature in spec.state_features:
        axis.step(x_values, y_values, where="post", linewidth=0.9)
        axis.set_yticks([0, 1])
        axis.set_ylabel("Binary state (0/1)")
    else:
        axis.plot(x_values, y_values, linewidth=0.9)
        axis.set_ylabel("Sensor reading (native dataset units)")
    if event is not None:
        axis.axvspan(
            pd.Timestamp(event["start_time"]),
            pd.Timestamp(event["end_time"]),
            color="orange",
            alpha=0.13,
            label="Candidate anomaly interval",
        )
        axis.axvline(
            pd.Timestamp(event["notification_time"]),
            color="purple",
            linestyle=":",
            label="Simulated notification",
        )
        axis.legend(loc="upper left")
    axis.set_title(f"{feature} · uploaded sensor observations")
    axis.set_xlabel("Timestamp")
    axis.grid(alpha=0.2)
    figure.autofmt_xdate()
    figure.tight_layout()
    return figure


def render_overview(registry: dict[str, InferenceModelSpec]) -> None:
    st.header("Offline monitoring overview")
    primary = next(
        spec for spec in registry.values() if spec.role == "recommended_primary"
    )
    try:
        comparison = _cached_csv(str(CAUSAL_METRICS / "causal_model_comparison.csv"))
        primary_result = comparison.loc[
            comparison["model"].eq("Isolation Forest")
            & comparison["split"].eq("test")
            & comparison["evaluation_scope"].eq("full_coverage")
        ].iloc[0]
    except (OSError, KeyError, IndexError, ValueError) as error:
        st.error(f"Could not load saved causal evaluation evidence: {error}")
        return

    st.success(
        f"Recommended primary · saved causal-v1 alarm F1 "
        f"{primary_result['window_f1']:.3f} · "
        f"{primary_result['unmatched_alarm_events_per_observed_day']:.3f} "
        "unmatched alarms per observed day"
    )
    st.caption(
        "Recommendation is based on limited, previously inspected offline "
        "evaluation. It does not establish industrial deployment readiness."
    )
    with st.container(border=True):
        st.markdown("#### Selected causal model")
        st.subheader(primary.display_name)
        columns = st.columns(3)
        columns[0].metric("Model version", primary.version)
        columns[1].metric("Validation threshold", f"{primary.threshold:.6f}")
        columns[2].metric("Input features", f"{len(primary.raw_feature_schema)} sensors")
        st.divider()
        st.markdown("#### Frozen alarm policy")
        policy_columns = st.columns(3)
        policy_columns[0].metric("Window", f"{primary.window_size} rows")
        policy_columns[1].metric("Stride", f"{primary.stride} rows")
        policy_columns[2].metric(
            "Persistence",
            f"{primary.alarm_policy['min_anomalous_windows']} window(s)",
        )
        policy_columns = st.columns(3)
        policy_columns[0].metric(
            "Gap bridge",
            f"{primary.alarm_policy['bridge_normal_windows']} window(s)",
        )
        policy_columns[1].metric(
            "Cooldown",
            f"{primary.alarm_policy['cooldown_minutes']:g} min",
        )
        policy_columns[2].metric(
            "Warning horizon",
            f"{primary.alarm_policy['warning_horizon_minutes']:g} min",
        )
    boundaries = _cached_json(
        str(CAUSAL_METRICS / "causal_preprocessing_metadata.json")
    )["split_boundaries"]
    st.markdown(
        f"**Causal training data:** {boundaries['train_start']} to "
        f"{boundaries['train_end']}  \n"
        f"**Validation:** {boundaries['validation_start']} to "
        f"{boundaries['validation_end']}  \n"
        f"**Previously inspected test period:** {boundaries['test_start']} to "
        f"{boundaries['test_end']}"
    )
    st.subheader("Available frozen models")
    _render_registry_cards(registry, include_protocol=False)
    st.info(
        "This application processes uploaded CSV files offline. It does not "
        "connect to compressor equipment, provide real-time monitoring, or "
        "confirm equipment failures."
    )


def _failure_overlap_labels(scores: pd.DataFrame) -> np.ndarray:
    starts = pd.to_datetime(scores["window_start"])
    ends = pd.to_datetime(scores["window_end"])
    labels = np.zeros(len(scores), dtype=int)
    for failure in DOCUMENTED_FAILURE_REPORTS:
        labels |= (
            (starts <= pd.Timestamp(failure["end"]))
            & (ends >= pd.Timestamp(failure["start"]))
        ).to_numpy(dtype=int)
    return labels


def _saved_causal_model_comparison(
    registry: dict[str, InferenceModelSpec],
) -> pd.DataFrame:
    summary = _cached_csv(str(CAUSAL_METRICS / "causal_model_comparison.csv"))
    test_rows = summary.loc[
        summary["split"].eq("test")
        & summary["evaluation_scope"].eq("full_coverage")
    ]
    rows: list[dict[str, Any]] = []
    for model_id, (filename, score_column, model_name) in CAUSAL_SCORE_FILES.items():
        spec = registry[model_id]
        score_path = CAUSAL_METRICS / filename
        scores = _cached_csv(
            str(score_path),
            parse_dates=["window_start", "window_end"],
        )
        labels = _failure_overlap_labels(scores)
        raw_predictions = (
            scores[score_column].to_numpy(dtype=float) >= spec.threshold
        ).astype(int)
        raw_metrics = compute_metrics(labels, raw_predictions)
        result_row = test_rows.loc[test_rows["model"].eq(model_name)].iloc[0]
        warning = _cached_csv(
            str(CAUSAL_METRICS / "causal_failure_event_analysis.csv")
        )
        warning = warning.loc[
            warning["preprocessing_mode"].eq("causal")
            & warning["model"].eq(model_name)
            & warning["split"].eq("test")
            & warning["failure_id"].notna()
        ]
        lead = (
            float(warning.iloc[0]["signed_warning_lead_or_detection_delay_minutes"])
            if not warning.empty
            else np.nan
        )
        rows.append({
            "Model": spec.display_name,
            "Raw-threshold window F1": raw_metrics["f1"],
            "Alarm-policy window F1": float(result_row["window_f1"]),
            "Average precision (PR-AUC)": float(result_row["pr_auc"]),
            "Event F1": float(result_row["event_f1"]),
            "Unmatched alarms / observed day": float(
                result_row["unmatched_alarm_events_per_observed_day"]
            ),
            "Failure #4 lead/delay (min)": lead,
            "Training seconds": float(result_row["training_seconds"]),
            "Test inference seconds": float(result_row["inference_seconds"]),
            "Window": f"{spec.window_size} / stride {spec.stride}",
            "Threshold": spec.threshold,
        })

    weighted_path = METRICS / "lstm_weighted_causal_v1" / "lstm_weighted_ablation.csv"
    weighted = _cached_csv(str(weighted_path))
    weighted_row = weighted.loc[
        weighted["model"].eq("training_error_weighted_causal_lstm")
    ].iloc[0]
    weighted_metadata = _cached_json(
        str(METRICS / "lstm_weighted_causal_v1" / "weighted_lstm_experiment_metadata.json")
    )
    rows.append({
        "Model": registry["causal_weighted_lstm_v1"].display_name,
        "Raw-threshold window F1": float(
            weighted_row["window_f1_at_raw_threshold"]
        ),
        "Alarm-policy window F1": float(
            weighted_row["window_f1_at_alarm_policy"]
        ),
        "Average precision (PR-AUC)": float(weighted_row["average_precision"]),
        "Event F1": float(weighted_row["event_f1"]),
        "Unmatched alarms / observed day": float(
            weighted_row["unmatched_alarm_events_per_observed_day"]
        ),
        "Failure #4 lead/delay (min)": float(
            weighted_row["failure_4_lead_or_delay_minutes"]
        ),
        "Training seconds": float(weighted_metadata["training"]["seconds"]),
        "Test inference seconds": float(
            weighted_metadata["inference_seconds"]["test"]
        ),
        "Window": "60 / stride 6",
        "Threshold": registry["causal_weighted_lstm_v1"].threshold,
    })
    return pd.DataFrame(rows)


def render_model_comparison(registry: dict[str, InferenceModelSpec]) -> None:
    st.header("Model comparison · saved offline experiments")
    st.warning(
        "All test metrics below are retrospective/exploratory because the test "
        "period was previously inspected. Each period contains one documented "
        "failure; unmatched alarms are not confirmed false alarms."
    )
    try:
        comparison = _saved_causal_model_comparison(registry)
    except (OSError, KeyError, IndexError, ValueError) as error:
        st.error(f"Could not assemble saved model comparison: {error}")
        return
    for _, row in comparison.iterrows():
        with st.container(border=True):
            st.markdown(f"**{row['Model']}**")
            score_columns = st.columns(4)
            for column, label in zip(
                score_columns,
                (
                    "Raw-threshold window F1",
                    "Alarm-policy window F1",
                    "Average precision (PR-AUC)",
                    "Event F1",
                ),
            ):
                value = pd.to_numeric(pd.Series([row[label]]), errors="coerce").iloc[0]
                column.metric(label, f"{value:.3f}" if pd.notna(value) else "N/A")
            operational_columns = st.columns(4)
            for column, source, label, digits, suffix in (
                (
                    operational_columns[0],
                    "Unmatched alarms / observed day",
                    "Unmatched alarms / observed day",
                    2,
                    "",
                ),
                (
                    operational_columns[1],
                    "Failure #4 lead/delay (min)",
                    "Failure #4 lead/delay",
                    2,
                    " min",
                ),
                (
                    operational_columns[2],
                    "Training seconds",
                    "Training time",
                    1,
                    " s",
                ),
                (
                    operational_columns[3],
                    "Test inference seconds",
                    "Inference time",
                    2,
                    " s",
                ),
            ):
                value = pd.to_numeric(pd.Series([row[source]]), errors="coerce").iloc[0]
                column.metric(
                    label,
                    f"{value:.{digits}f}{suffix}" if pd.notna(value) else "N/A",
                )
            st.caption(
                f"Window: {row['Window']} · Frozen threshold: "
                f"{float(row['Threshold']):.6f}"
            )
    st.caption(
        "Raw-threshold window F1 uses individual score decisions. Alarm-policy "
        "window F1 uses the matched persistence, bridging, cooldown, and gap rules. "
        "Average precision is sklearn average_precision_score; it is not "
        "trapezoidal PR-curve area."
    )

    st.subheader("Causal versus retrospective preprocessing")
    causal_vs_retrospective = _cached_csv(
        str(CAUSAL_METRICS / "causal_vs_retrospective_comparison.csv")
    )
    selected_columns = [
        "model",
        "evaluation_scope",
        "common_timestamp_count",
        "causal_window_f1",
        "retrospective_window_f1",
        "causal_pr_auc",
        "retrospective_pr_auc",
        "causal_event_f1",
        "retrospective_event_f1",
        "causal_unmatched_alarm_events_per_observed_day",
        "retrospective_unmatched_alarm_events_per_observed_day",
    ]
    available = [
        column for column in selected_columns
        if column in causal_vs_retrospective.columns
    ]
    test_comparison = causal_vs_retrospective.loc[
        causal_vs_retrospective["split"].eq("test")
    ]
    test_comparison = test_comparison[available].rename(columns={
        "model": "Model",
        "common_timestamp_count": "Common windows",
        "causal_window_f1": "Causal window F1",
        "retrospective_window_f1": "Retrospective window F1",
        "causal_pr_auc": "Causal average precision",
        "retrospective_pr_auc": "Retrospective average precision",
        "causal_event_f1": "Causal event F1",
        "retrospective_event_f1": "Retrospective event F1",
        "causal_unmatched_alarm_events_per_observed_day": "Causal alarms/day",
        "retrospective_unmatched_alarm_events_per_observed_day": "Retrospective alarms/day",
    })
    window_tab, event_tab = st.tabs(
        ["Window-level metrics", "Event metrics and alarm burden"]
    )
    with window_tab:
        window_columns = [
            "Model",
            "Common windows",
            "Causal window F1",
            "Retrospective window F1",
            "Causal average precision",
            "Retrospective average precision",
        ]
        st.dataframe(
            test_comparison[window_columns],
            hide_index=True,
            width="stretch",
            column_config={
                "Model": st.column_config.TextColumn(width="large"),
                "Common windows": st.column_config.NumberColumn(
                    width="small", format="%d"
                ),
                "Causal window F1": st.column_config.NumberColumn(
                    width="small", format="%.3f"
                ),
                "Retrospective window F1": st.column_config.NumberColumn(
                    width="small", format="%.3f"
                ),
                "Causal average precision": st.column_config.NumberColumn(
                    width="medium", format="%.3f"
                ),
                "Retrospective average precision": st.column_config.NumberColumn(
                    width="medium", format="%.3f"
                ),
            },
        )
    with event_tab:
        event_columns = [
            "Model",
            "Causal event F1",
            "Retrospective event F1",
            "Causal alarms/day",
            "Retrospective alarms/day",
        ]
        st.dataframe(
            test_comparison[event_columns],
            hide_index=True,
            width="stretch",
            column_config={
                "Model": st.column_config.TextColumn(width="large"),
                "Causal event F1": st.column_config.NumberColumn(
                    width="medium", format="%.3f"
                ),
                "Retrospective event F1": st.column_config.NumberColumn(
                    width="medium", format="%.3f"
                ),
                "Causal alarms/day": st.column_config.NumberColumn(
                    width="medium", format="%.3f"
                ),
                "Retrospective alarms/day": st.column_config.NumberColumn(
                    width="medium", format="%.3f"
                ),
            },
        )


def render_methodology(registry: dict[str, InferenceModelSpec]) -> None:
    st.header("Methodology and limitations")
    st.markdown(
        """
**Data and preprocessing.** Uploaded files must contain `timestamp` and all 15
MetroPT-3 sensor columns. Timestamps are ordered; duplicate timestamps are
aggregated by averaging continuous values and taking the last state value.
Values are resampled causally at the saved 10-second cadence: each grid value
uses only observations available at or before that timestamp. Carry-forward
does not cross 60-second recording gaps. Continuous sensors use the scaler
parameters fitted on eligible causal training rows; digital/state sensors
remain binary. Upload data never fit a scaler.

**Models and thresholds.** All model weights, feature schemas, temporal-feature
scalers, and thresholds are loaded from local frozen artifacts. Thresholds
were calibrated at the 99th percentile of eligible failure-free validation
scores. No model is retrained or recalibrated from an upload. The causal
Isolation Forest is the recommended primary candidate; the Temporal Isolation
Forest and original LSTM are alternatives; weighted LSTM is experimental only.

**Alarms and timing.** The policy uses 60-observation windows with stride 6,
one anomalous window to activate, one normal window bridged, and a five-minute
cooldown. Notifications are simulated at the data-availability time at the
end of the persistence-confirming window. They are never backdated. Compute,
transport, and actuator latency are not measured.

**Evaluation boundaries.** Failure intervals are used only in the separate
historical evaluation pages, not by upload inference. Failure matching is
limited by incomplete labels and one documented test failure. “Unmatched”
does not mean “confirmed false alarm”; an anomaly is not a confirmed
equipment failure. The inspected test period is exploratory, and the warning
horizon is an operational assumption requiring domain confirmation. This is
an offline monitoring demonstration, not real-time industrial monitoring or
deployment validation.
"""
    )
    st.subheader("Frozen registry configuration")
    _render_registry_cards(registry, include_protocol=True)


def _inference_result() -> InferenceResult | None:
    result = st.session_state.get("offline_inference_result")
    return result if isinstance(result, InferenceResult) else None


def _render_inference_event(
    result: InferenceResult,
    spec: InferenceModelSpec,
) -> None:
    if result.events.empty:
        st.info("No alarm candidate was generated for this uploaded file.")
        return
    event_options = list(result.events.index)

    def format_event(index: int) -> str:
        event = result.events.iloc[index]
        state = (
            "notification issued"
            if bool(event["notification_issued"])
            else "cooldown-suppressed candidate"
        )
        return (
            f"Event {int(event['event_id'])} · "
            f"{pd.Timestamp(event['notification_time']):%Y-%m-%d %H:%M:%S} · "
            f"{state}"
        )

    selected = st.selectbox(
        "Alarm candidate to investigate",
        options=event_options,
        format_func=format_event,
        key="offline_inference_event",
    )
    event = result.events.iloc[selected]
    activation_time = pd.Timestamp(event["first_alert_time"])
    notification_time = pd.Timestamp(event["notification_time"])
    clear_time = pd.Timestamp(event["alarm_clear_time"])
    metric_columns = st.columns(4)
    metric_columns[0].metric(
        "Alarm activation",
        activation_time.strftime("%H:%M:%S"),
    )
    metric_columns[1].metric(
        "Simulated notification",
        notification_time.strftime("%H:%M:%S"),
    )
    metric_columns[2].metric(
        "Alarm clear time",
        clear_time.strftime("%H:%M:%S"),
    )
    metric_columns[3].metric(
        "Alarm duration",
        f"{float(event['alarm_duration_minutes']):.1f} min",
    )
    st.caption(
        f"Full timestamps — activation: {activation_time:%Y-%m-%d %H:%M:%S} · "
        f"notification: {notification_time:%Y-%m-%d %H:%M:%S} · "
        f"clear: {clear_time:%Y-%m-%d %H:%M:%S}"
    )
    clear_status = (
        "Observed"
        if bool(event["alarm_clear_observed"])
        else "Not observed in uploaded period"
    )
    st.caption(
        f"Threshold: {spec.threshold:.6f} · maximum score: "
        f"{float(event['max_score']):.6f} · clear status: {clear_status}. "
        "This event is a model/policy anomaly, not a confirmed equipment failure."
    )

    sensor = st.selectbox(
        "Sensor context",
        options=list(spec.raw_feature_schema),
        key="offline_inference_sensor",
    )
    sensor_figure = _raw_sensor_figure(result, spec, sensor, event)
    st.pyplot(sensor_figure, width="stretch")
    plt.close(sensor_figure)

    if not result.sensor_contributions.empty:
        event_contributions = result.sensor_contributions.loc[
            result.sensor_contributions["window_end"].between(
                pd.Timestamp(event["start_time"]),
                pd.Timestamp(event["end_time"]),
            )
        ]
        if not event_contributions.empty:
            summary = (
                event_contributions.groupby("sensor", as_index=False)
                .agg(
                    mean_weighted_score_contribution=(
                        "weighted_score_contribution",
                        "mean",
                    ),
                    mean_relative_contribution=("relative_contribution", "mean"),
                )
                .sort_values("mean_weighted_score_contribution", ascending=False)
            )
            st.subheader("LSTM reconstruction-error contributions")
            summary = summary.rename(columns={
                "sensor": "Sensor",
                "mean_weighted_score_contribution": "Mean score contribution",
                "mean_relative_contribution": "Mean relative contribution",
            })
            st.dataframe(
                summary,
                hide_index=True,
                width="stretch",
                column_config={
                    "Sensor": st.column_config.TextColumn(width="medium"),
                    "Mean score contribution": st.column_config.NumberColumn(
                        width="large", format="%.6f"
                    ),
                    "Mean relative contribution": st.column_config.NumberColumn(
                        width="large", format="percent"
                    ),
                },
            )
            st.caption(
                "Contributions describe model reconstruction errors in model-input "
                "space. They are associations, not physical fault causes."
            )
    else:
        st.info(
            "This model does not provide per-sensor score contributions; raw "
            "sensor context is shown without assigning a cause."
        )


def render_new_data_inference(registry: dict[str, InferenceModelSpec]) -> None:
    st.header("New data inference")
    st.caption(
        "Upload a compatible raw MetroPT-3-style CSV for local, offline scoring. "
        "No user file or serialized model is sent to an external service."
    )
    st.info(
        "Anomaly notifications are not confirmed equipment failures. Uploaded "
        "data are unlabeled; no precision, recall, F1, or fault diagnosis is produced."
    )
    model_ids = list(registry)
    default_index = next(
        index for index, model_id in enumerate(model_ids)
        if registry[model_id].role == "recommended_primary"
    )
    with st.form("offline-inference-form", clear_on_submit=False):
        model_id = st.selectbox(
            "Frozen model",
            options=model_ids,
            index=default_index,
            format_func=lambda value: (
                f"{registry[value].display_name} · "
                f"{_role_label(registry[value].role)}"
            ),
        )
        upload = st.file_uploader(
            "Raw sensor CSV",
            type=["csv"],
            help=(
                "Must include timestamp and all 15 required sensor columns. "
                "Maximum size: 200 MiB."
            ),
        )
        submitted = st.form_submit_button("Run offline inference", type="primary")

    if submitted:
        if upload is None:
            st.error("Choose a CSV file before starting inference.")
        elif upload.size > MAX_UPLOAD_BYTES:
            st.error(
                f"The upload is {upload.size:,} bytes; the maximum is "
                f"{MAX_UPLOAD_BYTES:,} bytes."
            )
        else:
            spec = registry[model_id]
            content = upload.getvalue()
            try:
                raw_frame = read_uploaded_sensor_csv(
                    content,
                    filename=upload.name,
                    max_upload_bytes=MAX_UPLOAD_BYTES,
                )
                with st.spinner(
                    f"Preprocessing and scoring with {spec.display_name}…"
                ):
                    artifacts = _cached_model(str(ROOT), model_id)
                    result = run_inference(
                        raw_frame,
                        spec,
                        artifacts,
                        source_filename=upload.name,
                    )
                result.metadata["upload_sha256"] = hashlib.sha256(content).hexdigest()
                st.session_state["offline_inference_result"] = result
                st.session_state["offline_inference_model_id"] = model_id
                st.success("Offline inference completed.")
            except (
                InferenceValidationError,
                ModelRegistryError,
                FileNotFoundError,
                OSError,
                ValueError,
            ) as error:
                st.error(f"Inference could not be completed: {error}")

    result = _inference_result()
    result_model_id = st.session_state.get("offline_inference_model_id")
    if result is None or result_model_id not in registry:
        st.info("Select a model and CSV, then run inference to see results.")
        return
    spec = registry[result_model_id]
    if result.metadata.get("insufficient_context"):
        st.warning(
            f"Only {result.metadata['processed_observations']:,} causal grid rows "
            f"were available. At least {spec.window_size} contiguous rows are "
            "required before a score can be produced; add more historical context."
        )

    st.subheader("Input validation and monitoring coverage")
    columns = st.columns(4)
    columns[0].metric("Uploaded file", result.metadata["uploaded_file"])
    columns[1].metric("Raw observations", f"{result.metadata['input_observations']:,}")
    columns[2].metric("Eligible windows", f"{result.metadata['eligible_windows']:,}")
    columns[3].metric("Window coverage", f"{result.metadata['inference_coverage']:.1%}")
    st.markdown(
        f"**Monitoring period:** {result.metadata['raw_period_start']} to "
        f"{result.metadata['raw_period_end']}  \n"
        f"**Processed rows:** {result.metadata['processed_observations']:,} · "
        f"**Recording gaps:** {result.metadata['recording_gap_count']} · "
        f"**Duplicate timestamps aggregated:** "
        f"{result.metadata['duplicate_timestamp_count']} · "
        f"**Raw missing sensor values:** "
        f"{result.metadata['raw_missing_value_count']:,}  \n"
        f"**Selected model:** {spec.display_name} · **Threshold:** "
        f"{spec.threshold:.8f} · **Notifications:** "
        f"{result.metadata['notification_count']}"
    )
    st.caption(
        "Schema status: valid. Available required sensors: "
        + ", ".join(result.metadata["available_sensors"])
    )
    if not result.metadata["original_timestamps_ordered"]:
        st.warning(
            f"Timestamps were sorted; {result.metadata['out_of_order_timestamp_count']} "
            "out-of-order transition(s) were present."
        )
    if result.metadata["raw_missing_value_count"]:
        st.dataframe(
            pd.DataFrame([
                {"Sensor": key, "Raw missing values": value}
                for key, value in result.metadata["raw_missing_values"].items()
                if value
            ]),
            hide_index=True,
        )
        st.caption(
            "Missing sensor values were carried forward only after an earlier "
            "observation in the same recording segment; leading missing values "
            "are rejected by causal preprocessing."
        )
    st.caption(
        f"Inference took {result.metadata['inference_seconds']:.2f} seconds. "
        f"{result.metadata['notification_timing_note']}"
    )

    score_figure = _score_figure(result, spec)
    st.pyplot(score_figure, width="stretch")
    plt.close(score_figure)
    st.subheader("Alarm candidates and event investigation")
    if result.events.empty:
        st.info("No alarm candidate was generated.")
    else:
        display_columns = [
            "event_id",
            "start_time",
            "notification_time",
            "alarm_duration_minutes",
            "max_score",
            "notification_issued",
        ]
        event_table = result.events[
            [column for column in display_columns if column in result.events]
        ].rename(columns={
            "event_id": "Event",
            "start_time": "Start",
            "notification_time": "Notification",
            "alarm_duration_minutes": "Duration (min)",
            "max_score": "Peak score",
            "notification_issued": "Alert issued",
        })
        st.dataframe(
            event_table,
            hide_index=True,
            width="stretch",
            column_config={
                "Event": st.column_config.NumberColumn(width="small", format="%d"),
                "Start": st.column_config.DatetimeColumn(
                    width="medium", format="YYYY-MM-DD HH:mm"
                ),
                "Notification": st.column_config.DatetimeColumn(
                    width="medium", format="YYYY-MM-DD HH:mm"
                ),
                "Duration (min)": st.column_config.NumberColumn(
                    width="small", format="%.1f"
                ),
                "Peak score": st.column_config.NumberColumn(
                    width="small", format="%.4f"
                ),
                "Alert issued": st.column_config.CheckboxColumn(width="small"),
            },
        )
        st.caption(
            "Select an event below to inspect full timestamps, alarm-clear "
            "status, threshold context, and the associated sensor timeline."
        )
        _render_inference_event(result, spec)

    st.subheader("Download inference outputs")
    payloads = build_download_payloads(result)
    download_columns = st.columns(len(payloads))
    labels = {
        "scores": "Anomaly scores CSV",
        "events": "Alarm events CSV",
        "sensor_contributions": "Sensor contributions CSV",
        "metadata": "Configuration and metadata JSON",
        "summary": "Inference summary report",
    }
    for column, (key, payload) in zip(download_columns, payloads.items()):
        column.download_button(
            labels[key],
            data=payload.data,
            file_name=payload.filename,
            mime=payload.mime,
            key=f"download-{key}",
        )


def render_event_investigation(
    registry: dict[str, InferenceModelSpec],
) -> None:
    st.header("Event investigation")
    result = _inference_result()
    model_id = st.session_state.get("offline_inference_model_id")
    if result is None or model_id not in registry:
        st.info(
            "Run new-data inference first. Historical events remain available in "
            "the Historical Replay section."
        )
        return
    _render_inference_event(result, registry[model_id])
