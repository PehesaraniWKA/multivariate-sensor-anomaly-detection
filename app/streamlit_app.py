"""Historical monitoring dashboard for the frozen MetroPT-3 experiments."""

from __future__ import annotations

import json
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = REPO_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from app.dashboard_data import (  # noqa: E402
    FROZEN_POLICIES,
    SENSOR_FEATURES,
    add_alarm_clear_status,
    load_policy_events,
    load_raw_window,
    load_score_frame,
)
from data.understanding import DOCUMENTED_FAILURE_REPORTS  # noqa: E402
from app.inference_views import (  # noqa: E402
    render_event_investigation,
    render_methodology,
    render_model_comparison,
    render_new_data_inference,
    render_overview,
)
from inference.registry import (  # noqa: E402
    InferenceModelSpec,
    ModelRegistryError,
    load_inference_registry,
)


@st.cache_resource(show_spinner=False)
def _cached_causal_registry(root: str) -> dict[str, InferenceModelSpec]:
    return load_inference_registry(root)


RUN_NAME = "mixed_scaling"
RAW_PATH = REPO_ROOT / "data" / "raw" / "MetroPT3(AirCompressor).csv"
METRICS_DIR = REPO_ROOT / "results" / "metrics" / RUN_NAME
STATE_FEATURES = {
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
}
DEFAULT_SENSOR_FEATURES = [
    "TP2",
    "TP3",
    "H1",
    "DV_pressure",
    "Oil_temperature",
    "COMP",
    "DV_eletric",
]


@st.cache_data(show_spinner=False)
def _cached_scores(path: str, score_column: str) -> pd.DataFrame:
    return load_score_frame(path, score_column)


@st.cache_data(show_spinner=False)
def _cached_events(path: str, policy: dict[str, Any]) -> pd.DataFrame:
    return load_policy_events(path, policy)


@st.cache_data(show_spinner=False)
def _cached_raw_window(
    path: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    features: tuple[str, ...],
) -> pd.DataFrame:
    return load_raw_window(path, start=start, end=end, features=features)


@st.cache_data(show_spinner=False)
def _cached_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def _cached_json(path: str) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def _event_label(event: pd.Series) -> str:
    failure_id = event.get("matched_failure_id")
    if pd.notna(failure_id):
        failure_label = f"documented failure #{_format_id(failure_id)}"
    else:
        failure_label = "outside documented intervals"

    notification_time = event.get("first_alert_time")
    if pd.notna(notification_time):
        time_label = pd.Timestamp(notification_time).strftime("%Y-%m-%d %H:%M")
    else:
        time_label = "no notification time"

    if not bool(event.get("notification_issued", True)):
        failure_label += " · cooldown-suppressed"
    return f"Event {_format_id(event['event_id'])} · {time_label} · {failure_label}"


def _format_id(value: Any) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    return str(int(numeric)) if numeric.is_integer() else str(value)


def _insert_plot_gaps(
    timestamps: pd.Series,
    values: pd.Series | np.ndarray,
    *,
    gap_seconds: float,
) -> tuple[list[pd.Timestamp], list[float]]:
    times = pd.to_datetime(timestamps).reset_index(drop=True)
    numeric = np.asarray(values, dtype=float)
    plot_times: list[pd.Timestamp] = []
    plot_values: list[float] = []
    for index, (timestamp, value) in enumerate(zip(times, numeric)):
        if index:
            gap = (timestamp - times.iloc[index - 1]).total_seconds()
            if gap > gap_seconds:
                plot_times.append(timestamp)
                plot_values.append(np.nan)
        plot_times.append(timestamp)
        plot_values.append(float(value))
    return plot_times, plot_values


def _add_failure_spans(axis: Any, start: pd.Timestamp, end: pd.Timestamp) -> None:
    for failure in DOCUMENTED_FAILURE_REPORTS:
        failure_start = pd.Timestamp(failure["start"])
        failure_end = pd.Timestamp(failure["end"])
        if failure_start <= end and failure_end >= start:
            axis.axvspan(
                failure_start,
                failure_end,
                color="firebrick",
                alpha=0.11,
                label=f"Documented failure #{failure['id']}",
            )


def _plot_score_timeline(
    scores: pd.DataFrame,
    *,
    score_column: str,
    threshold: float,
    start: pd.Timestamp,
    end: pd.Timestamp,
    event: pd.Series,
    gap_seconds: float,
) -> plt.Figure:
    visible = scores.loc[
        scores["window_start"].between(start, end)
        | scores["window_end"].between(start, end)
    ].copy()
    figure, axis = plt.subplots(figsize=(12, 4))
    if visible.empty:
        axis.text(0.5, 0.5, "No score windows in the selected time range", ha="center")
        axis.set_axis_off()
        return figure

    x_values, y_values = _insert_plot_gaps(
        visible["window_start"], visible[score_column], gap_seconds=gap_seconds
    )
    axis.plot(x_values, y_values, linewidth=1.1, label="Window anomaly score")
    axis.axhline(
        threshold,
        color="darkorange",
        linestyle="--",
        linewidth=1.2,
        label=f"Frozen p99 threshold ({threshold:.4f})",
    )
    anomalous = visible.loc[visible[score_column] >= threshold]
    axis.scatter(
        anomalous["window_start"],
        anomalous[score_column],
        color="crimson",
        s=11,
        label="Threshold-exceeding windows",
        zorder=3,
    )

    event_start = pd.Timestamp(event["start_time"])
    event_end = pd.Timestamp(event["end_time"])
    axis.axvspan(event_start, event_end, color="orange", alpha=0.12, label="Candidate event")
    first_alert = event.get("first_alert_time")
    if pd.notna(first_alert) and bool(event.get("notification_issued", True)):
        axis.axvline(
            pd.Timestamp(first_alert),
            color="purple",
            linestyle=":",
            linewidth=1.5,
            label="Notification trigger",
        )
    _add_failure_spans(axis, start, end)
    axis.set_ylabel(score_column.replace("_", " ").title())
    axis.set_title("Window scores · threshold hits are not the same as notifications")
    axis.legend(loc="upper left", ncol=2, fontsize="small")
    axis.grid(alpha=0.2)
    figure.autofmt_xdate()
    figure.tight_layout()
    return figure


def _plot_sensor_timeline(
    raw: pd.DataFrame,
    *,
    features: tuple[str, ...],
    event: pd.Series,
    gap_seconds: float,
) -> plt.Figure:
    figure, axes = plt.subplots(
        len(features),
        1,
        figsize=(12, max(2.0 * len(features), 4.0)),
        sharex=True,
        squeeze=False,
    )
    axes_flat = axes[:, 0]
    start = raw["timestamp"].min()
    end = raw["timestamp"].max()
    event_start = pd.Timestamp(event["start_time"])
    event_end = pd.Timestamp(event["end_time"])
    first_alert = event.get("first_alert_time")

    for axis, feature in zip(axes_flat, features):
        plot_times, plot_values = _insert_plot_gaps(
            raw["timestamp"], raw[feature], gap_seconds=gap_seconds
        )
        if feature in STATE_FEATURES:
            axis.step(plot_times, plot_values, where="post", linewidth=0.9)
            axis.set_yticks([0, 1])
        else:
            axis.plot(plot_times, plot_values, linewidth=0.9)
        axis.axvspan(event_start, event_end, color="orange", alpha=0.12)
        _add_failure_spans(axis, start, end)
        if pd.notna(first_alert) and bool(event.get("notification_issued", True)):
            axis.axvline(
                pd.Timestamp(first_alert),
                color="purple",
                linestyle=":",
                linewidth=1.2,
            )
        axis.set_ylabel(feature)
        axis.grid(alpha=0.18)

    axes_flat[0].set_title(
        "Raw sensor readings · orange = candidate event, purple = notification"
    )
    figure.autofmt_xdate()
    figure.tight_layout()
    return figure


def _profile_for_event(
    model_name: str,
    split: str,
    event: pd.Series,
) -> pd.DataFrame | None:
    if model_name == "Isolation Forest":
        path = METRICS_DIR / f"isolation_forest_{split}_sensor_profiles.csv"
        if not path.is_file():
            return None
        profiles = _cached_csv(str(path))
        matches = profiles.loc[
            profiles["event_id"].astype(str).str.replace(r"\.0$", "", regex=True)
            == _format_id(event["event_id"])
        ]
        return matches.sort_values(
            "mean_row_score_reduction_after_reset", ascending=False
        )
    return None


def _raw_profile(raw: pd.DataFrame, features: tuple[str, ...]) -> pd.DataFrame:
    duration_hours = max(
        (raw["timestamp"].max() - raw["timestamp"].min()).total_seconds() / 3600.0,
        1 / 3600,
    )
    rows = []
    for feature in features:
        values = pd.to_numeric(raw[feature], errors="coerce").dropna()
        if values.empty:
            continue
        row: dict[str, Any] = {
            "sensor": feature,
            "median": values.median(),
            "minimum": values.min(),
            "maximum": values.max(),
        }
        if feature in STATE_FEATURES:
            row["on_fraction"] = float((values > 0).mean())
            transitions = values.ne(values.shift()).sum() - 1
            row["transitions_per_hour"] = max(float(transitions), 0.0) / duration_hours
        rows.append(row)
    return pd.DataFrame(rows)


def _metric_value(row: pd.Series, key: str, percent: bool = False) -> str:
    value = pd.to_numeric(pd.Series([row.get(key)]), errors="coerce").iloc[0]
    if pd.isna(value):
        return "—"
    return f"{value:.1%}" if percent else f"{value:.3f}"


def _show_overview(
    model_name: str,
    split: str,
    comparison: pd.DataFrame,
    events: pd.DataFrame,
) -> None:
    matching = comparison.loc[comparison["model"].eq(model_name)]
    if matching.empty:
        st.error(f"No frozen comparison metrics found for {model_name}.")
        return
    metrics = matching.iloc[0]
    config = FROZEN_POLICIES[model_name]

    st.subheader("Frozen validation-selected policy")
    st.caption(
        f"p{config['percentile']:.0f} · threshold {config['threshold']:.6f} · "
        f"{config['min_anomalous_windows']} hit(s) · "
        f"bridge {config['bridge_normal_windows']} normal window(s) · "
        f"{config['cooldown_minutes']:g}-minute cooldown"
    )
    st.info(
        "Policies and thresholds are frozen from validation. Test metrics are "
        "report-only; they did not select either model or policy."
    )

    if split == "Validation":
        values = [
            ("Point precision", "validation_point_precision", True),
            ("Point recall", "validation_point_recall", True),
            ("Point F1", "validation_point_f1", True),
            ("Point false-positive rate", "validation_point_false_positive_rate", True),
            ("Event recall", "validation_event_recall", True),
            ("Event F1", "validation_event_f1", True),
            (
                "False alarms / 24h",
                "validation_normal_false_alarm_events_per_24h",
                False,
            ),
        ]
    else:
        values = [
            ("Point precision", "test_precision", True),
            ("Point recall", "test_recall", True),
            ("Point F1", "test_f1", True),
            ("Point false-positive rate", "test_false_positive_rate", True),
            ("Event precision", "test_event_precision", True),
            ("Event recall", "test_event_recall", True),
            ("Event F1", "test_event_f1", True),
            ("False alarms / 24h", "test_false_alarm_events_per_24h", False),
        ]

    columns = st.columns(4)
    for index, (label, key, percent) in enumerate(values):
        columns[index % len(columns)].metric(
            label, _metric_value(metrics, key, percent=percent)
        )

    delay_key = (
        "validation_failure_3_detection_delay_minutes"
        if split == "Validation"
        else "test_failure_4_detection_delay_minutes"
    )
    delay = pd.to_numeric(pd.Series([metrics.get(delay_key)]), errors="coerce").iloc[0]
    delay_label = "Failure #3 alert delay" if split == "Validation" else "Failure #4 alert delay"
    st.metric(
        delay_label,
        f"{delay:+.2f} min" if pd.notna(delay) else "—",
        help="Negative means the first notification preceded the documented onset.",
    )
    st.caption(
        f"{len(events)} candidate alarm events in this split and frozen policy. "
        "Events outside documented failure intervals are not verified normal periods."
    )


def _show_comparison(
    individual_comparison: pd.DataFrame,
    matched_comparison: pd.DataFrame,
    isolation_forest_config: dict[str, Any],
    isolation_forest_metadata: dict[str, Any],
    lstm_config: dict[str, Any],
    lstm_history: dict[str, Any],
) -> None:
    st.subheader("Individually selected validation policies")
    individual_columns = [
        "model",
        "normal_validation_percentile",
        "min_anomalous_windows",
        "bridge_normal_windows",
        "cooldown_minutes",
        "validation_normal_false_alarm_events_per_24h",
        "validation_point_precision",
        "validation_point_recall",
        "validation_point_f1",
        "validation_point_false_positive_rate",
        "validation_event_recall",
        "validation_event_f1",
        "validation_alarm_events",
        "validation_false_alarm_events",
        "test_false_alarm_events_per_24h",
        "test_recall",
        "test_f1",
        "test_false_positive_rate",
        "test_event_precision",
        "test_event_recall",
        "test_event_f1",
        "test_alarm_events",
        "test_false_alarm_events",
    ]
    available = [column for column in individual_columns if column in individual_comparison]
    st.dataframe(
        individual_comparison[available].rename(
            columns={
                "normal_validation_percentile": "Validation percentile",
                "min_anomalous_windows": "Persistence hits",
                "bridge_normal_windows": "Bridge windows",
                "cooldown_minutes": "Cooldown min",
                "validation_normal_false_alarm_events_per_24h": "Val false alarms/day",
                "validation_point_precision": "Val point precision",
                "validation_point_recall": "Val point recall",
                "validation_point_f1": "Val point F1",
                "validation_point_false_positive_rate": "Val point FPR",
                "validation_event_recall": "Val event recall",
                "validation_event_f1": "Val event F1",
                "validation_alarm_events": "Val alarm events",
                "validation_false_alarm_events": "Val outside-report events",
                "test_false_alarm_events_per_24h": "Test false alarms/day",
                "test_recall": "Test point recall",
                "test_f1": "Test point F1",
                "test_false_positive_rate": "Test point FPR",
                "test_event_precision": "Test event precision",
                "test_event_recall": "Test event recall",
                "test_event_f1": "Test event F1",
                "test_alarm_events": "Test alarm events",
                "test_false_alarm_events": "Test outside-report events",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Matched five-minute cooldown")
    st.caption(
        "Both models use p99, one hit, one-window bridging, and five-minute "
        "cooldown here. Each retains its own validation-calibrated score threshold."
    )
    matched_columns = [
        "model",
        "validation_normal_false_alarm_events_per_24h",
        "validation_point_precision",
        "validation_point_recall",
        "validation_point_f1",
        "validation_point_false_positive_rate",
        "validation_event_recall",
        "validation_event_f1",
        "validation_alarm_events",
        "validation_false_alarm_events",
        "test_false_positive_rate",
        "test_false_alarm_events_per_24h",
        "test_recall",
        "test_f1",
        "test_event_precision",
        "test_event_recall",
        "test_event_f1",
    ]
    available = [column for column in matched_columns if column in matched_comparison]
    st.dataframe(
        matched_comparison[available],
        hide_index=True,
        width="stretch",
    )
    st.subheader("Model footprint and recorded runtime")
    forest_settings = isolation_forest_config.get("isolation_forest", {})
    st.markdown(
        f"- **Isolation Forest:** {forest_settings.get('n_estimators', 'unknown')} "
        f"trees; fit {isolation_forest_metadata.get('fit_seconds', float('nan')):.2f}s, "
        f"validation scoring "
        f"{isolation_forest_metadata.get('validation_scoring_seconds', float('nan')):.2f}s, "
        f"test scoring "
        f"{isolation_forest_metadata.get('test_scoring_seconds', float('nan')):.2f}s."
    )
    st.markdown(
        f"- **LSTM Autoencoder:** {lstm_config['window_size']}-row windows, "
        f"hidden size {lstm_config['hidden_dim']}, latent size "
        f"{lstm_config['latent_dim']}, {lstm_config['num_layers']} layer(s); "
        f"best epoch {lstm_config['best_epoch']} of "
        f"{len(lstm_history.get('train_loss', []))} completed epochs."
    )
    st.caption(
        "These are model settings and existing run timings, not a controlled "
        "hardware benchmark. A directly comparable LSTM inference-time measurement "
        "was not recorded."
    )
    st.markdown(
        "- **Interpretability:** LSTM reconstruction errors provide a per-sensor "
        "diagnostic signal. Isolation Forest uses event profiles and one-feature "
        "perturbations; neither diagnostic establishes causality."
    )
    st.warning(
        "Only one documented failure occurs in each evaluated period, and the "
        "CSV does not label all anomalous periods. Treat event metrics and "
        "outside-report alarms accordingly."
    )


def _render_historical_replay() -> None:
    st.title("MetroPT-3 Compressor Anomaly Monitor")
    st.caption(
        "Historical replay of frozen mixed-scaling LSTM and Isolation Forest "
        "results · not a live equipment connection"
    )

    st.sidebar.header("Replay controls")
    split = st.sidebar.selectbox("Evaluation split", ["Test", "Validation"])
    model_name = st.sidebar.selectbox(
        "Model", list(FROZEN_POLICIES), index=0
    )
    split_key = split.lower()
    policy = FROZEN_POLICIES[model_name]
    prefix = policy["file_prefix"]
    score_path = METRICS_DIR / f"{prefix}_{split_key}_scores.csv"
    event_path = METRICS_DIR / f"{prefix}_{split_key}_alarm_events.csv"
    comparison_path = METRICS_DIR / "lstm_isolation_forest_comparison.csv"
    matched_path = METRICS_DIR / "lstm_isolation_forest_matched_policy_comparison.csv"
    forest_config_path = (
        REPO_ROOT / "models" / "isolation_forest_mixed_scaling" / "config.json"
    )
    forest_metadata_path = (
        REPO_ROOT
        / "models"
        / "isolation_forest_mixed_scaling"
        / "experiment_metadata.json"
    )
    lstm_config_path = (
        REPO_ROOT / "models" / "lstm_autoencoder_mixed_scaling" / "config.json"
    )
    lstm_history_path = (
        REPO_ROOT / "models" / "lstm_autoencoder_mixed_scaling" / "training_history.json"
    )

    required_paths = [
        score_path,
        event_path,
        comparison_path,
        matched_path,
        forest_config_path,
        forest_metadata_path,
        lstm_config_path,
        lstm_history_path,
        RAW_PATH,
    ]
    missing_paths = [path for path in required_paths if not path.is_file()]
    if missing_paths:
        st.error(
            "Dashboard inputs are missing. Run the existing preprocessing, "
            "evaluation, and event-audit steps first:\n\n"
            + "\n".join(f"- `{path}`" for path in missing_paths)
        )
        st.stop()

    try:
        scores = _cached_scores(str(score_path), policy["score_column"])
        events = _cached_events(str(event_path), policy)
        events = add_alarm_clear_status(
            events,
            scores,
            gap_break_seconds=policy["recording_gap_break_seconds"],
        )
        comparison = _cached_csv(str(comparison_path))
        matched_comparison = _cached_csv(str(matched_path))
        forest_config = _cached_json(str(forest_config_path))
        forest_metadata = _cached_json(str(forest_metadata_path))
        lstm_config = _cached_json(str(lstm_config_path))
        lstm_history = _cached_json(str(lstm_history_path))
    except (OSError, ValueError) as error:
        st.error(f"Could not load frozen experiment outputs: {error}")
        st.stop()

    event_options = list(events.index)
    failure_options = events.index[events["matched_failure_id"].notna()].tolist()
    default_event = failure_options[0] if failure_options else event_options[0]
    selected_index = st.sidebar.selectbox(
        "Alarm/event",
        options=event_options,
        index=event_options.index(default_event),
        format_func=lambda index: _event_label(events.iloc[index]),
    )
    event = events.iloc[selected_index]
    st.sidebar.caption(
        f"Frozen threshold: {policy['threshold']:.6f} · "
        f"clear rule: {policy['bridge_normal_windows'] + 1} normal window(s)"
    )
    features = tuple(
        st.sidebar.multiselect(
            "Raw sensor signals",
            options=list(SENSOR_FEATURES),
            default=DEFAULT_SENSOR_FEATURES,
        )
    )
    if not features:
        st.error("Select at least one sensor signal to inspect the event.")
        st.stop()

    before_minutes = st.sidebar.slider(
        "Context before event (minutes)", min_value=0, max_value=180, value=30
    )
    after_minutes = st.sidebar.slider(
        "Context after event (minutes)", min_value=0, max_value=180, value=30
    )
    event_start = pd.Timestamp(event["start_time"])
    event_end = pd.Timestamp(event["alarm_clear_time"])
    if pd.isna(event_end) or event_end < event_start:
        event_end = pd.Timestamp(event["end_time"])
    raw_start = event_start - timedelta(minutes=before_minutes)
    raw_end = event_end + timedelta(minutes=after_minutes)

    try:
        raw = _cached_raw_window(
            str(RAW_PATH),
            raw_start,
            raw_end,
            features,
        )
    except (OSError, ValueError) as error:
        st.error(f"Could not load raw sensor context: {error}")
        st.stop()

    overview_tab, sensor_tab, events_tab, investigation_tab, comparison_tab = st.tabs(
        ["Overview", "Sensor monitoring", "Alarm events", "Event investigation", "Model comparison"]
    )

    with overview_tab:
        _show_overview(model_name, split, comparison, events)
        if split == "Test":
            st.warning("Test-period metrics are report-only and did not select this policy.")
        st.markdown(
            f"**Selected event:** {_event_label(event)}  \n"
            f"**Candidate start:** {pd.Timestamp(event['start_time']):%Y-%m-%d %H:%M:%S}  \n"
            f"**Notification trigger:** "
            f"{pd.Timestamp(event['first_alert_time']):%Y-%m-%d %H:%M:%S}  \n"
            f"**Alarm clear status:** {event['clear_status']}"
        )
        if not bool(event.get("alarm_clear_observed", False)):
            st.warning(
                "The event has no observed normal clear. Its displayed alarm end "
                "is not evidence that the equipment recovered."
            )
        st.caption(
            "A candidate start marks the first threshold hit in a cluster; the "
            "notification trigger is when the selected policy issued an alert."
        )

    with sensor_tab:
        st.subheader("Anomaly score timeline")
        score_figure = _plot_score_timeline(
            scores,
            score_column=policy["score_column"],
            threshold=policy["threshold"],
            start=raw_start,
            end=raw_end,
            event=event,
            gap_seconds=policy["recording_gap_break_seconds"],
        )
        st.pyplot(score_figure, width="stretch")
        plt.close(score_figure)

        st.subheader("Raw sensor timeline")
        st.caption(
            f"Showing {len(raw):,} raw observations from "
            f"{raw['timestamp'].min():%Y-%m-%d %H:%M:%S} to "
            f"{raw['timestamp'].max():%Y-%m-%d %H:%M:%S}. "
            "Lines break at source-data gaps over 60 seconds."
        )
        sensor_figure = _plot_sensor_timeline(
            raw,
            features=features,
            event=event,
            gap_seconds=60.0,
        )
        st.pyplot(sensor_figure, width="stretch")
        plt.close(sensor_figure)

    with events_tab:
        st.subheader(f"{split} alarm events · frozen {model_name} policy")
        display_columns = [
            "event_id",
            "matched_failure_id",
            "start_time",
            "first_alert_time",
            "end_time",
            "alarm_clear_time",
            "alarm_duration_minutes",
            "alarm_clear_observed",
            "clear_status",
            "next_score_gap_seconds",
            "notification_issued",
            "suppressed_by_cooldown",
            "anomalous_windows",
            "bridged_normal_windows",
            "max_score",
        ]
        columns = [column for column in display_columns if column in events]
        st.dataframe(
            events[columns],
            hide_index=True,
            width="stretch",
            height=460,
        )
        st.caption(
            "Outside documented intervals is not equivalent to confirmed false "
            "alarm: MetroPT-3 does not provide complete ground-truth labels."
        )

    with investigation_tab:
        st.subheader("Selected-event sensor profile")
        st.caption(
            "Raw values describe the selected interval. They are diagnostic "
            "context, not evidence that a sensor caused the event."
        )
        st.dataframe(
            _raw_profile(raw, features),
            hide_index=True,
            width="stretch",
        )
        if model_name == "Isolation Forest":
            profile = _profile_for_event(model_name, split_key, event)
            if profile is not None and not profile.empty:
                profile_columns = [
                    "sensor",
                    "sensor_kind",
                    "normal_training_median",
                    "event_median",
                    "normal_training_on_fraction",
                    "event_on_fraction",
                    "normal_training_transitions_per_hour",
                    "event_transitions_per_hour",
                    "mean_row_score_reduction_after_reset",
                ]
                available = [column for column in profile_columns if column in profile]
                st.subheader("Isolation Forest audit profile")
                st.dataframe(
                    profile[available],
                    hide_index=True,
                    width="stretch",
                )
                st.info(
                    "Feature resets are one-at-a-time sensitivity checks in "
                    "model-input space. They are not causal feature attribution."
                )
            else:
                st.info(
                    "No precomputed perturbation audit exists for this event. "
                    "The raw sensor profile above is still available."
                )
        else:
            st.info(
                "The saved LSTM sensor-error summary is failure-period aggregate "
                "information, not an attribution for every selected alarm. "
                "The dashboard therefore avoids presenting it as event-specific."
            )

    with comparison_tab:
        _show_comparison(
            comparison,
            matched_comparison,
            forest_config,
            forest_metadata,
            lstm_config,
            lstm_history,
        )


def main() -> None:
    st.set_page_config(
        page_title="MetroPT-3 Anomaly Monitor",
        page_icon="📈",
        layout="wide",
    )
    page = st.sidebar.radio(
        "Application page",
        [
            "Overview",
            "Historical Replay",
            "New Data Inference",
            "Event Investigation",
            "Model Comparison",
            "Methodology & Limitations",
        ],
    )
    if page == "Historical Replay":
        _render_historical_replay()
        return

    st.title("MetroPT-3 Compressor Anomaly Monitor")
    try:
        registry = _cached_causal_registry(str(REPO_ROOT))
    except (ModelRegistryError, OSError, ValueError) as error:
        st.error(f"Frozen causal model registry is unavailable: {error}")
        st.info(
            "Historical Replay remains available without the causal inference "
            "artifacts."
        )
        return

    render_page = {
        "Overview": render_overview,
        "New Data Inference": render_new_data_inference,
        "Event Investigation": render_event_investigation,
        "Model Comparison": render_model_comparison,
        "Methodology & Limitations": render_methodology,
    }.get(page)
    if render_page is not None:
        render_page(registry)


if __name__ == "__main__":
    main()
