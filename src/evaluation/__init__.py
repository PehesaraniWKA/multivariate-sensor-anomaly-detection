"""Evaluation, thresholding, and event-detection utilities."""

from .event_detection import (
    compute_lstm_sensor_contributions,
    detect_anomaly_events,
    group_anomaly_events,
    isolation_forest_event_limitations,
    match_events_to_failures,
    save_event_table,
    save_sensor_contributions,
)
from .metrics import (
    compute_confusion_matrix,
    compute_event_detection_metrics,
    compute_metrics,
    compute_pr_auc,
    false_positive_rate,
)
from .thresholding import ThresholdResult, label_aware_threshold, percentile_threshold, select_threshold, sensitivity_curve

__all__ = [
    "ThresholdResult",
    "compute_confusion_matrix",
    "compute_event_detection_metrics",
    "compute_lstm_sensor_contributions",
    "compute_metrics",
    "compute_pr_auc",
    "detect_anomaly_events",
    "false_positive_rate",
    "group_anomaly_events",
    "isolation_forest_event_limitations",
    "label_aware_threshold",
    "match_events_to_failures",
    "percentile_threshold",
    "save_event_table",
    "save_sensor_contributions",
    "select_threshold",
    "sensitivity_curve",
]

