"""Evaluation, thresholding, and event-detection utilities."""

from .event_detection import group_anomaly_events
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
    "compute_metrics",
    "compute_pr_auc",
    "false_positive_rate",
    "group_anomaly_events",
    "label_aware_threshold",
    "percentile_threshold",
    "select_threshold",
    "sensitivity_curve",
]

