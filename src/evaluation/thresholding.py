"""Threshold selection and evaluation for anomaly scores.

This module provides validation-driven threshold selection strategies that do
not leak test information. Two main strategies are supported:

- percentile: choose a percentile of the validation-score distribution
- label_aware: when validation labels are available, choose the threshold that
  maximizes a chosen metric (e.g., F1 or precision at a target recall)

The module also provides helpers to evaluate threshold sensitivity on the
validation set and to freeze a threshold for application on the test set.

Score direction conventions
- For `LSTMAutoencoder`: `anomaly_score` is defined as mean squared reconstruction
  error per sequence; larger values indicate more anomalous sequences.
- For `IsolationForestBaseline`: `anomaly_score` is implemented as `-score_samples()`
  so that larger values indicate more anomalous samples (consistent with above).

Saved artifacts:
- `results/metrics/thresholds/{model_name}_threshold.json`
- `results/metrics/thresholds/{model_name}_sensitivity.csv`
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import json
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score


@dataclass
class ThresholdResult:
    model_name: str
    strategy: str
    threshold: float
    validation_metrics: Dict[str, float]
    config: Dict[str, Any]


def percentile_threshold(scores: np.ndarray, percentile: float) -> float:
    """Return threshold at the given percentile of the validation-score distribution.

    E.g., percentile=95 chooses the value such that 95% of validation scores are
    less-or-equal to the threshold (i.e., top 5% most anomalous sequences exceed it).
    """
    if not 0 < percentile < 100:
        raise ValueError("percentile must be between 0 and 100")
    return float(np.percentile(scores, percentile))


def label_aware_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    metric: str = "f1",
    pos_label: int = 1,
    num_candidates: int = 200,
) -> Tuple[float, Dict[str, float]]:
    """Search thresholds over score range to maximize a validation metric.

    Returns the chosen threshold and the metrics at that threshold.
    """
    if scores.shape[0] != labels.shape[0]:
        raise ValueError("scores and labels must have the same length")

    uniq = np.unique(scores)
    if len(uniq) == 1:
        # degenerate case
        thr = float(uniq[0])
        preds = (scores >= thr).astype(int)
        return thr, _compute_metrics(labels, preds, pos_label)

    candidates = np.linspace(scores.min(), scores.max(), num_candidates)
    best_score = -np.inf
    best_thr = candidates[0]
    best_metrics = {}
    for c in candidates:
        preds = (scores >= c).astype(int)
        metrics = _compute_metrics(labels, preds, pos_label)
        score_value = metrics.get(metric)
        if score_value is None:
            raise ValueError(f"Unsupported metric: {metric}")
        if score_value > best_score:
            best_score = score_value
            best_thr = float(c)
            best_metrics = metrics
    return best_thr, best_metrics


def _compute_metrics(labels: np.ndarray, preds: np.ndarray, pos_label: int = 1) -> Dict[str, float]:
    p = precision_score(labels, preds, pos_label=pos_label, zero_division=0)
    r = recall_score(labels, preds, pos_label=pos_label, zero_division=0)
    f1 = f1_score(labels, preds, pos_label=pos_label, zero_division=0)
    return {"precision": float(p), "recall": float(r), "f1": float(f1)}


def sensitivity_curve(scores: np.ndarray, labels: np.ndarray, *, n_thresholds: int = 100) -> pd.DataFrame:
    """Evaluate precision/recall/F1 across a range of thresholds on validation set.

    Returns a DataFrame with columns: threshold, precision, recall, f1, fp_count
    """
    if scores.shape[0] != labels.shape[0]:
        raise ValueError("scores and labels must have the same length")
    thresholds = np.linspace(scores.min(), scores.max(), n_thresholds)
    rows = []
    for t in thresholds:
        preds = (scores >= t).astype(int)
        m = _compute_metrics(labels, preds)
        fp = int(((preds == 1) & (labels == 0)).sum())
        rows.append({"threshold": float(t), "precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "fp_count": fp})
    return pd.DataFrame(rows)


def select_threshold(
    model_name: str,
    scores: np.ndarray,
    *,
    strategy: str = "percentile",
    strategy_kwargs: Optional[Dict[str, Any]] = None,
    validation_labels: Optional[np.ndarray] = None,
    save_dir: str | Path | None = None,
    metric: str = "f1",
) -> ThresholdResult:
    """Select a threshold using the specified strategy and return a ThresholdResult.

    Strategy may be:
    - "percentile" with `percentile` in `strategy_kwargs`
    - "label_aware" with `metric` and optional `num_candidates`
    """
    strategy_kwargs = strategy_kwargs or {}
    save_dir = Path(save_dir) if save_dir else None

    if strategy == "percentile":
        pct = float(strategy_kwargs.get("percentile", 95.0))
        thr = percentile_threshold(scores, pct)
        preds = (scores >= thr).astype(int)
        metrics = {"note": f"percentile={pct}"}
        if validation_labels is not None:
            metrics.update(_compute_metrics(validation_labels, preds))
    elif strategy == "label_aware":
        if validation_labels is None:
            raise ValueError("label_aware strategy requires validation_labels")
        thr, metrics = label_aware_threshold(scores, validation_labels, metric=metric, num_candidates=int(strategy_kwargs.get("num_candidates", 200)))
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    result = ThresholdResult(model_name=model_name, strategy=strategy, threshold=float(thr), validation_metrics=metrics, config={"strategy_kwargs": strategy_kwargs, "metric": metric})

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        out_path = save_dir / f"{model_name}_threshold.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(asdict(result), f, indent=2)
        # also save sensitivity curve if labels available
        if validation_labels is not None:
            df = sensitivity_curve(scores, validation_labels)
            df.to_csv(save_dir / f"{model_name}_sensitivity.csv", index=False)

    return result


__all__ = [
    "percentile_threshold",
    "label_aware_threshold",
    "sensitivity_curve",
    "select_threshold",
    "ThresholdResult",
]
