import numpy as np
import pandas as pd

from evaluation.thresholding import (
    percentile_threshold,
    label_aware_threshold,
    sensitivity_curve,
    select_threshold,
)


def test_percentile_threshold_basic():
    scores = np.array([0.1, 0.2, 0.3, 0.9, 1.2])
    thr = percentile_threshold(scores, 80)
    import numpy as _np
    assert thr == _np.percentile(scores, 80)


def test_label_aware_and_sensitivity():
    rng = np.random.RandomState(0)
    scores = rng.rand(100)
    labels = (scores > 0.9).astype(int)
    thr, metrics = label_aware_threshold(scores, labels, metric="f1", num_candidates=50)
    assert isinstance(thr, float)
    df = sensitivity_curve(scores, labels, n_thresholds=20)
    assert "precision" in df.columns


def test_select_threshold_saves(tmp_path):
    rng = np.random.RandomState(1)
    scores = rng.rand(50)
    labels = (scores > 0.95).astype(int)
    res = select_threshold("test_model", scores, strategy="percentile", strategy_kwargs={"percentile": 95.0}, validation_labels=labels, save_dir=tmp_path)
    assert res.strategy == "percentile"
    assert (tmp_path / "test_model_threshold.json").exists()
    if labels.sum() > 0:
        assert (tmp_path / "test_model_sensitivity.csv").exists()
