import numpy as np
import pandas as pd

from models.isolation_forest import IsolationForestBaseline


def make_synthetic_dataset(n_normal=200, n_anomalies=20, seed=7):
    rng = np.random.default_rng(seed)
    normal = rng.normal(loc=0.0, scale=1.0, size=(n_normal, 3))
    anomalies = rng.normal(loc=5.0, scale=1.5, size=(n_anomalies, 3))
    df = pd.DataFrame(np.vstack([normal, anomalies]), columns=["s1", "s2", "s3"])
    df["label"] = 0
    df.iloc[n_normal:, -1] = 1
    return df


def test_model_initialization_from_config():
    config = {
        "isolation_forest": {
            "n_estimators": 50,
            "contamination": 0.1,
            "random_state": 42,
            "max_samples": "auto",
        }
    }
    model = IsolationForestBaseline(config=config)
    assert model.config["isolation_forest"]["n_estimators"] == 50
    assert model.model.n_estimators == 50
    assert model.model.random_state == 42


def test_model_fit_and_score_shape():
    df = make_synthetic_dataset()
    model = IsolationForestBaseline(config={"isolation_forest": {"n_estimators": 100, "random_state": 7}})

    model.fit(df[["s1", "s2", "s3"]])
    scores = model.score_samples(df[["s1", "s2", "s3"]])

    assert model.is_fitted
    assert scores.shape == (len(df),)
    assert np.all(np.isfinite(scores))


def test_prediction_labels_and_score_direction():
    df = make_synthetic_dataset()
    model = IsolationForestBaseline(config={"isolation_forest": {"n_estimators": 100, "random_state": 7}})
    model.fit(df[["s1", "s2", "s3"]])

    labels = model.predict(df[["s1", "s2", "s3"]])
    scores = model.anomaly_score(df[["s1", "s2", "s3"]])

    assert labels.shape == (len(df),)
    assert set(np.unique(labels)).issubset({-1, 1})
    assert scores.shape == (len(df),)
    assert np.all(np.isfinite(scores))
    assert np.mean(scores[df["label"] == 1]) > np.mean(scores[df["label"] == 0])
