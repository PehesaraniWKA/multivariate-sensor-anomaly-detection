"""Isolation Forest baseline for multivariate sensor anomaly detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


class IsolationForestBaseline:
    """Config-driven Isolation Forest baseline.

    Important score semantics:
    - ``score_samples(X)`` from sklearn returns higher values for more normal
      observations and lower values for more anomalous observations.
    - ``decision_function(X)`` follows the same direction: larger values are more
      normal; lower values are more anomalous.
    - To make the anomaly score intuitive for reporting, ``anomaly_score(X)``
      returns ``-score_samples(X)`` so that larger values indicate more anomaly.
    """

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        *,
        model_path: str | Path | None = None,
    ) -> None:
        self.config = config or {}
        if not isinstance(self.config, dict):
            raise TypeError("config must be a dictionary")

        isolation_cfg = self.config.get("isolation_forest", {}) or {}
        if not isinstance(isolation_cfg, dict):
            raise TypeError("config['isolation_forest'] must be a dictionary")

        default_cfg = {
            "n_estimators": 200,
            "contamination": 0.01,
            "max_samples": "auto",
            "random_state": 42,
            "n_jobs": -1,
        }
        default_cfg.update(isolation_cfg)
        self.config["isolation_forest"] = default_cfg

        self.model = IsolationForest(**default_cfg)
        self.is_fitted = False
        self.feature_names_: list[str] | None = None
        self.model_path = Path(model_path) if model_path else None

    @classmethod
    def from_config(cls, config: dict[str, Any] | None = None) -> "IsolationForestBaseline":
        return cls(config=config)

    def _as_feature_frame(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
        if isinstance(X, pd.DataFrame):
            return X
        if isinstance(X, np.ndarray):
            return X
        raise TypeError("X must be a pandas DataFrame or numpy array")

    def fit(self, X: pd.DataFrame | np.ndarray, y: Any = None, **kwargs) -> "IsolationForestBaseline":
        """Fit the Isolation Forest on the training feature matrix."""
        X_arr = self._as_feature_frame(X)
        if isinstance(X_arr, pd.DataFrame):
            self.feature_names_ = list(X_arr.columns)
        else:
            self.feature_names_ = None

        self.model.fit(X_arr, y=y, **kwargs)
        self.is_fitted = True
        return self

    def score_samples(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return sklearn's raw score_samples values.

        These are higher for normal observations and lower for outliers.
        """
        if not self.is_fitted:
            raise ValueError("Model has not been fitted yet.")
        return self.model.score_samples(self._as_feature_frame(X))

    def anomaly_score(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return an anomaly score where larger values are more anomalous.

        We invert sklearn's native score_samples direction to make the output
        intuitive for evaluation and reporting.
        """
        return -self.score_samples(X)

    def decision_function(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return sklearn's raw decision function.

        Larger values mean more normal, and lower values mean more anomalous.
        """
        if not self.is_fitted:
            raise ValueError("Model has not been fitted yet.")
        return self.model.decision_function(self._as_feature_frame(X))

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return binary labels: -1 = anomaly, 1 = inlier."""
        if not self.is_fitted:
            raise ValueError("Model has not been fitted yet.")
        return self.model.predict(self._as_feature_frame(X))

    def save(self, path: str | Path) -> Path:
        """Persist the fitted model and metadata to disk."""
        output_dir = Path(path)
        output_dir.mkdir(parents=True, exist_ok=True)

        artifact = {
            "model": self.model,
            "feature_names": self.feature_names_,
            "config": self.config,
            "score_direction": "higher = more anomalous; computed as -score_samples()",
        }
        model_path = output_dir / "isolation_forest_model.joblib"
        joblib.dump(artifact, model_path)

        config_path = output_dir / "config.json"
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(self.config, f, indent=2, sort_keys=True)

        self.model_path = output_dir
        return output_dir

    @classmethod
    def load(cls, path: str | Path) -> "IsolationForestBaseline":
        """Load a saved model and restore its configuration."""
        artifact_path = Path(path)
        if artifact_path.is_dir():
            model_file = artifact_path / "isolation_forest_model.joblib"
        else:
            model_file = artifact_path

        with open(model_file, "rb") as f:
            artifact = joblib.load(f)

        model = cls(config=artifact.get("config", {}))
        model.model = artifact["model"]
        model.feature_names_ = artifact.get("feature_names")
        model.is_fitted = True
        model.model_path = artifact_path
        return model

    def save_validation_outputs(
        self,
        validation_df: pd.DataFrame,
        *,
        output_dir: str | Path,
        score_column: str = "anomaly_score",
        prediction_column: str = "isolation_forest_pred",
        raw_score_column: str = "raw_score_samples",
    ) -> dict[str, Path]:
        """Save prediction and score artifacts for validation evaluation."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving validation outputs.")

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        df = validation_df.copy()
        df[raw_score_column] = self.score_samples(df)
        df[score_column] = self.anomaly_score(df)
        df[prediction_column] = self.predict(df)

        prediction_path = output_path / "validation_predictions.csv"
        df.to_csv(prediction_path, index=False)

        score_path = output_path / "validation_anomaly_scores.csv"
        df[[raw_score_column, score_column, prediction_column]].to_csv(score_path, index=False)

        config_path = output_path / "config.json"
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(self.config, f, indent=2, sort_keys=True)

        return {"predictions": prediction_path, "scores": score_path, "config": config_path}


__all__ = ["IsolationForestBaseline"]
