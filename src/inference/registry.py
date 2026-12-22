"""Load and validate frozen causal inference model metadata and artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from data.preprocessing import prepare_causal_time_series_split
from models.isolation_forest import IsolationForestBaseline
from models.lstm_autoencoder import LSTMAutoencoder


class ModelRegistryError(ValueError):
    """Raised when a configured frozen model is missing or incompatible."""


@dataclass(frozen=True)
class InferenceModelSpec:
    model_id: str
    display_name: str
    model_type: str
    version: str
    role: str
    artifact_path: Path
    threshold: float
    threshold_source: str
    raw_feature_schema: tuple[str, ...]
    model_feature_schema: tuple[str, ...]
    continuous_features: tuple[str, ...]
    state_features: tuple[str, ...]
    scaled_features: tuple[str, ...]
    scaler_parameters: dict[str, dict[str, float]]
    resampling_rule: str
    max_contiguous_gap_seconds: float
    window_size: int
    stride: int
    alarm_policy: dict[str, Any]
    training_dataset_version: str
    evaluation_protocol: str
    known_limitations: str
    model_config: dict[str, Any]
    threshold_metadata: dict[str, Any]


@dataclass
class LoadedModelArtifacts:
    """Trusted, local fitted objects used by the inference pipeline."""

    model: IsolationForestBaseline | LSTMAutoencoder
    temporal_scaler: Any | None = None
    temporal_feature_schema: tuple[str, ...] = ()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ModelRegistryError(f"Required model metadata is missing: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ModelRegistryError(f"Could not read model metadata {path}: {error}") from error
    if not isinstance(value, dict):
        raise ModelRegistryError(f"Model metadata must be a JSON object: {path}")
    return value


def _resolve_artifact(root: Path, relative_path: str) -> Path:
    artifact = (root / relative_path).resolve()
    if not artifact.is_relative_to(root.resolve()):
        raise ModelRegistryError(
            f"Model artifact path must remain inside the project: {relative_path}"
        )
    if not artifact.is_dir():
        raise ModelRegistryError(f"Model artifact directory is missing: {artifact}")
    return artifact


def _threshold_for_entry(
    entry: dict[str, Any],
    artifact_path: Path,
    shared_thresholds: dict[str, float],
) -> tuple[float, dict[str, Any]]:
    source = str(entry["threshold_source"])
    if source.startswith("artifact:"):
        filename = source.partition(":")[2]
        metadata = _read_json(artifact_path / filename)
        threshold = metadata.get("threshold")
    elif source == "causal_alarm_policy_config.json":
        model_name = (
            "LSTM Autoencoder"
            if entry["model_id"] == "causal_lstm_v1"
            else str(entry["display_name"]).split(" ·", maxsplit=1)[0]
        )
        threshold = shared_thresholds.get(model_name)
        metadata = {
            "threshold": threshold,
            "source": source,
            "percentile": 99.0,
            "test_scores_used": False,
        }
    else:
        raise ModelRegistryError(f"Unsupported threshold source: {source}")

    try:
        value = float(threshold)
    except (TypeError, ValueError) as error:
        raise ModelRegistryError(
            f"Threshold is missing or invalid for {entry['model_id']}."
        ) from error
    if not np.isfinite(value):
        raise ModelRegistryError(f"Threshold is non-finite for {entry['model_id']}.")
    return value, metadata


def load_inference_registry(
    repo_root: str | Path | None = None,
) -> dict[str, InferenceModelSpec]:
    """Build model entries from a manifest and verified saved causal artifacts."""
    root = (
        Path(repo_root).resolve()
        if repo_root is not None
        else Path(__file__).resolve().parents[2]
    )
    manifest = _read_json(root / "configs" / "inference_models.json")
    preprocessing = _read_json(
        root / "results" / "metrics" / "causal_v1" / "causal_preprocessing_metadata.json"
    )
    policy = _read_json(
        root / "results" / "metrics" / "causal_v1" / "causal_alarm_policy_config.json"
    )
    processing_config = preprocessing.get("scaling")
    policy_values = {
        "threshold_percentile": float(
            policy["threshold_calibration"]["reference_percentile"]
        ),
        "window_size": int(policy["window_size_observations"]),
        "stride": int(policy["stride_observations"]),
        "recording_gap_break_seconds": float(policy["recording_gap_break_seconds"]),
        "min_anomalous_windows": int(policy["persistence_consecutive_anomalous_windows"]),
        "bridge_normal_windows": int(policy["bridge_normal_windows"]),
        "cooldown_minutes": float(policy["cooldown_minutes"]),
        "warning_horizon_minutes": float(policy["warning_horizon_minutes"]),
    }
    threshold_values = policy["threshold_calibration"]["numerical_thresholds_by_model"]
    if not isinstance(processing_config, dict):
        raise ModelRegistryError("Causal preprocessing metadata has no scaling object.")
    raw_feature_schema = tuple(
        processing_config["scaled_features"] + processing_config["unscaled_state_features"]
    )
    continuous_features = tuple(processing_config["scaled_features"])
    state_features = tuple(processing_config["state_features"])
    scaler_parameters = {
        feature: {
            "mean": float(values["mean"]),
            "scale": float(values["scale"]),
        }
        for feature, values in processing_config["scaler_parameters"].items()
    }
    resampling_rule = str(processing_config["resampling_rule"])
    max_gap = float(processing_config["max_contiguous_gap_seconds"])
    if max_gap != policy_values["recording_gap_break_seconds"]:
        raise ModelRegistryError(
            "Preprocessing and alarm-policy recording-gap settings do not match."
        )

    registry: dict[str, InferenceModelSpec] = {}
    for entry in manifest.get("models", []):
        model_id = str(entry["model_id"])
        artifact_path = _resolve_artifact(root, str(entry["artifact_path"]))
        model_type = str(entry["model_type"])
        if model_type not in {
            "isolation_forest",
            "temporal_isolation_forest",
            "lstm_autoencoder",
        }:
            raise ModelRegistryError(
                f"Unsupported model type {model_type!r} for {model_id}."
            )

        model_config = _read_json(artifact_path / "config.json")
        if model_type == "lstm_autoencoder":
            raw_schema = tuple(model_config.get("feature_columns", ()))
            model_schema = raw_schema
            prep_config = model_config.get("preprocessing_settings", {})
            saved_scaler = prep_config.get("scaler_parameters", {})
            saved_continuous = tuple(prep_config.get("scaled_features", ()))
            saved_states = tuple(prep_config.get("state_features", ()))
            if raw_schema != raw_feature_schema:
                raise ModelRegistryError(
                    f"Feature order in {artifact_path} differs from causal preprocessing."
                )
            if saved_scaler and saved_scaler != scaler_parameters:
                raise ModelRegistryError(
                    f"Frozen scaler parameters in {artifact_path} do not match causal-v1."
                )
            if saved_continuous and saved_continuous != continuous_features:
                raise ModelRegistryError(
                    f"Scaled feature schema in {artifact_path} is incompatible."
                )
            if saved_states and saved_states != state_features:
                raise ModelRegistryError(
                    f"State feature schema in {artifact_path} is incompatible."
                )
            window_size = int(model_config["window_size"])
            stride = int(model_config["stride"])
        else:
            experiment_metadata = _read_json(
                artifact_path / (
                    "experiment_metadata.json"
                    if model_type == "isolation_forest"
                    else "experiment_registry.json"
                )
            )
            raw_schema = tuple(
                experiment_metadata.get("feature_columns", raw_feature_schema)
            )
            if raw_schema != raw_feature_schema:
                raise ModelRegistryError(
                    f"Feature order in {artifact_path} differs from causal preprocessing."
                )
            if model_type == "temporal_isolation_forest":
                scaler_path = artifact_path / "temporal_feature_scaler.joblib"
                if not scaler_path.is_file():
                    raise ModelRegistryError(
                        f"Temporal scaler artifact is missing: {scaler_path}"
                    )
                scaler_artifact = joblib.load(scaler_path)
                model_schema = tuple(scaler_artifact.get("feature_names", ()))
                if not model_schema:
                    raise ModelRegistryError(
                        f"Temporal feature schema is missing from {scaler_path}."
                    )
            else:
                model_schema = raw_schema
            window_size = int(experiment_metadata["window_size"])
            stride = int(experiment_metadata["stride"])

        threshold, threshold_metadata = _threshold_for_entry(
            entry,
            artifact_path,
            threshold_values,
        )
        if str(entry["threshold_source"]).startswith("artifact:"):
            for key, policy_key in (
                ("normal_validation_percentile", "threshold_percentile"),
                ("min_anomalous_windows", "min_anomalous_windows"),
                ("bridge_normal_windows", "bridge_normal_windows"),
                ("cooldown_minutes", "cooldown_minutes"),
            ):
                if key in threshold_metadata and not np.isclose(
                    float(threshold_metadata[key]),
                    float(policy_values[policy_key]),
                ):
                    raise ModelRegistryError(
                        f"Saved {key} for {model_id} differs from the matched policy."
                    )
        if model_id in registry:
            raise ModelRegistryError(f"Duplicate model ID in registry: {model_id}")
        alarm_policy = {
            **policy_values,
            "threshold": threshold,
            "threshold_source": str(entry["threshold_source"]),
            "notification_timestamp": policy.get("notification_timestamp"),
            "test_used_for_policy_selection": False,
        }
        if (
            window_size != policy_values["window_size"]
            or stride != policy_values["stride"]
        ):
            raise ModelRegistryError(
                f"Window settings in {artifact_path} differ from the frozen policy."
            )
        registry[model_id] = InferenceModelSpec(
            model_id=model_id,
            display_name=str(entry["display_name"]),
            model_type=model_type,
            version=str(model_config.get("run_name", "causal_v1")),
            role=str(entry["role"]),
            artifact_path=artifact_path,
            threshold=threshold,
            threshold_source=str(entry["threshold_source"]),
            raw_feature_schema=raw_schema,
            model_feature_schema=model_schema,
            continuous_features=continuous_features,
            state_features=state_features,
            scaled_features=continuous_features,
            scaler_parameters=scaler_parameters,
            resampling_rule=resampling_rule,
            max_contiguous_gap_seconds=max_gap,
            window_size=window_size,
            stride=stride,
            alarm_policy=alarm_policy,
            training_dataset_version="processed_causal_v1",
            evaluation_protocol=(
                "Chronological causal-v1 split; threshold calibrated on "
                "failure-free validation scores at p99; 60-observation windows, "
                "stride 6, one-hit persistence, one-window bridging, five-minute "
                "cooldown. Test results are retrospective/exploratory."
            ),
            known_limitations=str(entry["known_limitations"]),
            model_config=model_config,
            threshold_metadata=threshold_metadata,
        )
    if not registry:
        raise ModelRegistryError("Inference model registry contains no models.")
    return registry


def load_inference_model(
    spec: InferenceModelSpec,
) -> LoadedModelArtifacts:
    """Load a trusted local artifact and verify its saved feature dimensions."""
    if spec.model_type in {"isolation_forest", "temporal_isolation_forest"}:
        model = IsolationForestBaseline.load(spec.artifact_path)
        model.model.set_params(n_jobs=1)
        if list(model.feature_names_ or []) != list(spec.model_feature_schema):
            raise ModelRegistryError(
                f"Saved Isolation Forest feature names do not match {spec.model_id}."
            )
        if spec.model_type == "temporal_isolation_forest":
            scaler_path = spec.artifact_path / "temporal_feature_scaler.joblib"
            if not scaler_path.is_file():
                raise ModelRegistryError(
                    f"Temporal scaler artifact is missing: {scaler_path}"
                )
            scaler_artifact = joblib.load(scaler_path)
            scaler = scaler_artifact.get("scaler")
            feature_schema = tuple(scaler_artifact.get("feature_names", ()))
            if scaler is None or not feature_schema:
                raise ModelRegistryError(
                    f"Temporal scaler artifact is incompatible: {scaler_path}"
                )
            if int(getattr(scaler, "n_features_in_", -1)) != len(feature_schema):
                raise ModelRegistryError("Temporal scaler feature count is inconsistent.")
            if int(getattr(model.model, "n_features_in_", -1)) != len(feature_schema):
                raise ModelRegistryError("Temporal model feature count is inconsistent.")
            return LoadedModelArtifacts(model, scaler, feature_schema)
        return LoadedModelArtifacts(model)

    if spec.model_type == "lstm_autoencoder":
        model = LSTMAutoencoder.load(spec.artifact_path)
        if int(model.config["input_dim"]) != len(spec.model_feature_schema):
            raise ModelRegistryError(
                f"LSTM input dimension is incompatible with {spec.model_id}."
            )
        if tuple(model.config["feature_columns"]) != spec.raw_feature_schema:
            raise ModelRegistryError(
                f"LSTM feature order is incompatible with {spec.model_id}."
            )
        return LoadedModelArtifacts(model)
    raise ModelRegistryError(f"Unsupported model type: {spec.model_type}")
