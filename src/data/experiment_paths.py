"""Path layout for isolated preprocessing/modeling experiment runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


@dataclass(frozen=True)
class ExperimentPaths:
    processed_dir: Path
    metrics_dir: Path
    model_dir: Path
    figures_dir: Path
    tensorboard_dir: Path


def resolve_experiment_paths(
    root: str | Path,
    run_name: str,
    *,
    baseline_processed_dir: str | Path = "data/processed",
) -> ExperimentPaths:
    """Resolve artifact paths while preserving the original baseline layout."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run_name):
        raise ValueError("run_name must contain only letters, numbers, '_' or '-'.")

    root_path = Path(root)
    if run_name == "baseline":
        return ExperimentPaths(
            processed_dir=root_path / baseline_processed_dir,
            metrics_dir=root_path / "results" / "metrics",
            model_dir=root_path / "models" / "lstm_autoencoder",
            figures_dir=root_path / "results" / "figures" / "lstm",
            tensorboard_dir=root_path / "results" / "tensorboard",
        )

    return ExperimentPaths(
        processed_dir=root_path / "data" / f"processed_{run_name}",
        metrics_dir=root_path / "results" / "metrics" / run_name,
        model_dir=root_path / "models" / f"lstm_autoencoder_{run_name}",
        figures_dir=root_path / "results" / "figures" / "lstm" / run_name,
        tensorboard_dir=root_path / "results" / "tensorboard" / run_name,
    )
