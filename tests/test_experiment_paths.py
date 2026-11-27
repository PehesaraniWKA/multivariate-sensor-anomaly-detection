from pathlib import Path

import pytest

from data.experiment_paths import resolve_experiment_paths


def test_baseline_paths_preserve_existing_layout():
    root = Path("C:\\project")

    paths = resolve_experiment_paths(root, "baseline")

    assert paths.processed_dir == root / "data" / "processed"
    assert paths.metrics_dir == root / "results" / "metrics"
    assert paths.model_dir == root / "models" / "lstm_autoencoder"


def test_named_experiment_paths_are_isolated():
    root = Path("C:\\project")

    paths = resolve_experiment_paths(root, "mixed_scaling")

    assert paths.processed_dir == root / "data" / "processed_mixed_scaling"
    assert paths.metrics_dir == root / "results" / "metrics" / "mixed_scaling"
    assert paths.model_dir == root / "models" / "lstm_autoencoder_mixed_scaling"


@pytest.mark.parametrize("run_name", ["../baseline", "mixed/scaling", ""])
def test_experiment_name_rejects_path_traversal(run_name):
    with pytest.raises(ValueError, match="run_name"):
        resolve_experiment_paths(Path("C:\\project"), run_name)
