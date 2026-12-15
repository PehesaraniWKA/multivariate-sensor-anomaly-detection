"""Helpers for freezing validation-selected experiment configurations."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


REQUIRED_POLICY_KEYS = {
    "normal_validation_percentile",
    "threshold",
    "min_anomalous_windows",
    "bridge_normal_windows",
    "cooldown_minutes",
}

TEST_POLICY_FIELDS = {
    "test_metrics",
    "test_recall",
    "test_f1",
    "test_used",
}


def save_selected_policy(
    output_dir: str | Path,
    *,
    model_name: str,
    policy: dict[str, Any],
    test_used_for_policy_selection: bool = False,
) -> Path:
    """Persist a selected policy and reject test-based policy selection."""
    missing = REQUIRED_POLICY_KEYS.difference(policy)
    if missing:
        raise ValueError(
            f"Selected policy is missing required fields: {sorted(missing)}"
        )
    if test_used_for_policy_selection:
        raise ValueError("Policy selection cannot use test-set performance.")

    forbidden = TEST_POLICY_FIELDS.intersection(policy)
    if forbidden:
        raise ValueError(
            f"Selected policy contains test-derived fields: {sorted(forbidden)}"
        )

    result = {
        "model_name": model_name,
        "selection_source": "validation",
        "test_used_for_policy_selection": False,
        **policy,
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "selected_policy.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path


def get_git_commit(root: str | Path) -> str | None:
    """Return the current short git commit, or None outside a usable repository."""
    root = Path(root)
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def save_experiment_registry(
    output_dir: str | Path,
    *,
    experiment_id: str,
    manifest: dict[str, Any],
    repo_root: str | Path | None = None,
) -> Path:
    """Save a frozen experiment manifest with repository and execution metadata."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "experiment_id": experiment_id,
        "git_commit": get_git_commit(repo_root) if repo_root is not None else None,
        **manifest,
    }
    path = output_dir / "experiment_registry.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path


__all__ = [
    "save_selected_policy",
    "save_experiment_registry",
    "get_git_commit",
]
