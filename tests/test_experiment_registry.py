import json

import pytest

from evaluation.experiment_registry import (
    save_experiment_registry,
    save_selected_policy,
)


def test_save_selected_policy_freezes_validation_policy(tmp_path):
    policy = {
        "normal_validation_percentile": 99.0,
        "threshold": 0.6030859059,
        "min_anomalous_windows": 1,
        "bridge_normal_windows": 1,
        "cooldown_minutes": 5.0,
    }

    path = save_selected_policy(
        tmp_path,
        model_name="Isolation Forest",
        policy=policy,
        test_used_for_policy_selection=False,
    )

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["selection_source"] == "validation"
    assert saved["test_used_for_policy_selection"] is False
    assert saved["threshold"] == policy["threshold"]


def test_save_selected_policy_rejects_test_based_selection(tmp_path):
    with pytest.raises(ValueError, match="test-set"):
        save_selected_policy(
            tmp_path,
            model_name="Test model",
            policy={
                "normal_validation_percentile": 99.0,
                "threshold": 1.0,
                "min_anomalous_windows": 1,
                "bridge_normal_windows": 1,
                "cooldown_minutes": 5.0,
            },
            test_used_for_policy_selection=True,
        )


def test_save_selected_policy_rejects_test_derived_fields(tmp_path):
    with pytest.raises(ValueError, match="test-derived"):
        save_selected_policy(
            tmp_path,
            model_name="Test model",
            policy={
                "normal_validation_percentile": 99.0,
                "threshold": 1.0,
                "min_anomalous_windows": 1,
                "bridge_normal_windows": 1,
                "cooldown_minutes": 5.0,
                "test_recall": 0.70,
            },
        )


def test_save_experiment_registry(tmp_path):
    path = save_experiment_registry(
        tmp_path,
        experiment_id="test-experiment",
        manifest={"test_used_for_policy_selection": False},
    )

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["experiment_id"] == "test-experiment"
    assert saved["test_used_for_policy_selection"] is False
