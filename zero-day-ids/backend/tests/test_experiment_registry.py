
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from app.core.exceptions import AppException
from app.ml.augmentations import AugmentationConfig
from app.ml.experiment_registry import (
    ExperimentConfig,
    ExperimentRegistry,
    FeatureSchemaMetadata,
    set_global_seed,
)
from app.ml.graph_dataset import NODE_FEATURE_COLUMNS
from app.services.preprocessing_service import NUMERIC_FEATURE_COLUMNS


def _make_config(name: str = "ssl_baseline") -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name=name,
        seed=123,
        dataset_id=1,
        graph_id=2,
        zero_day_protocol="strict_unseen",
        split_seed=99,
        withheld_attack_classes=["ZeroDayAttack"],
        augmentation=AugmentationConfig(edge_dropout_p=0.15, edge_feature_mask_p=0.2),
        hyperparameters={"batch_size": 256, "epochs": 10},
    )

def _make_feature_schema() -> FeatureSchemaMetadata:
    edge_names = [*NUMERIC_FEATURE_COLUMNS, "protocol_TCP", "protocol___UNKNOWN__"]
    return FeatureSchemaMetadata(
        node_feature_names=list(NODE_FEATURE_COLUMNS),
        edge_feature_names=edge_names,
        node_dim=len(NODE_FEATURE_COLUMNS),
        edge_dim=len(edge_names),
        scaler_type="standard",
        protocol_categories=["TCP", "__UNKNOWN__"],
        fitted_edge_count=100,
        fitted_node_count=10,
    )

def test_experiment_config_validation() -> None:
    with pytest.raises(ValidationError):
        ExperimentConfig(
            experiment_name="   ",
            dataset_id=1,
            graph_id=1,
            zero_day_protocol="strict_unseen",
        )

    with pytest.raises(ValidationError):
        ExperimentConfig(
            experiment_name="bad_aug",
            dataset_id=1,
            graph_id=1,
            zero_day_protocol="strict_unseen",
            augmentation=AugmentationConfig(edge_dropout_p=1.0),
        )

def test_set_global_seed_determinism() -> None:
    set_global_seed(777)
    seq_a = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))

    set_global_seed(777)
    seq_b = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))

    assert seq_a == seq_b

def test_experiment_registry_isolation_and_persistence(tmp_path: Path) -> None:
    registry = ExperimentRegistry(base_dir=tmp_path)
    config = _make_config("m31_smoke")
    schema = _make_feature_schema()

    exp_id = registry.create_experiment(
        config,
        feature_schema=schema,
        split_counts={"pretrain": 60, "train": 40, "val": 10},
        experiment_id="exp_m31_001",
    )
    assert exp_id == "exp_m31_001"

    run_dir = registry.get_run_dir(exp_id)
    assert (run_dir / "config.json").exists()
    assert (run_dir / "dataset_manifest.json").exists()
    assert (run_dir / "preprocessor_meta.json").exists()
    assert (run_dir / "summary.json").exists()
    assert (run_dir / "metrics.jsonl").exists()

    loaded_cfg = registry.load_config(exp_id)
    assert loaded_cfg == config

    loaded_schema = registry.load_feature_schema(exp_id)
    assert loaded_schema == schema

    manifest = json.loads((run_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    assert manifest["zero_day_protocol"] == "strict_unseen"
    assert manifest["withheld_attack_classes"] == ["ZeroDayAttack"]
    assert "torch" in manifest["environment"]
    assert "torch_geometric" in manifest["environment"]

    registry.log_metrics(exp_id, step=1, epoch=0, metrics={"pairs": 42})
    registry.update_status(exp_id, "completed", metadata={"total_steps": 1})

    metrics = registry.read_metrics(exp_id)
    assert len(metrics) == 1
    assert metrics[0]["metrics"] == {"pairs": 42}

    summary = registry.load_summary(exp_id)
    assert summary["status"] == "completed"
    assert summary["metadata"]["total_steps"] == 1

def test_experiment_registry_duplicate_and_path_traversal_protection(tmp_path: Path) -> None:
    registry = ExperimentRegistry(base_dir=tmp_path)
    config = _make_config()

    registry.create_experiment(config, experiment_id="exp_dup")
    with pytest.raises(AppException) as dup_exc:
        registry.create_experiment(config, experiment_id="exp_dup")
    assert dup_exc.value.error_code == "EXPERIMENT_ALREADY_EXISTS"

    for bad_id in ("../escape", "a/b", "a\\b", ".."):
        with pytest.raises(AppException) as exc_info:
            registry.get_run_dir(bad_id)
        assert exc_info.value.error_code == "INVALID_EXPERIMENT_ID"
