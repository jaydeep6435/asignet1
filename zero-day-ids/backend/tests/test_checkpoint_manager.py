
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from app.core.exceptions import AppException
from app.ml.checkpoint_manager import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointCompatibilitySpec,
    CheckpointManager,
)
from app.ml.experiment_registry import (
    ExperimentConfig,
    FeatureSchemaMetadata,
    set_global_seed,
)
from app.ml.graph_dataset import NODE_FEATURE_COLUMNS
from app.services.preprocessing_service import NUMERIC_FEATURE_COLUMNS


def _make_config() -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="ckpt_test",
        seed=42,
        dataset_id=1,
        graph_id=1,
        zero_day_protocol="strict_unseen",
        split_seed=42,
        withheld_attack_classes=["ZeroDayAttack"],
    )

def _make_schema() -> FeatureSchemaMetadata:
    edge_names = [*NUMERIC_FEATURE_COLUMNS, "protocol_TCP", "protocol___UNKNOWN__"]
    return FeatureSchemaMetadata(
        node_feature_names=list(NODE_FEATURE_COLUMNS),
        edge_feature_names=edge_names,
        node_dim=len(NODE_FEATURE_COLUMNS),
        edge_dim=len(edge_names),
        scaler_type="standard",
        protocol_categories=["TCP", "__UNKNOWN__"],
        fitted_edge_count=50,
        fitted_node_count=5,
    )

def test_checkpoint_roundtrip_and_rng_restoration(tmp_path: Path) -> None:
    manager = CheckpointManager(base_dir=tmp_path)
    cfg = _make_config()
    schema = _make_schema()

    set_global_seed(2026)
    dummy_model_state = {"encoder.weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]])}
    dummy_opt_state = {"step": 10, "lr": 1e-3}
    dummy_sched_state = {"last_epoch": 2}

    saved_path = manager.save_checkpoint(
        experiment_id="exp_ckpt_01",
        filename="epoch_0002.pt",
        config=cfg,
        feature_schema=schema,
        epoch=2,
        global_step=20,
        model_state_dict=dummy_model_state,
        optimizer_state_dict=dummy_opt_state,
        scheduler_state_dict=dummy_sched_state,
        pretrain_edge_count=50,
        metrics={"pairs": 40},
    )
    assert saved_path.exists()
    assert manager.list_checkpoints("exp_ckpt_01") == ["epoch_0002.pt"]

    expected_next = (
        random.random(),
        float(np.random.rand()),
        float(torch.rand(1).item()),
    )

    _ = (random.random(), np.random.rand(), torch.rand(1))

    compat = CheckpointCompatibilitySpec(
        node_feature_names=tuple(schema.node_feature_names),
        edge_feature_names=tuple(schema.edge_feature_names),
        zero_day_protocol="strict_unseen",
        withheld_attack_classes=("ZeroDayAttack",),
        experiment_id="exp_ckpt_01",
    )
    loaded = manager.load_checkpoint(
        experiment_id="exp_ckpt_01",
        filename="epoch_0002.pt",
        compatibility=compat,
        restore_rng=True,
    )

    assert loaded["schema_version"] == CHECKPOINT_SCHEMA_VERSION
    assert loaded["epoch"] == 2
    assert loaded["global_step"] == 20
    assert torch.equal(loaded["model_state_dict"]["encoder.weight"], dummy_model_state["encoder.weight"])
    assert loaded["optimizer_state_dict"] == dummy_opt_state
    assert loaded["scheduler_state_dict"] == dummy_sched_state

    restored_next = (
        random.random(),
        float(np.random.rand()),
        float(torch.rand(1).item()),
    )
    assert restored_next == expected_next

def test_atomic_checkpoint_save_preserves_existing_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = CheckpointManager(base_dir=tmp_path)
    cfg = _make_config()
    schema = _make_schema()

    manager.save_checkpoint(
        experiment_id="exp_atomic",
        filename="last.pt",
        config=cfg,
        feature_schema=schema,
        epoch=1,
        global_step=10,
        model_state_dict={"w": torch.tensor([1.0])},
    )

    def _fail_replace(src: Path | str, dst: Path | str) -> None:
        raise OSError("Simulated disk failure")

    monkeypatch.setattr(os, "replace", _fail_replace)

    with pytest.raises(AppException) as exc_info:
        manager.save_checkpoint(
            experiment_id="exp_atomic",
            filename="last.pt",
            config=cfg,
            feature_schema=schema,
            epoch=2,
            global_step=20,
            model_state_dict={"w": torch.tensor([2.0])},
        )
    assert exc_info.value.error_code == "CHECKPOINT_SAVE_FAILED"

    exp_dir = tmp_path / "exp_atomic"
    assert [p.name for p in exp_dir.iterdir()] == ["last.pt"]

    monkeypatch.undo()
    loaded = manager.load_checkpoint(experiment_id="exp_atomic", filename="last.pt")
    assert loaded["epoch"] == 1
    assert torch.equal(loaded["model_state_dict"]["w"], torch.tensor([1.0]))

def test_checkpoint_compatibility_and_corruption_rejections(tmp_path: Path) -> None:
    manager = CheckpointManager(base_dir=tmp_path)
    cfg = _make_config()
    schema = _make_schema()

    manager.save_checkpoint(
        experiment_id="exp_compat",
        filename="best.pt",
        config=cfg,
        feature_schema=schema,
        epoch=1,
        global_step=5,
        model_state_dict={"w": torch.tensor([1.0])},
    )

    bad_schema_compat = CheckpointCompatibilitySpec(
        node_feature_names=tuple(schema.node_feature_names),
        edge_feature_names=("wrong_feature",),
        zero_day_protocol="strict_unseen",
        withheld_attack_classes=("ZeroDayAttack",),
    )
    with pytest.raises(AppException) as exc_schema:
        manager.load_checkpoint(
            experiment_id="exp_compat",
            filename="best.pt",
            compatibility=bad_schema_compat,
        )
    assert exc_schema.value.error_code == "INCOMPATIBLE_CHECKPOINT_SCHEMA"

    bad_split_compat = CheckpointCompatibilitySpec(
        node_feature_names=tuple(schema.node_feature_names),
        edge_feature_names=tuple(schema.edge_feature_names),
        zero_day_protocol="unlabeled_exposure",
        withheld_attack_classes=("ZeroDayAttack",),
    )
    with pytest.raises(AppException) as exc_split:
        manager.load_checkpoint(
            experiment_id="exp_compat",
            filename="best.pt",
            compatibility=bad_split_compat,
        )
    assert exc_split.value.error_code == "INCOMPATIBLE_CHECKPOINT_SPLIT"

    corrupt_path = tmp_path / "exp_compat" / "corrupt.pt"
    corrupt_path.write_text("not a valid torch file", encoding="utf-8")
    with pytest.raises(AppException) as exc_corrupt:
        manager.load_checkpoint(experiment_id="exp_compat", filename="corrupt.pt")
    assert exc_corrupt.value.error_code == "CORRUPT_CHECKPOINT"

    bad_ver_path = tmp_path / "exp_compat" / "old_ver.pt"
    torch.save({"schema_version": "0.1"}, bad_ver_path)
    with pytest.raises(AppException) as exc_ver:
        manager.load_checkpoint(experiment_id="exp_compat", filename="old_ver.pt")
    assert exc_ver.value.error_code == "INCOMPATIBLE_CHECKPOINT_VERSION"

def test_checkpoint_path_traversal_protection(tmp_path: Path) -> None:
    manager = CheckpointManager(base_dir=tmp_path)
    cfg = _make_config()
    schema = _make_schema()

    for bad_exp in ("../outside", "a/b", "a\\b"):
        with pytest.raises(AppException) as exc_info:
            manager.save_checkpoint(
                experiment_id=bad_exp,
                filename="last.pt",
                config=cfg,
                feature_schema=schema,
                epoch=0,
                global_step=0,
                model_state_dict={},
            )
        assert exc_info.value.error_code == "INVALID_CHECKPOINT_PATH"

    for bad_file in ("../escape.pt", "sub/last.pt", "not_a_pt.txt", "C:\\evil.pt"):
        with pytest.raises(AppException) as exc_info:
            manager.load_checkpoint(experiment_id="exp_ok", filename=bad_file)
        assert exc_info.value.error_code == "INVALID_CHECKPOINT_PATH"

def test_checkpoint_restore_rng_false_and_none_and_corrupt_rng_state(tmp_path: Path) -> None:
    manager = CheckpointManager(base_dir=tmp_path)
    cfg = _make_config()
    schema = _make_schema()

    set_global_seed(100)
    manager.save_checkpoint(
        experiment_id="exp_rng_opts",
        filename="with_rng.pt",
        config=cfg,
        feature_schema=schema,
        epoch=1,
        global_step=1,
        model_state_dict={"w": torch.tensor([1.0])},
        include_rng_state=True,
    )

    set_global_seed(999)
    expected_999 = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))

    set_global_seed(999)
    manager.load_checkpoint(
        experiment_id="exp_rng_opts",
        filename="with_rng.pt",
        restore_rng=False,
    )
    actual_999 = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    assert actual_999 == expected_999

    manager.save_checkpoint(
        experiment_id="exp_rng_opts",
        filename="no_rng.pt",
        config=cfg,
        feature_schema=schema,
        epoch=1,
        global_step=1,
        model_state_dict={"w": torch.tensor([1.0])},
        include_rng_state=False,
    )
    set_global_seed(999)
    loaded_no_rng = manager.load_checkpoint(
        experiment_id="exp_rng_opts",
        filename="no_rng.pt",
        restore_rng=True,
    )
    assert loaded_no_rng["rng_state"] is None
    assert (random.random(), float(np.random.rand()), float(torch.rand(1).item())) == expected_999

    corrupt_rng_path = tmp_path / "exp_rng_opts" / "bad_rng.pt"
    payload = torch.load(tmp_path / "exp_rng_opts" / "with_rng.pt", map_location="cpu", weights_only=True)
    payload["rng_state"] = {"python": "invalid"}
    torch.save(payload, corrupt_rng_path)

    with pytest.raises(AppException) as exc_rng:
        manager.load_checkpoint(
            experiment_id="exp_rng_opts",
            filename="bad_rng.pt",
            restore_rng=True,
        )
    assert exc_rng.value.error_code == "CORRUPT_CHECKPOINT_RNG_STATE"
