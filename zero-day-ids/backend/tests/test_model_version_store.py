
from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from app.core.exceptions import AppException
from app.ml.checkpoint_manager import CheckpointCompatibilitySpec, CheckpointManager
from app.ml.continual_contracts import (
    VERSION_MANIFEST_SCHEMA_VERSION,
    ApprovalMetadata,
    ArtifactFileReference,
    EncoderCompatibilityMetadata,
    ModelLineageMetadata,
    ModelVersionManifest,
    PrototypeBankMetadata,
    RegisteredClassEntry,
    RegressionEvaluationReference,
    VersionMetadata,
)
from app.ml.experiment_registry import ExperimentConfig, FeatureSchemaMetadata
from app.ml.graph_dataset import NODE_FEATURE_COLUMNS
from app.ml.graph_transformer import GraphTransformerConfig
from app.ml.model_version_store import (
    PROTOTYPE_BANK_FILENAME,
    REGRESSION_REPORT_FILENAME,
    VERSION_MANIFEST_FILENAME,
    ModelVersionStore,
    compute_file_sha256,
    save_prototype_bank_artifact,
    validate_encoder_compatibility,
)
from app.ml.prototype_classifier import PrototypeBank
from app.services.preprocessing_service import NUMERIC_FEATURE_COLUMNS


def _iso_now() -> str:
    return datetime.now(UTC).isoformat()

def _edge_features() -> list[str]:
    return [*NUMERIC_FEATURE_COLUMNS, "protocol_TCP", "protocol___UNKNOWN__"]

def _make_bank(*, include_novel: bool = False) -> PrototypeBank:
    vecs = torch.eye(64, dtype=torch.float32)[: (3 if include_novel else 2)]
    if include_novel:
        return PrototypeBank(
            class_names=("Benign", "DoS", "Botnet"),
            prototypes=vecs,
            support_counts={"Benign": 10, "DoS": 10, "Botnet": 5},
            known_classes=("Benign", "DoS"),
            novel_classes=("Botnet",),
            embedding_dim=64,
        )
    return PrototypeBank(
        class_names=("Benign", "DoS"),
        prototypes=vecs,
        support_counts={"Benign": 10, "DoS": 10},
        known_classes=("Benign", "DoS"),
        novel_classes=(),
        embedding_dim=64,
    )

def _make_registry(*, include_novel: bool = False) -> tuple[RegisteredClassEntry, ...]:
    entries = [
        RegisteredClassEntry(
            class_id=0,
            class_name="Benign",
            normalized_name="benign",
            role="known",
            support_count=10,
            prototype_index=0,
        ),
        RegisteredClassEntry(
            class_id=1,
            class_name="DoS",
            normalized_name="dos",
            role="known",
            support_count=10,
            prototype_index=1,
        ),
    ]
    if include_novel:
        entries.append(
            RegisteredClassEntry(
                class_id=2,
                class_name="Botnet",
                normalized_name="botnet",
                role="novel",
                support_count=5,
                prototype_index=2,
                support_flow_ids=(101, 102, 103, 104, 105),
            )
        )
    return tuple(entries)

def _make_lineage(lineage_id: str = "lin_alpha", exp_id: str = "exp_m32_01") -> ModelLineageMetadata:
    return ModelLineageMetadata(
        lineage_id=lineage_id,
        base_experiment_id=exp_id,
        zero_day_protocol="strict_unseen",
        dataset_id=1,
        description="Baseline frozen SSL lineage",
        created_at=_iso_now(),
    )

def _make_encoder_compat(exp_id: str = "exp_m32_01") -> EncoderCompatibilityMetadata:
    edges = tuple(_edge_features())
    return EncoderCompatibilityMetadata(
        encoder_experiment_id=exp_id,
        checkpoint_filename="best.pt",
        checkpoint_sha256="a" * 64,
        embedding_dim=64,
        hidden_dim=64,
        edge_hidden_dim=64,
        proj_dim=64,
        num_layers=2,
        heads=4,
        node_feature_names=NODE_FEATURE_COLUMNS,
        edge_feature_names=edges,
        node_dim=len(NODE_FEATURE_COLUMNS),
        edge_dim=len(edges),
        zero_day_protocol="strict_unseen",
        withheld_attack_classes=("Botnet",),
        frozen=True,
    )

def _baseline_components(
    lineage_id: str = "lin_alpha",
    version_id: str = "v0001",
    version_number: int = 1,
) -> dict:
    return {
        "lineage": _make_lineage(lineage_id=lineage_id),
        "version": VersionMetadata(
            version_id=version_id,
            version_number=version_number,
            parent_version_id=None,
            adaptation_mode="initial_baseline",
            created_at=_iso_now(),
            created_by="ml_pipeline",
        ),
        "encoder_compatibility": _make_encoder_compat(),
        "prototype_bank": _make_bank(include_novel=False),
        "class_registry": _make_registry(include_novel=False),
        "approval": ApprovalMetadata(
            approval_status="APPROVED",
            reviewed=True,
            approved_by="sec_architect",
            approval_timestamp=_iso_now(),
            support_flow_count=20,
        ),
        "regression_evaluation": RegressionEvaluationReference(
            evaluated=False,
            decision="NOT_APPLICABLE",
            passed=True,
        ),
    }

def _incremental_components(
    lineage_id: str = "lin_alpha",
    version_id: str = "v0002",
    version_number: int = 2,
    parent_version_id: str = "v0001",
) -> dict:
    return {
        "lineage": _make_lineage(lineage_id=lineage_id),
        "version": VersionMetadata(
            version_id=version_id,
            version_number=version_number,
            parent_version_id=parent_version_id,
            adaptation_mode="incremental_prototype",
            added_class_name="Botnet",
            added_class_id=2,
            created_at=_iso_now(),
            created_by="soc_lead",
        ),
        "encoder_compatibility": _make_encoder_compat(),
        "prototype_bank": _make_bank(include_novel=True),
        "class_registry": _make_registry(include_novel=True),
        "approval": ApprovalMetadata(
            approval_status="APPROVED",
            reviewed=True,
            approved_by="soc_lead",
            approval_timestamp=_iso_now(),
            min_support_shots_enforced=5,
            support_flow_count=5,
            approval_note="Confirmed 5-shot Botnet flows.",
        ),
        "regression_evaluation": RegressionEvaluationReference(
            evaluated=True,
            decision="APPROVE",
            passed=True,
            threshold=0.72,
            evaluation_flow_count=200,
            old_macro_f1_drop=0.005,
            benign_attack_increase=0.0,
            new_class_recall=0.92,
        ),
        "regression_report_payload": {
            "decision": "APPROVE",
            "passed": True,
            "new_class_name": "Botnet",
            "old_macro_f1_drop": 0.005,
        },
    }

def test_valid_manifest_creation_deterministic_serialization_and_round_trip(tmp_path: Path) -> None:
    store = ModelVersionStore(base_dir=tmp_path)
    comps = _incremental_components()
    vdir, manifest = store.create_immutable_version(**comps)

    assert vdir == (tmp_path / "lin_alpha" / "v0002").resolve()
    assert (vdir / VERSION_MANIFEST_FILENAME).is_file()
    assert (vdir / PROTOTYPE_BANK_FILENAME).is_file()
    assert (vdir / REGRESSION_REPORT_FILENAME).is_file()
    assert not (tmp_path / "lin_alpha" / "active_manifest.json").exists()

    raw_json_a = manifest.to_canonical_json()
    raw_json_b = ModelVersionManifest.from_json(raw_json_a).to_canonical_json()
    assert raw_json_a == raw_json_b

    loaded_manifest, loaded_bank = store.load_verified_version("lin_alpha", "v0002")
    assert loaded_manifest == manifest
    assert loaded_manifest.manifest_schema_version == VERSION_MANIFEST_SCHEMA_VERSION
    assert loaded_manifest.version.added_class_name == "Botnet"
    assert loaded_manifest.regression_evaluation.decision == "APPROVE"
    assert loaded_manifest.prototype_bank.support_flow_ids_by_class["Botnet"] == (101, 102, 103, 104, 105)
    assert torch.equal(loaded_bank.prototypes, comps["prototype_bank"].prototypes)

def test_invalid_manifest_rejection(tmp_path: Path) -> None:
    dummy_ref = ArtifactFileReference(
        relative_path="prototype_bank.pt",
        sha256="b" * 64,
        size_bytes=128,
        artifact_type="prototype_bank",
        required=True,
    )
    bank_meta = PrototypeBankMetadata.from_prototype_bank(_make_bank(include_novel=True))

    with pytest.raises(ValidationError):
        PrototypeBankMetadata(
            embedding_dim=64,
            num_classes=2,
            class_names=("Benign", "UNKNOWN"),
            known_classes=("Benign", "UNKNOWN"),
            support_counts={"Benign": 5, "UNKNOWN": 5},
            total_support_flows=10,
        )

    with pytest.raises(ValidationError):
        ModelVersionManifest(
            lineage=_make_lineage(),
            version=VersionMetadata(
                version_id="v0002",
                version_number=2,
                parent_version_id="v0001",
                adaptation_mode="incremental_prototype",
                added_class_name="Botnet",
                created_at=_iso_now(),
            ),
            encoder_compatibility=_make_encoder_compat(),
            prototype_bank=bank_meta,
            regression_evaluation=RegressionEvaluationReference(
                evaluated=True,
                decision="APPROVE",
                passed=True,
            ),
            approval=ApprovalMetadata(
                approval_status="APPROVED",
                reviewed=True,
                approved_by="soc_lead",
                approval_timestamp=_iso_now(),
                support_flow_count=3,
            ),
            artifacts={"prototype_bank": dummy_ref},
        )

    with pytest.raises(ValidationError):
        ModelVersionManifest(
            lineage=_make_lineage(),
            version=VersionMetadata(
                version_id="v0001",
                version_number=1,
                adaptation_mode="initial_baseline",
                created_at=_iso_now(),
            ),
            encoder_compatibility=_make_encoder_compat(),
            prototype_bank=PrototypeBankMetadata.from_prototype_bank(_make_bank(include_novel=False)),
            regression_evaluation=RegressionEvaluationReference(
                evaluated=False,
                decision="NOT_APPLICABLE",
                passed=True,
            ),
            approval=ApprovalMetadata(
                approval_status="APPROVED",
                reviewed=True,
                approved_by="sec_architect",
                approval_timestamp=_iso_now(),
                support_flow_count=20,
            ),
            artifacts={"prototype_bank": dummy_ref},
            metadata={"api_key": "should-never-store"},
        )

    with pytest.raises(ValidationError):
        VersionMetadata(
            version_id="v0002",
            version_number=2,
            parent_version_id="v0002",
            adaptation_mode="incremental_prototype",
            added_class_name="Botnet",
            created_at=_iso_now(),
        )

def test_deterministic_version_numbering_and_overwrite_prevention(tmp_path: Path) -> None:
    store = ModelVersionStore(base_dir=tmp_path)
    assert store.list_versions("lin_alpha") == ()
    assert store.next_version_id("lin_alpha") == "v0001"

    store.create_staging_dir("lin_alpha", staging_id="incomplete_01")
    assert store.list_versions("lin_alpha") == ()
    assert store.next_version_id("lin_alpha") == "v0001"

    v1_path, _ = store.create_immutable_version(**_baseline_components("lin_alpha", "v0001", 1))
    assert store.list_versions("lin_alpha") == ("v0001",)
    assert store.next_version_id("lin_alpha") == "v0002"

    original_manifest_bytes = (v1_path / VERSION_MANIFEST_FILENAME).read_bytes()
    with pytest.raises(AppException) as exc_overwrite:
        store.create_immutable_version(**_baseline_components("lin_alpha", "v0001", 1))
    assert exc_overwrite.value.error_code == "VERSION_ALREADY_EXISTS"
    assert exc_overwrite.value.status_code == 409
    assert (v1_path / VERSION_MANIFEST_FILENAME).read_bytes() == original_manifest_bytes

    store.create_immutable_version(**_incremental_components("lin_alpha", "v0002", 2, "v0001"))
    assert store.list_versions("lin_alpha") == ("v0001", "v0002")
    assert store.next_version_id("lin_alpha") == "v0003"

def test_lineage_isolation(tmp_path: Path) -> None:
    store = ModelVersionStore(base_dir=tmp_path)
    store.create_immutable_version(**_baseline_components("lin_alpha", "v0001", 1))
    store.create_immutable_version(**_incremental_components("lin_alpha", "v0002", 2, "v0001"))
    store.create_immutable_version(**_baseline_components("lin_beta", "v0001", 1))

    assert store.list_versions("lin_alpha") == ("v0001", "v0002")
    assert store.list_versions("lin_beta") == ("v0001",)
    assert store.next_version_id("lin_alpha") == "v0003"
    assert store.next_version_id("lin_beta") == "v0002"

    with pytest.raises(AppException) as exc_lin:
        store.verify_directory_integrity(
            store.resolve_version_dir("lin_alpha", "v0001"),
            expected_lineage_id="lin_beta",
        )
    assert exc_lin.value.error_code == "INVALID_VERSION_MANIFEST"

def test_staging_creation_collision_incomplete_and_cleanup(tmp_path: Path) -> None:
    store = ModelVersionStore(base_dir=tmp_path)
    v1_path, _ = store.create_immutable_version(**_baseline_components("lin_alpha", "v0001", 1))

    sid, spath = store.create_staging_dir("lin_alpha", staging_id="run_01")
    assert sid == "run_01"
    assert spath.name == ".staging_run_01"
    assert store.list_staging_dirs("lin_alpha") == ("run_01",)
    assert store.list_versions("lin_alpha") == ("v0001",)

    with pytest.raises(AppException) as exc_col:
        store.create_staging_dir("lin_alpha", staging_id="run_01")
    assert exc_col.value.error_code == "STAGING_COLLISION"

    with pytest.raises(AppException) as exc_inc:
        store.validate_staging_dir("lin_alpha", "run_01")
    assert exc_inc.value.error_code == "INCOMPLETE_STAGING_DIR"

    comps = _incremental_components("lin_alpha", "v0002", 2, "v0001")
    cand_id, cand_dir, cand_manifest = store.prepare_staged_candidate(
        **comps,
        staging_id="run_complete",
    )
    assert cand_id == "run_complete"
    assert cand_dir.exists()
    assert store.validate_staging_dir("lin_alpha", "run_complete").manifest == cand_manifest
    assert store.list_versions("lin_alpha") == ("v0001",)

    old_time = time.time() - 3600
    os.utime(spath, (old_time, old_time))

    cleanup_res = store.cleanup_abandoned_staging_dirs(
        "lin_alpha",
        max_age_seconds=60.0,
        exclude_staging_ids={"run_complete"},
    )
    assert cleanup_res.removed_staging_dirs == (".staging_run_01",)
    assert cleanup_res.skipped_staging_dirs == (".staging_run_complete",)
    assert not spath.exists()
    assert cand_dir.exists()
    assert v1_path.exists()

    assert store.cleanup_staging_dir("lin_alpha", "run_complete") is True
    assert store.list_staging_dirs("lin_alpha") == ()
    assert store.list_versions("lin_alpha") == ("v0001",)

def test_path_traversal_rejection(tmp_path: Path) -> None:
    store = ModelVersionStore(base_dir=tmp_path)

    for bad_lineage in ("../outside", "a/b", "a\\b", ".staging_fake", ""):
        with pytest.raises(AppException) as exc_info:
            store.resolve_lineage_dir(bad_lineage)
        assert exc_info.value.error_code == "INVALID_VERSION_PATH"

    for bad_version in ("../v0001", "v0000", "v1", "v0001/extra", ".staging_1"):
        with pytest.raises(AppException) as exc_info:
            store.resolve_version_dir("lin_alpha", bad_version)
        assert exc_info.value.error_code == "INVALID_VERSION_PATH"

    vdir, _ = store.create_immutable_version(**_baseline_components("lin_alpha", "v0001", 1))
    manifest_file = vdir / VERSION_MANIFEST_FILENAME
    raw = json.loads(manifest_file.read_text(encoding="utf-8"))
    raw["artifacts"]["prototype_bank"]["relative_path"] = "../../escape.pt"
    manifest_file.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(AppException) as exc_trav:
        store.verify_directory_integrity(vdir, expected_lineage_id="lin_alpha", expected_version_id="v0001")
    assert exc_trav.value.error_code == "INVALID_VERSION_PATH"

def test_missing_artifact_and_sha256_corruption_detection(tmp_path: Path) -> None:
    store = ModelVersionStore(base_dir=tmp_path)
    vdir, _ = store.create_immutable_version(**_incremental_components("lin_alpha", "v0002", 2, "v0001"))

    report_path = vdir / REGRESSION_REPORT_FILENAME
    original_report = report_path.read_text(encoding="utf-8")
    report_path.write_text(original_report + " ", encoding="utf-8")

    with pytest.raises(AppException) as exc_corrupt:
        store.verify_directory_integrity(vdir, expected_lineage_id="lin_alpha", expected_version_id="v0002")
    assert exc_corrupt.value.error_code == "ARTIFACT_INTEGRITY_MISMATCH"

    report_path.write_text(original_report, encoding="utf-8")
    proto_path = vdir / PROTOTYPE_BANK_FILENAME
    proto_bytes = proto_path.read_bytes()
    proto_path.unlink()

    with pytest.raises(AppException) as exc_missing:
        store.verify_directory_integrity(vdir, expected_lineage_id="lin_alpha", expected_version_id="v0002")
    assert exc_missing.value.error_code == "MISSING_VERSION_ARTIFACT"

    proto_path.write_bytes(proto_bytes[:-1])
    with pytest.raises(AppException) as exc_proto_hash:
        store.verify_directory_integrity(vdir, expected_lineage_id="lin_alpha", expected_version_id="v0002")
    assert exc_proto_hash.value.error_code == "ARTIFACT_INTEGRITY_MISMATCH"

def test_prototype_metadata_consistency_enforcement(tmp_path: Path) -> None:
    store = ModelVersionStore(base_dir=tmp_path)
    vdir, _ = store.create_immutable_version(**_baseline_components("lin_alpha", "v0001", 1))

    altered_bank = PrototypeBank(
        class_names=("DoS", "Benign"),
        prototypes=torch.eye(64, dtype=torch.float32)[:2],
        support_counts={"DoS": 10, "Benign": 10},
        known_classes=("DoS", "Benign"),
        novel_classes=(),
        embedding_dim=64,
    )
    new_ref = save_prototype_bank_artifact(altered_bank, vdir / PROTOTYPE_BANK_FILENAME)
    manifest_file = vdir / VERSION_MANIFEST_FILENAME
    raw = json.loads(manifest_file.read_text(encoding="utf-8"))
    raw["artifacts"]["prototype_bank"] = new_ref.model_dump(mode="json")
    manifest_file.write_text(json.dumps(raw), encoding="utf-8")

    with pytest.raises(AppException) as exc_meta:
        store.verify_directory_integrity(vdir, expected_lineage_id="lin_alpha", expected_version_id="v0001")
    assert exc_meta.value.error_code == "PROTOTYPE_METADATA_MISMATCH"

def test_encoder_compatibility_validation_with_checkpoint_manager(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    manager = CheckpointManager(base_dir=ckpt_dir)

    edge_names = _edge_features()
    exp_cfg = ExperimentConfig(
        experiment_name="m32_frozen_ref",
        seed=42,
        dataset_id=1,
        graph_id=1,
        zero_day_protocol="strict_unseen",
        split_seed=42,
        withheld_attack_classes=["Botnet"],
    )
    schema = FeatureSchemaMetadata(
        node_feature_names=list(NODE_FEATURE_COLUMNS),
        edge_feature_names=edge_names,
        node_dim=len(NODE_FEATURE_COLUMNS),
        edge_dim=len(edge_names),
        scaler_type="standard",
        protocol_categories=["TCP", "__UNKNOWN__"],
        fitted_edge_count=50,
        fitted_node_count=5,
    )
    model_cfg = GraphTransformerConfig(
        node_dim=len(NODE_FEATURE_COLUMNS),
        edge_dim=len(edge_names),
        embedding_dim=64,
        hidden_dim=64,
        edge_hidden_dim=64,
        proj_dim=64,
        num_layers=2,
        heads=4,
    )

    ckpt_path = manager.save_checkpoint(
        experiment_id="exp_m32_01",
        filename="best.pt",
        config=exp_cfg,
        feature_schema=schema,
        epoch=5,
        global_step=50,
        model_state_dict={"dummy": torch.ones(2, 2)},
    )
    ckpt_sha, _ = compute_file_sha256(ckpt_path)
    payload = manager.load_checkpoint(experiment_id="exp_m32_01", filename="best.pt")

    compat = EncoderCompatibilityMetadata.from_checkpoint_payload(
        checkpoint_filename="best.pt",
        payload=payload,
        model_config=model_cfg,
        checkpoint_sha256=ckpt_sha,
    )
    spec = CheckpointCompatibilitySpec(
        node_feature_names=NODE_FEATURE_COLUMNS,
        edge_feature_names=tuple(edge_names),
        zero_day_protocol="strict_unseen",
        withheld_attack_classes=("Botnet",),
        experiment_id="exp_m32_01",
    )

    check = validate_encoder_compatibility(
        compat,
        model_config=model_cfg,
        checkpoint_payload=payload,
        compatibility_spec=spec,
        checkpoint_path=ckpt_path,
        expected_prototype_embedding_dim=64,
    )
    assert check.compatible is True
    assert check.mismatch_reasons == ()

    bad_model_cfg = GraphTransformerConfig(
        node_dim=len(NODE_FEATURE_COLUMNS),
        edge_dim=len(edge_names),
        embedding_dim=64,
        hidden_dim=32,
        edge_hidden_dim=64,
        proj_dim=64,
        num_layers=2,
        heads=4,
    )
    with pytest.raises(AppException) as exc_cfg:
        validate_encoder_compatibility(compat, model_config=bad_model_cfg)
    assert exc_cfg.value.error_code == "INCOMPATIBLE_ENCODER"

    bad_compat = compat.model_copy(update={"checkpoint_sha256": "0" * 64})
    with pytest.raises(AppException) as exc_sha:
        validate_encoder_compatibility(bad_compat, checkpoint_path=ckpt_path)
    assert exc_sha.value.error_code == "INCOMPATIBLE_ENCODER"

    store = ModelVersionStore(base_dir=tmp_path / "versions")
    comps = _baseline_components("lin_alpha", "v0001", 1)
    comps["encoder_compatibility"] = compat
    store.create_immutable_version(**comps)

    with pytest.raises(AppException) as exc_load_compat:
        store.load_verified_version(
            "lin_alpha",
            "v0001",
            model_config=bad_model_cfg,
            checkpoint_payload=payload,
            compatibility_spec=spec,
            checkpoint_path=ckpt_path,
        )
    assert exc_load_compat.value.error_code == "INCOMPATIBLE_ENCODER"
