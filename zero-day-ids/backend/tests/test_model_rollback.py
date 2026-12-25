
from __future__ import annotations

import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import torch
from pydantic import ValidationError

from app.ml.checkpoint_manager import CheckpointCompatibilitySpec, CheckpointManager
from app.ml.continual_contracts import (
    ApprovalMetadata,
    EncoderCompatibilityMetadata,
    ModelLineageMetadata,
    PromotionApprovalRecord,
    RecoveryAuthorizationRecord,
    RegisteredClassEntry,
    RegressionEvaluationReference,
    RollbackAuditRecord,
    RollbackAuthorizationRecord,
    VersionMetadata,
)
from app.ml.experiment_registry import ExperimentConfig, FeatureSchemaMetadata
from app.ml.graph_dataset import NODE_FEATURE_COLUMNS
from app.ml.graph_transformer import GraphTransformerConfig
from app.ml.model_promoter import (
    load_active_manifest,
    promote_staged_candidate,
)
from app.ml.model_rollback import (
    ROLLBACK_AUDIT_FILENAME,
    activate_recovered_version,
    audit_inactive_versions,
    read_rollback_audit_records,
    rollback_active_version,
)
from app.ml.model_version_store import (
    PROTOTYPE_BANK_FILENAME,
    VERSION_MANIFEST_FILENAME,
    ModelVersionStore,
    compute_file_sha256,
)
from app.ml.prototype_classifier import PrototypeBank
from app.services.preprocessing_service import NUMERIC_FEATURE_COLUMNS


def _iso_now() -> str:
    return datetime.now(UTC).isoformat()

def _edge_features() -> list[str]:
    return [*NUMERIC_FEATURE_COLUMNS, "protocol_TCP", "protocol___UNKNOWN__"]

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

def _setup_v1_and_v2_active(
    store: ModelVersionStore,
    *,
    lineage_id: str = "lin_alpha",
    compat: EncoderCompatibilityMetadata | None = None,
) -> tuple[str, str]:
    ts = _iso_now()
    enc = compat or _make_encoder_compat()

    v1_bank = PrototypeBank(
        class_names=("Benign", "DoS"),
        prototypes=torch.eye(64, dtype=torch.float32)[:2],
        support_counts={"Benign": 10, "DoS": 10},
        known_classes=("Benign", "DoS"),
        novel_classes=(),
        embedding_dim=64,
    )
    v1_reg = (
        RegisteredClassEntry(0, "Benign", "benign", "known", 10, 0),
        RegisteredClassEntry(1, "DoS", "dos", "known", 10, 1),
    )
    sid1, _, _ = store.prepare_staged_candidate(
        lineage=ModelLineageMetadata(
            lineage_id=lineage_id,
            base_experiment_id=enc.encoder_experiment_id,
            zero_day_protocol="strict_unseen",
            dataset_id=1,
            created_at=ts,
        ),
        version=VersionMetadata(
            version_id="v0001",
            version_number=1,
            parent_version_id=None,
            adaptation_mode="initial_baseline",
            created_at=ts,
        ),
        encoder_compatibility=enc,
        prototype_bank=v1_bank,
        class_registry=v1_reg,
        approval=ApprovalMetadata(
            approval_status="APPROVED",
            reviewed=True,
            approved_by="sec_architect",
            approval_timestamp=ts,
            support_flow_count=20,
        ),
        regression_evaluation=RegressionEvaluationReference(
            evaluated=False,
            decision="NOT_APPLICABLE",
            passed=True,
        ),
        staging_id=f"{lineage_id}_v1",
    )
    res1 = promote_staged_candidate(
        store=store,
        lineage_id=lineage_id,
        staging_id=sid1,
        approval_record=PromotionApprovalRecord(
            lineage_id=lineage_id,
            version_id="v0001",
            approval_status="APPROVED",
            reviewed=True,
            approved_by="sec_architect",
            approval_timestamp=ts,
            support_flow_count=20,
        ),
    )
    assert res1.activated is True

    v2_bank = PrototypeBank(
        class_names=("Benign", "DoS", "Botnet"),
        prototypes=torch.eye(64, dtype=torch.float32)[:3],
        support_counts={"Benign": 10, "DoS": 10, "Botnet": 5},
        known_classes=("Benign", "DoS"),
        novel_classes=("Botnet",),
        embedding_dim=64,
    )
    v2_reg = (
        RegisteredClassEntry(0, "Benign", "benign", "known", 10, 0),
        RegisteredClassEntry(1, "DoS", "dos", "known", 10, 1),
        RegisteredClassEntry(2, "Botnet", "botnet", "novel", 5, 2, (101, 102, 103, 104, 105)),
    )
    sid2, _, _ = store.prepare_staged_candidate(
        lineage=ModelLineageMetadata(
            lineage_id=lineage_id,
            base_experiment_id=enc.encoder_experiment_id,
            zero_day_protocol="strict_unseen",
            dataset_id=1,
            created_at=ts,
        ),
        version=VersionMetadata(
            version_id="v0002",
            version_number=2,
            parent_version_id="v0001",
            adaptation_mode="incremental_prototype",
            added_class_name="Botnet",
            added_class_id=2,
            created_at=ts,
        ),
        encoder_compatibility=enc,
        prototype_bank=v2_bank,
        class_registry=v2_reg,
        approval=ApprovalMetadata(
            approval_status="APPROVED",
            reviewed=True,
            approved_by="soc_lead",
            approval_timestamp=ts,
            min_support_shots_enforced=5,
            support_flow_count=5,
        ),
        regression_evaluation=RegressionEvaluationReference(
            evaluated=True,
            decision="APPROVE",
            passed=True,
            threshold=0.72,
            evaluation_flow_count=200,
            old_macro_f1_drop=0.005,
            benign_attack_increase=0.0,
            new_class_recall=0.92,
        ),
        regression_report_payload={
            "decision": "APPROVE",
            "passed": True,
            "new_class_name": "Botnet",
            "metric_deltas": {
                "old_macro_f1_drop": 0.005,
                "benign_attack_increase": 0.0,
                "new_class_recall": 0.92,
            },
        },
        staging_id=f"{lineage_id}_v2",
    )
    res2 = promote_staged_candidate(
        store=store,
        lineage_id=lineage_id,
        staging_id=sid2,
        approval_record=PromotionApprovalRecord(
            lineage_id=lineage_id,
            version_id="v0002",
            approval_status="APPROVED",
            reviewed=True,
            approved_by="soc_lead",
            approval_timestamp=ts,
            support_flow_count=5,
        ),
    )
    assert res2.activated is True
    return "v0001", "v0002"

def _rollback_auth(
    *,
    lineage_id: str = "lin_alpha",
    target_version_id: str = "v0001",
    approval_status: str = "APPROVED",
    reviewed: bool = True,
    approved_by: str = "incident_commander",
    approval_timestamp: str | None = None,
    rollback_reason: str = "Elevated false positive rate observed on Botnet prototype in production shadow.",
) -> RollbackAuthorizationRecord:
    return RollbackAuthorizationRecord(
        lineage_id=lineage_id,
        target_version_id=target_version_id,
        approval_status=approval_status,
        reviewed=reviewed,
        approved_by=approved_by,
        approval_timestamp=_iso_now() if approval_timestamp is None else approval_timestamp,
        rollback_reason=rollback_reason,
    )

def test_rollback_authorization_validation(tmp_path: Path) -> None:
    store = ModelVersionStore(base_dir=tmp_path)
    _setup_v1_and_v2_active(store)

    cases: list[tuple[RollbackAuthorizationRecord | None, str]] = [
        (None, "ROLLBACK_UNAUTHORIZED"),
        (_rollback_auth(approval_status="PENDING", reviewed=False), "ROLLBACK_UNAUTHORIZED"),
        (_rollback_auth(approval_status="REJECTED", reviewed=True), "ROLLBACK_UNAUTHORIZED"),
        (_rollback_auth(approved_by=""), "ROLLBACK_UNAUTHORIZED"),
        (_rollback_auth(approval_timestamp=""), "ROLLBACK_UNAUTHORIZED"),
        (_rollback_auth(rollback_reason="   "), "ROLLBACK_REASON_REQUIRED"),
        (_rollback_auth(lineage_id="lin_beta"), "ROLLBACK_TARGET_MISMATCH"),
        (_rollback_auth(target_version_id="v0099"), "ROLLBACK_TARGET_MISMATCH"),
    ]
    for auth, expected_code in cases:
        res = rollback_active_version(
            store=store,
            lineage_id="lin_alpha",
            target_version_id="v0001",
            authorization=auth,
        )
        assert res.status == "VALIDATION_FAILED"
        assert res.restored is False
        assert res.error_code == expected_code
        assert res.active_version_id == "v0002"

    active = load_active_manifest(store, "lin_alpha")
    assert active is not None and active.active_version_id == "v0002"

def test_rollback_target_integrity_and_compatibility_validation(tmp_path: Path) -> None:
    ckpt_mgr = CheckpointManager(base_dir=tmp_path / "ckpts")
    edge_names = _edge_features()
    exp_cfg = ExperimentConfig(
        experiment_name="m32_ref",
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
    good_cfg = GraphTransformerConfig(node_dim=len(NODE_FEATURE_COLUMNS), edge_dim=len(edge_names))
    ckpt_path = ckpt_mgr.save_checkpoint(
        experiment_id="exp_m32_01",
        filename="best.pt",
        config=exp_cfg,
        feature_schema=schema,
        epoch=3,
        global_step=30,
        model_state_dict={"w": torch.ones(2, 2)},
    )
    ckpt_sha, _ = compute_file_sha256(ckpt_path)
    payload = ckpt_mgr.load_checkpoint(experiment_id="exp_m32_01", filename="best.pt")
    compat = EncoderCompatibilityMetadata.from_checkpoint_payload(
        checkpoint_filename="best.pt",
        payload=payload,
        model_config=good_cfg,
        checkpoint_sha256=ckpt_sha,
    )
    spec = CheckpointCompatibilitySpec(
        node_feature_names=NODE_FEATURE_COLUMNS,
        edge_feature_names=tuple(edge_names),
        zero_day_protocol="strict_unseen",
        withheld_attack_classes=("Botnet",),
        experiment_id="exp_m32_01",
    )

    store = ModelVersionStore(base_dir=tmp_path / "versions")
    _setup_v1_and_v2_active(store, lineage_id="lin_alpha", compat=compat)

    res_missing = rollback_active_version(
        store=store,
        lineage_id="lin_alpha",
        target_version_id="v0099",
        authorization=_rollback_auth(target_version_id="v0099"),
    )
    assert res_missing.status == "VALIDATION_FAILED"
    assert res_missing.error_code == "VERSION_NOT_FOUND"

    store.create_staging_dir("lin_alpha", staging_id="cand_x")
    res_staging = rollback_active_version(
        store=store,
        lineage_id="lin_alpha",
        target_version_id=".staging_cand_x",
        authorization=_rollback_auth(target_version_id=".staging_cand_x"),
    )
    assert res_staging.status == "VALIDATION_FAILED"
    assert res_staging.error_code == "INVALID_VERSION_PATH"

    _setup_v1_and_v2_active(store, lineage_id="lin_beta", compat=compat)
    shutil.copytree(
        store.resolve_version_dir("lin_beta", "v0001"),
        store.resolve_lineage_dir("lin_alpha") / "v0003",
    )
    res_cross = rollback_active_version(
        store=store,
        lineage_id="lin_alpha",
        target_version_id="v0003",
        authorization=_rollback_auth(target_version_id="v0003"),
    )
    assert res_cross.status == "VALIDATION_FAILED"
    assert res_cross.error_code == "INVALID_VERSION_MANIFEST"

    bad_cfg = GraphTransformerConfig(node_dim=len(NODE_FEATURE_COLUMNS), edge_dim=len(edge_names), hidden_dim=32, heads=4)
    res_enc = rollback_active_version(
        store=store,
        lineage_id="lin_alpha",
        target_version_id="v0001",
        authorization=_rollback_auth(target_version_id="v0001"),
        model_config=bad_cfg,
        checkpoint_payload=payload,
        compatibility_spec=spec,
        checkpoint_path=ckpt_path,
    )
    assert res_enc.status == "VALIDATION_FAILED"
    assert res_enc.error_code == "INCOMPATIBLE_ENCODER"

    v1_dir = store.resolve_version_dir("lin_alpha", "v0001")
    v1_manifest_orig = (v1_dir / VERSION_MANIFEST_FILENAME).read_bytes()
    v1_proto_orig = (v1_dir / PROTOTYPE_BANK_FILENAME).read_bytes()

    (v1_dir / PROTOTYPE_BANK_FILENAME).write_bytes(v1_proto_orig[:-2])
    res_hash = rollback_active_version(
        store=store,
        lineage_id="lin_alpha",
        target_version_id="v0001",
        authorization=_rollback_auth(target_version_id="v0001"),
    )
    assert res_hash.status == "VALIDATION_FAILED"
    assert res_hash.error_code == "ARTIFACT_INTEGRITY_MISMATCH"

    import json

    corrupt_pt_path = v1_dir / PROTOTYPE_BANK_FILENAME
    corrupt_pt_path.write_bytes(b"not-a-valid-pt-file")
    bad_pt_sha, bad_pt_size = compute_file_sha256(corrupt_pt_path)
    man_json = json.loads(v1_manifest_orig.decode("utf-8"))
    man_json["artifacts"]["prototype_bank"]["sha256"] = bad_pt_sha
    man_json["artifacts"]["prototype_bank"]["size_bytes"] = bad_pt_size
    (v1_dir / VERSION_MANIFEST_FILENAME).write_text(json.dumps(man_json), encoding="utf-8")
    res_corrupt_pt = rollback_active_version(
        store=store,
        lineage_id="lin_alpha",
        target_version_id="v0001",
        authorization=_rollback_auth(target_version_id="v0001"),
    )
    assert res_corrupt_pt.status == "VALIDATION_FAILED"
    assert res_corrupt_pt.error_code == "CORRUPT_VERSION_ARTIFACT"
    (v1_dir / VERSION_MANIFEST_FILENAME).write_bytes(v1_manifest_orig)

    (v1_dir / PROTOTYPE_BANK_FILENAME).unlink()
    res_no_proto = rollback_active_version(
        store=store,
        lineage_id="lin_alpha",
        target_version_id="v0001",
        authorization=_rollback_auth(target_version_id="v0001"),
    )
    assert res_no_proto.status == "VALIDATION_FAILED"
    assert res_no_proto.error_code == "MISSING_VERSION_ARTIFACT"

    (v1_dir / PROTOTYPE_BANK_FILENAME).write_bytes(v1_proto_orig)
    (v1_dir / VERSION_MANIFEST_FILENAME).write_text("{corrupt json", encoding="utf-8")
    res_bad_man = rollback_active_version(
        store=store,
        lineage_id="lin_alpha",
        target_version_id="v0001",
        authorization=_rollback_auth(target_version_id="v0001"),
    )
    assert res_bad_man.status == "VALIDATION_FAILED"
    assert res_bad_man.error_code == "INVALID_VERSION_MANIFEST"

    (v1_dir / VERSION_MANIFEST_FILENAME).write_bytes(v1_manifest_orig)
    active_before = load_active_manifest(store, "lin_alpha")
    assert active_before is not None and active_before.active_version_id == "v0002"

def test_atomic_restoration_preserves_directories_and_handles_write_failures(tmp_path: Path) -> None:
    store = ModelVersionStore(base_dir=tmp_path)
    _setup_v1_and_v2_active(store)

    v1_dir = store.resolve_version_dir("lin_alpha", "v0001")
    v2_dir = store.resolve_version_dir("lin_alpha", "v0002")
    v1_man_sha, _ = compute_file_sha256(v1_dir / VERSION_MANIFEST_FILENAME)
    v1_proto_sha, _ = compute_file_sha256(v1_dir / PROTOTYPE_BANK_FILENAME)
    v2_man_sha, _ = compute_file_sha256(v2_dir / VERSION_MANIFEST_FILENAME)
    v2_proto_sha, _ = compute_file_sha256(v2_dir / PROTOTYPE_BANK_FILENAME)

    import app.ml.model_promoter as promoter_mod
    import app.ml.model_rollback as rollback_mod

    orig_atomic_write = rollback_mod._atomic_write_active_manifest

    def _fail_temp_write(target_path: Path, active_manifest: Any) -> None:
        from fastapi import status

        from app.core.exceptions import AppException

        raise AppException(
            message="Disk full during temp manifest write",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="ACTIVE_MANIFEST_SWITCH_FAILED",
        )

    rollback_mod._atomic_write_active_manifest = _fail_temp_write
    try:
        res_fail_write = rollback_active_version(
            store=store,
            lineage_id="lin_alpha",
            target_version_id="v0001",
            authorization=_rollback_auth(target_version_id="v0001"),
        )
    finally:
        rollback_mod._atomic_write_active_manifest = orig_atomic_write

    assert res_fail_write.status == "RESTORATION_FAILED"
    assert res_fail_write.restored is False
    assert res_fail_write.active_version_id == "v0002"
    assert load_active_manifest(store, "lin_alpha").active_version_id == "v0002"

    orig_replace = promoter_mod.os.replace

    def _fail_replace(src: Any, dst: Any) -> None:
        raise OSError("Simulated os.replace failure")

    promoter_mod.os.replace = _fail_replace
    try:
        res_fail_rep = rollback_active_version(
            store=store,
            lineage_id="lin_alpha",
            target_version_id="v0001",
            authorization=_rollback_auth(target_version_id="v0001"),
        )
    finally:
        promoter_mod.os.replace = orig_replace

    assert res_fail_rep.status == "RESTORATION_FAILED"
    assert res_fail_rep.restored is False
    assert res_fail_rep.error_code == "ACTIVE_MANIFEST_SWITCH_FAILED"
    assert not list((tmp_path / "lin_alpha").glob("*.tmp"))
    assert load_active_manifest(store, "lin_alpha").active_version_id == "v0002"

    orig_load_in_rb = rollback_mod.load_active_manifest
    call_count = {"n": 0}

    def _fail_post_verify(s: ModelVersionStore, lin: str) -> Any:
        call_count["n"] += 1
        res = orig_load_in_rb(s, lin)
        if call_count["n"] == 2 and res is not None:
            return res.model_copy(update={"promotion_id": "mismatch_id"})
        return res

    rollback_mod.load_active_manifest = _fail_post_verify
    try:
        res_post = rollback_active_version(
            store=store,
            lineage_id="lin_alpha",
            target_version_id="v0001",
            authorization=_rollback_auth(target_version_id="v0001"),
        )
    finally:
        rollback_mod.load_active_manifest = orig_load_in_rb

    assert res_post.status == "RESTORATION_FAILED"
    assert res_post.restored is False
    assert res_post.error_code == "POST_RESTORE_VERIFICATION_FAILED"

    res_to_v2 = activate_recovered_version(
        store=store,
        lineage_id="lin_alpha",
        target_version_id="v0002",
        authorization=RecoveryAuthorizationRecord(
            lineage_id="lin_alpha",
            target_version_id="v0002",
            approval_status="APPROVED",
            reviewed=True,
            approved_by="sec_architect",
            approval_timestamp=_iso_now(),
            recovery_reason="Restore baseline test state to v0002.",
        ),
    )
    assert res_to_v2.restored is True

    ts = _iso_now()
    sid3, _, _ = store.prepare_staged_candidate(
        lineage=ModelLineageMetadata(
            lineage_id="lin_alpha",
            base_experiment_id="exp_m32_01",
            zero_day_protocol="strict_unseen",
            dataset_id=1,
            created_at=ts,
        ),
        version=VersionMetadata(
            version_id="v0003",
            version_number=3,
            parent_version_id="v0002",
            adaptation_mode="incremental_prototype",
            added_class_name="Scanner",
            added_class_id=3,
            created_at=ts,
        ),
        encoder_compatibility=_make_encoder_compat(),
        prototype_bank=PrototypeBank(
            class_names=("Benign", "DoS", "Botnet", "Scanner"),
            prototypes=torch.eye(64, dtype=torch.float32)[:4],
            support_counts={"Benign": 10, "DoS": 10, "Botnet": 5, "Scanner": 5},
            known_classes=("Benign", "DoS"),
            novel_classes=("Botnet", "Scanner"),
            embedding_dim=64,
        ),
        class_registry=(
            RegisteredClassEntry(0, "Benign", "benign", "known", 10, 0),
            RegisteredClassEntry(1, "DoS", "dos", "known", 10, 1),
            RegisteredClassEntry(2, "Botnet", "botnet", "novel", 5, 2, (101, 102, 103, 104, 105)),
            RegisteredClassEntry(3, "Scanner", "scanner", "novel", 5, 3, (201, 202, 203, 204, 205)),
        ),
        approval=ApprovalMetadata(
            approval_status="APPROVED",
            reviewed=True,
            approved_by="soc_lead",
            approval_timestamp=ts,
            support_flow_count=5,
        ),
        regression_evaluation=RegressionEvaluationReference(
            evaluated=True,
            decision="APPROVE",
            passed=True,
            old_macro_f1_drop=0.0,
            benign_attack_increase=0.0,
            new_class_recall=1.0,
        ),
        regression_report_payload={
            "decision": "APPROVE",
            "passed": True,
            "new_class_name": "Scanner",
            "metric_deltas": {"old_macro_f1_drop": 0.0, "benign_attack_increase": 0.0, "new_class_recall": 1.0},
        },
        staging_id="conc_v3",
    )
    promo_rec3 = PromotionApprovalRecord(
        lineage_id="lin_alpha",
        version_id="v0003",
        approval_status="APPROVED",
        reviewed=True,
        approved_by="soc_lead",
        approval_timestamp=ts,
        support_flow_count=5,
    )

    entered = threading.Event()
    release = threading.Event()
    orig_promo_write = promoter_mod._atomic_write_active_manifest

    def _pausing_promo_write(target_path: Path, active_manifest: Any) -> None:
        entered.set()
        release.wait(timeout=5.0)
        orig_promo_write(target_path, active_manifest)

    promoter_mod._atomic_write_active_manifest = _pausing_promo_write
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_promo = pool.submit(
                promote_staged_candidate,
                store=store,
                lineage_id="lin_alpha",
                staging_id=sid3,
                approval_record=promo_rec3,
            )
            assert entered.wait(timeout=5.0)
            res_rb_locked = rollback_active_version(
                store=store,
                lineage_id="lin_alpha",
                target_version_id="v0001",
                authorization=_rollback_auth(target_version_id="v0001"),
            )
            release.set()
            res_promo3 = fut_promo.result(timeout=5.0)
    finally:
        promoter_mod._atomic_write_active_manifest = orig_promo_write

    assert res_promo3.status == "ACTIVATED" and res_promo3.activated is True
    assert res_rb_locked.status == "RESTORATION_FAILED" and res_rb_locked.error_code == "PROMOTION_LOCK_CONTENTION"

    replace_targets: list[Path] = []
    orig_os_replace = promoter_mod.os.replace

    def _spy_replace(src: Any, dst: Any) -> None:
        replace_targets.append(Path(dst))
        orig_os_replace(src, dst)

    promoter_mod.os.replace = _spy_replace
    try:
        res_ok = rollback_active_version(
            store=store,
            lineage_id="lin_alpha",
            target_version_id="v0001",
            authorization=_rollback_auth(target_version_id="v0001"),
        )
    finally:
        promoter_mod.os.replace = orig_os_replace

    assert res_ok.status == "RESTORED"
    assert res_ok.restored is True
    assert res_ok.previous_active_version_id == "v0003"
    assert res_ok.active_version_id == "v0001"
    assert res_ok.audit_recorded is True
    assert not list((tmp_path / "lin_alpha").glob("*.tmp"))
    assert len(replace_targets) == 2

    active_after = load_active_manifest(store, "lin_alpha")
    assert active_after is not None
    assert active_after.active_version_id == "v0001"
    assert active_after.previous_version_id == "v0003"
    assert active_after.manifest_sha256 == v1_man_sha
    assert active_after.prototype_bank_sha256 == v1_proto_sha

    assert compute_file_sha256(v1_dir / VERSION_MANIFEST_FILENAME)[0] == v1_man_sha
    assert compute_file_sha256(v1_dir / PROTOTYPE_BANK_FILENAME)[0] == v1_proto_sha
    assert compute_file_sha256(v2_dir / VERSION_MANIFEST_FILENAME)[0] == v2_man_sha
    assert compute_file_sha256(v2_dir / PROTOTYPE_BANK_FILENAME)[0] == v2_proto_sha

def test_recovery_audit_and_authorized_activation(tmp_path: Path) -> None:
    store = ModelVersionStore(base_dir=tmp_path)
    ts = _iso_now()

    enc = _make_encoder_compat()
    v1_bank = PrototypeBank(
        class_names=("Benign", "DoS"),
        prototypes=torch.eye(64, dtype=torch.float32)[:2],
        support_counts={"Benign": 10, "DoS": 10},
        known_classes=("Benign", "DoS"),
        novel_classes=(),
        embedding_dim=64,
    )
    sid1, _, _ = store.prepare_staged_candidate(
        lineage=ModelLineageMetadata(
            lineage_id="lin_alpha",
            base_experiment_id="exp_m32_01",
            zero_day_protocol="strict_unseen",
            dataset_id=1,
            created_at=ts,
        ),
        version=VersionMetadata(
            version_id="v0001",
            version_number=1,
            parent_version_id=None,
            adaptation_mode="initial_baseline",
            created_at=ts,
        ),
        encoder_compatibility=enc,
        prototype_bank=v1_bank,
        approval=ApprovalMetadata(
            approval_status="APPROVED",
            reviewed=True,
            approved_by="sec_architect",
            approval_timestamp=ts,
            support_flow_count=20,
        ),
        regression_evaluation=RegressionEvaluationReference(evaluated=False, decision="NOT_APPLICABLE", passed=True),
        staging_id="v1",
    )
    assert (
        promote_staged_candidate(
            store=store,
            lineage_id="lin_alpha",
            staging_id=sid1,
            approval_record=PromotionApprovalRecord(
                lineage_id="lin_alpha",
                version_id="v0001",
                approval_status="APPROVED",
                reviewed=True,
                approved_by="sec_architect",
                approval_timestamp=ts,
                support_flow_count=20,
            ),
        ).activated
        is True
    )

    store.create_immutable_version(
        lineage=ModelLineageMetadata(
            lineage_id="lin_alpha",
            base_experiment_id="exp_m32_01",
            zero_day_protocol="strict_unseen",
            dataset_id=1,
            created_at=ts,
        ),
        version=VersionMetadata(
            version_id="v0002",
            version_number=2,
            parent_version_id="v0001",
            adaptation_mode="incremental_prototype",
            added_class_name="Botnet",
            added_class_id=2,
            created_at=ts,
        ),
        encoder_compatibility=enc,
        prototype_bank=PrototypeBank(
            class_names=("Benign", "DoS", "Botnet"),
            prototypes=torch.eye(64, dtype=torch.float32)[:3],
            support_counts={"Benign": 10, "DoS": 10, "Botnet": 5},
            known_classes=("Benign", "DoS"),
            novel_classes=("Botnet",),
            embedding_dim=64,
        ),
        class_registry=(
            RegisteredClassEntry(0, "Benign", "benign", "known", 10, 0),
            RegisteredClassEntry(1, "DoS", "dos", "known", 10, 1),
            RegisteredClassEntry(2, "Botnet", "botnet", "novel", 5, 2, (101, 102, 103, 104, 105)),
        ),
        approval=ApprovalMetadata(
            approval_status="APPROVED",
            reviewed=True,
            approved_by="soc_lead",
            approval_timestamp=ts,
            support_flow_count=5,
        ),
        regression_evaluation=RegressionEvaluationReference(
            evaluated=True,
            decision="APPROVE",
            passed=True,
            old_macro_f1_drop=0.0,
            benign_attack_increase=0.0,
            new_class_recall=0.95,
        ),
        regression_report_payload={"decision": "APPROVE", "passed": True, "new_class_name": "Botnet"},
    )

    v4_dir, _ = store.create_immutable_version(
        lineage=ModelLineageMetadata(
            lineage_id="lin_alpha",
            base_experiment_id="exp_m32_01",
            zero_day_protocol="strict_unseen",
            dataset_id=1,
            created_at=ts,
        ),
        version=VersionMetadata(
            version_id="v0004",
            version_number=4,
            parent_version_id="v0003",
            adaptation_mode="incremental_prototype",
            added_class_name="Scanner",
            added_class_id=3,
            created_at=ts,
        ),
        encoder_compatibility=enc,
        prototype_bank=PrototypeBank(
            class_names=("Benign", "DoS", "Botnet", "Scanner"),
            prototypes=torch.eye(64, dtype=torch.float32)[:4],
            support_counts={"Benign": 10, "DoS": 10, "Botnet": 5, "Scanner": 5},
            known_classes=("Benign", "DoS"),
            novel_classes=("Botnet", "Scanner"),
            embedding_dim=64,
        ),
        class_registry=(
            RegisteredClassEntry(0, "Benign", "benign", "known", 10, 0),
            RegisteredClassEntry(1, "DoS", "dos", "known", 10, 1),
            RegisteredClassEntry(2, "Botnet", "botnet", "novel", 5, 2, (101, 102, 103, 104, 105)),
            RegisteredClassEntry(3, "Scanner", "scanner", "novel", 5, 3, (201, 202, 203, 204, 205)),
        ),
        approval=ApprovalMetadata(
            approval_status="APPROVED",
            reviewed=True,
            approved_by="soc_lead",
            approval_timestamp=ts,
            support_flow_count=5,
        ),
        regression_evaluation=RegressionEvaluationReference(
            evaluated=True,
            decision="APPROVE",
            passed=True,
            old_macro_f1_drop=0.0,
            benign_attack_increase=0.0,
            new_class_recall=0.9,
        ),
        regression_report_payload={"decision": "APPROVE", "passed": True, "new_class_name": "Scanner"},
    )
    assert v4_dir.exists()

    v5_dir = store.resolve_lineage_dir("lin_alpha") / "v0005"
    shutil.copytree(store.resolve_version_dir("lin_alpha", "v0002"), v5_dir)
    (v5_dir / PROTOTYPE_BANK_FILENAME).unlink()

    report = audit_inactive_versions(store=store, lineage_id="lin_alpha", record_audit=True)
    assert report.active_version_id == "v0001"
    assert report.active_manifest_valid is True
    assert report.finalized_versions == ("v0001", "v0002", "v0004", "v0005")
    by_id = {item.version_id: item for item in report.inactive_versions}

    assert "v0001" not in by_id
    assert by_id["v0002"].classification == "interrupted_promotion_candidate"
    assert by_id["v0002"].recoverable is True
    assert by_id["v0004"].classification == "uncertain_provenance"
    assert by_id["v0004"].recoverable is False
    assert by_id["v0004"].uncertainty_reason is not None
    assert by_id["v0005"].classification == "corrupt_unrecoverable"
    assert by_id["v0005"].recoverable is False
    assert report.recoverable_versions == ("v0002",)
    assert report.audit_recorded is True

    assert load_active_manifest(store, "lin_alpha").active_version_id == "v0001"
    assert store.list_versions("lin_alpha") == ("v0001", "v0002", "v0004", "v0005")

    unauth = activate_recovered_version(
        store=store,
        lineage_id="lin_alpha",
        target_version_id="v0002",
        authorization=None,
    )
    assert unauth.status == "VALIDATION_FAILED"
    assert unauth.error_code == "RECOVERY_UNAUTHORIZED"
    assert load_active_manifest(store, "lin_alpha").active_version_id == "v0001"

    rec_auth = RecoveryAuthorizationRecord(
        lineage_id="lin_alpha",
        target_version_id="v0002",
        approval_status="APPROVED",
        reviewed=True,
        approved_by="sec_architect",
        approval_timestamp=_iso_now(),
        recovery_reason="Complete previously interrupted v0002 activation after integrity verification.",
    )
    recovered = activate_recovered_version(
        store=store,
        lineage_id="lin_alpha",
        target_version_id="v0002",
        authorization=rec_auth,
    )
    assert recovered.status == "RESTORED"
    assert recovered.restored is True
    assert recovered.active_version_id == "v0002"
    assert load_active_manifest(store, "lin_alpha").active_version_id == "v0002"

    report2 = audit_inactive_versions(store=store, lineage_id="lin_alpha")
    by_id2 = {item.version_id: item for item in report2.inactive_versions}
    assert by_id2["v0001"].classification == "historical_inactive"
    assert by_id2["v0001"].recoverable is True
    assert store.list_versions("lin_alpha") == ("v0001", "v0002", "v0004", "v0005")

def test_rollback_audit_records_pii_guard_and_audit_failure_isolation(tmp_path: Path) -> None:
    store = ModelVersionStore(base_dir=tmp_path)
    _setup_v1_and_v2_active(store)

    with pytest.raises(ValidationError):
        RollbackAuditRecord(
            audit_id="audit_01",
            operation_type="rollback",
            lineage_id="lin_alpha",
            previous_active_version="v0002",
            target_version="v0001",
            operator_identity="admin@example.com",
            authorization_timestamp=_iso_now(),
            reason="Rollback test",
            operation_timestamp=_iso_now(),
            operation_status="SUCCEEDED",
        )

    res_fail = rollback_active_version(
        store=store,
        lineage_id="lin_alpha",
        target_version_id="v0001",
        authorization=_rollback_auth(approval_status="PENDING", reviewed=False),
    )
    assert res_fail.restored is False
    assert res_fail.audit_recorded is True

    import app.ml.model_rollback as rollback_mod

    orig_audit_fn = rollback_mod._append_audit_record_atomically

    def _fail_audit(lp: Path, rec: RollbackAuditRecord) -> tuple[bool, str | None, str | None]:
        return False, "AUDIT_WRITE_FAILED", "Simulated read-only audit volume"

    rollback_mod._append_audit_record_atomically = _fail_audit
    try:
        res_ok_no_audit = rollback_active_version(
            store=store,
            lineage_id="lin_alpha",
            target_version_id="v0001",
            authorization=_rollback_auth(target_version_id="v0001"),
        )
    finally:
        rollback_mod._append_audit_record_atomically = orig_audit_fn

    assert res_ok_no_audit.status == "RESTORED"
    assert res_ok_no_audit.restored is True
    assert res_ok_no_audit.active_version_id == "v0001"
    assert res_ok_no_audit.audit_recorded is False
    assert res_ok_no_audit.audit_error_code == "AUDIT_WRITE_FAILED"
    assert load_active_manifest(store, "lin_alpha").active_version_id == "v0001"

    res_rec = activate_recovered_version(
        store=store,
        lineage_id="lin_alpha",
        target_version_id="v0002",
        authorization=RecoveryAuthorizationRecord(
            lineage_id="lin_alpha",
            target_version_id="v0002",
            approval_status="APPROVED",
            reviewed=True,
            approved_by="sec_architect",
            approval_timestamp=_iso_now(),
            recovery_reason="Re-activate v0002 after rollback verification.",
        ),
    )
    assert res_rec.restored is True and res_rec.audit_recorded is True

    records = read_rollback_audit_records(store, "lin_alpha")
    assert len(records) == 2
    assert records[0].operation_status == "VALIDATION_FAILED"
    assert records[0].error_code == "ROLLBACK_UNAUTHORIZED"
    assert records[1].operation_type == "recovery_activation"
    assert records[1].operation_status == "SUCCEEDED"

    raw_audit_text = (store.resolve_lineage_dir("lin_alpha") / ROLLBACK_AUDIT_FILENAME).read_text(encoding="utf-8")
    assert "@" not in raw_audit_text
