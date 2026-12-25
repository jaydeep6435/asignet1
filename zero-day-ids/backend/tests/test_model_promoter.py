
from __future__ import annotations

import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import torch

from app.core.exceptions import AppException
from app.ml.checkpoint_manager import CheckpointCompatibilitySpec, CheckpointManager
from app.ml.continual_contracts import (
    ApprovalMetadata,
    EncoderCompatibilityMetadata,
    ModelLineageMetadata,
    PromotionApprovalRecord,
    RegisteredClassEntry,
    RegressionEvaluationReference,
    VersionMetadata,
)
from app.ml.experiment_registry import ExperimentConfig, FeatureSchemaMetadata
from app.ml.graph_dataset import NODE_FEATURE_COLUMNS
from app.ml.graph_transformer import GraphTransformerConfig
from app.ml.model_promoter import (
    ACTIVE_MANIFEST_FILENAME,
    PROMOTION_LOCK_FILENAME,
    load_active_manifest,
    promote_staged_candidate,
)
from app.ml.model_version_store import (
    PROTOTYPE_BANK_FILENAME,
    REGRESSION_REPORT_FILENAME,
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

def _make_bank(*, include_novel: bool = False, novel_count: int = 5) -> PrototypeBank:
    vecs = torch.eye(64, dtype=torch.float32)[: (3 if include_novel else 2)]
    if include_novel:
        return PrototypeBank(
            class_names=("Benign", "DoS", "Botnet"),
            prototypes=vecs,
            support_counts={"Benign": 10, "DoS": 10, "Botnet": novel_count},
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

def _make_registry(*, include_novel: bool = False, novel_fids: tuple[int, ...] = (101, 102, 103, 104, 105)) -> tuple[RegisteredClassEntry, ...]:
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
                support_count=len(novel_fids),
                prototype_index=2,
                support_flow_ids=novel_fids,
            )
        )
    return tuple(entries)

def _make_lineage(lineage_id: str = "lin_alpha", exp_id: str = "exp_m32_01") -> ModelLineageMetadata:
    return ModelLineageMetadata(
        lineage_id=lineage_id,
        base_experiment_id=exp_id,
        zero_day_protocol="strict_unseen",
        dataset_id=1,
        description="Lineage for promotion verification",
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

def _stage_and_promote_baseline(
    store: ModelVersionStore,
    *,
    lineage_id: str = "lin_alpha",
    compat: EncoderCompatibilityMetadata | None = None,
) -> Any:
    ts = _iso_now()
    enc = compat or _make_encoder_compat()
    sid, _, _ = store.prepare_staged_candidate(
        lineage=_make_lineage(lineage_id=lineage_id, exp_id=enc.encoder_experiment_id),
        version=VersionMetadata(
            version_id="v0001",
            version_number=1,
            parent_version_id=None,
            adaptation_mode="initial_baseline",
            created_at=ts,
            created_by="ml_pipeline",
        ),
        encoder_compatibility=enc,
        prototype_bank=_make_bank(include_novel=False),
        class_registry=_make_registry(include_novel=False),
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
        staging_id="base_v1",
    )
    approval = PromotionApprovalRecord(
        lineage_id=lineage_id,
        version_id="v0001",
        approval_status="APPROVED",
        reviewed=True,
        approved_by="sec_architect",
        approval_timestamp=ts,
        support_flow_count=20,
    )
    res = promote_staged_candidate(
        store=store,
        lineage_id=lineage_id,
        staging_id=sid,
        approval_record=approval,
    )
    assert res.status == "ACTIVATED"
    assert res.activated is True
    return res

def _stage_incremental_v2(
    store: ModelVersionStore,
    *,
    lineage_id: str = "lin_alpha",
    staging_id: str = "inc_v2",
    approval_status: str = "APPROVED",
    reviewed: bool = True,
    approved_by: str = "soc_lead",
    approval_timestamp: str | None = None,
    support_flow_ids: tuple[int, ...] = (101, 102, 103, 104, 105),
    reg_decision: str = "APPROVE",
    reg_passed: bool = True,
    reg_evaluated: bool = True,
    old_macro_f1_drop: float = 0.005,
    benign_attack_increase: float = 0.001,
    new_class_recall: float = 0.90,
    include_report_payload: bool = True,
    compat: EncoderCompatibilityMetadata | None = None,
    parent_version_id: str = "v0001",
    version_id: str = "v0002",
    version_number: int = 2,
    bank: PrototypeBank | None = None,
) -> tuple[str, Path, PromotionApprovalRecord]:
    ts = approval_timestamp if approval_timestamp is not None else _iso_now()
    enc = compat or _make_encoder_compat()
    resolved_bank = bank or _make_bank(include_novel=True, novel_count=len(support_flow_ids))
    registry = _make_registry(include_novel=True, novel_fids=support_flow_ids)

    approval_meta = ApprovalMetadata(
        approval_status=approval_status,
        reviewed=reviewed,
        approved_by=approved_by,
        approval_timestamp=ts,
        min_support_shots_enforced=5,
        support_flow_count=len(support_flow_ids),
    )
    reg_eval = RegressionEvaluationReference(
        evaluated=reg_evaluated,
        decision=reg_decision,
        passed=reg_passed,
        threshold=0.72,
        evaluation_flow_count=200,
        old_macro_f1_drop=old_macro_f1_drop,
        benign_attack_increase=benign_attack_increase,
        new_class_recall=new_class_recall,
    )
    report_payload = (
        {
            "decision": reg_decision,
            "passed": reg_passed,
            "new_class_name": "Botnet",
            "metric_deltas": {
                "old_macro_f1_drop": old_macro_f1_drop,
                "benign_attack_increase": benign_attack_increase,
                "new_class_recall": new_class_recall,
            },
        }
        if include_report_payload
        else None
    )

    sid, spath, _ = store.prepare_staged_candidate(
        lineage=_make_lineage(lineage_id=lineage_id, exp_id=enc.encoder_experiment_id),
        version=VersionMetadata(
            version_id=version_id,
            version_number=version_number,
            parent_version_id=parent_version_id,
            adaptation_mode="incremental_prototype",
            added_class_name="Botnet",
            added_class_id=2,
            created_at=_iso_now(),
            created_by=approved_by or "soc_lead",
        ),
        encoder_compatibility=enc,
        prototype_bank=resolved_bank,
        class_registry=registry,
        approval=approval_meta,
        regression_evaluation=reg_eval,
        regression_report_payload=report_payload,
        staging_id=staging_id,
    )
    rec = PromotionApprovalRecord(
        lineage_id=lineage_id,
        version_id=version_id,
        approval_status=approval_status,
        reviewed=reviewed,
        approved_by=approved_by,
        approval_timestamp=ts,
        support_flow_count=len(support_flow_ids),
        min_support_shots_enforced=5,
    )
    return sid, spath, rec

def test_valid_promotion_atomic_active_manifest_and_post_promotion_integrity(tmp_path: Path) -> None:
    store = ModelVersionStore(base_dir=tmp_path)
    base_res = _stage_and_promote_baseline(store)
    assert base_res.active_manifest is not None
    assert base_res.active_manifest.active_version_id == "v0001"
    assert base_res.active_manifest.previous_version_id is None

    sid, spath, approval = _stage_incremental_v2(store)
    replace_calls: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def _spy_replace(src: Any, dst: Any) -> None:
        replace_calls.append((Path(src), Path(dst)))
        real_replace(src, dst)

    import app.ml.model_promoter as promoter_mod

    orig_replace = promoter_mod.os.replace
    promoter_mod.os.replace = _spy_replace
    try:
        promo_res = promote_staged_candidate(
            store=store,
            lineage_id="lin_alpha",
            staging_id=sid,
            approval_record=approval,
        )
    finally:
        promoter_mod.os.replace = orig_replace

    assert promo_res.status == "ACTIVATED"
    assert promo_res.activated is True
    assert promo_res.version_finalized is True
    assert promo_res.active_version_id == "v0002"
    assert promo_res.previous_version_id == "v0001"
    assert promo_res.error_code is None
    assert not spath.exists()

    assert len(replace_calls) == 1
    assert replace_calls[0][1] == (tmp_path / "lin_alpha" / ACTIVE_MANIFEST_FILENAME).resolve()
    assert not list((tmp_path / "lin_alpha").glob("*.tmp"))

    active = load_active_manifest(store, "lin_alpha")
    assert active is not None
    assert active.active_version_id == "v0002"
    assert active.previous_version_id == "v0001"
    assert active.manifest_relative_path == f"v0002/{VERSION_MANIFEST_FILENAME}"
    assert active.prototype_bank_relative_path == f"v0002/{PROTOTYPE_BANK_FILENAME}"

    loaded_manifest, loaded_bank = store.load_verified_version("lin_alpha", "v0002")
    assert loaded_manifest.version.added_class_name == "Botnet"
    assert loaded_bank.class_names == ("Benign", "DoS", "Botnet")

def test_human_approval_validation_rejections(tmp_path: Path) -> None:
    store = ModelVersionStore(base_dir=tmp_path)
    _stage_and_promote_baseline(store)

    sid_pend, _, rec_pend = _stage_incremental_v2(
        store,
        staging_id="pend",
        approval_status="PENDING",
        reviewed=False,
        approved_by="",
        approval_timestamp="",
    )
    res_pend = promote_staged_candidate(
        store=store,
        lineage_id="lin_alpha",
        staging_id=sid_pend,
        approval_record=rec_pend,
    )
    assert res_pend.status == "VALIDATION_FAILED"
    assert res_pend.activated is False
    assert res_pend.error_code == "UNAPPROVED_CANDIDATE"

    sid_rej, _, rec_rej = _stage_incremental_v2(
        store,
        staging_id="rej",
        approval_status="REJECTED",
        reviewed=True,
    )
    res_rej = promote_staged_candidate(
        store=store,
        lineage_id="lin_alpha",
        staging_id=sid_rej,
        approval_record=rec_rej,
    )
    assert res_rej.status == "VALIDATION_FAILED"
    assert res_rej.error_code == "UNAPPROVED_CANDIDATE"

    sid_ok, _, rec_ok = _stage_incremental_v2(store, staging_id="ok_cand")
    res_none = promote_staged_candidate(
        store=store,
        lineage_id="lin_alpha",
        staging_id=sid_ok,
        approval_record=None,
    )
    assert res_none.status == "VALIDATION_FAILED"
    assert res_none.error_code == "UNAPPROVED_CANDIDATE"

    res_no_rev = promote_staged_candidate(
        store=store,
        lineage_id="lin_alpha",
        staging_id=sid_ok,
        approval_record=rec_ok.model_copy(update={"approved_by": ""}),
    )
    assert res_no_rev.status == "VALIDATION_FAILED"
    assert res_no_rev.error_code == "UNAPPROVED_CANDIDATE"

    res_no_ts = promote_staged_candidate(
        store=store,
        lineage_id="lin_alpha",
        staging_id=sid_ok,
        approval_record=rec_ok.model_copy(update={"approval_timestamp": ""}),
    )
    assert res_no_ts.status == "VALIDATION_FAILED"
    assert res_no_ts.error_code == "UNAPPROVED_CANDIDATE"

    res_wrong_lin = promote_staged_candidate(
        store=store,
        lineage_id="lin_alpha",
        staging_id=sid_ok,
        approval_record=rec_ok.model_copy(update={"lineage_id": "lin_other"}),
    )
    assert res_wrong_lin.status == "VALIDATION_FAILED"
    assert res_wrong_lin.error_code == "APPROVAL_TARGET_MISMATCH"

    res_wrong_ver = promote_staged_candidate(
        store=store,
        lineage_id="lin_alpha",
        staging_id=sid_ok,
        approval_record=rec_ok.model_copy(update={"version_id": "v0099"}),
    )
    assert res_wrong_ver.status == "VALIDATION_FAILED"
    assert res_wrong_ver.error_code == "APPROVAL_TARGET_MISMATCH"

    res_low_rec = promote_staged_candidate(
        store=store,
        lineage_id="lin_alpha",
        staging_id=sid_ok,
        approval_record=rec_ok.model_copy(update={"support_flow_count": 4, "min_support_shots_enforced": 4}),
    )
    assert res_low_rec.status == "VALIDATION_FAILED"
    assert res_low_rec.error_code == "INVALID_SUPPORT_REQUIREMENT" or res_low_rec.error_code == "INSUFFICIENT_SUPPORT_FLOWS"

    res_low_min_arg = promote_staged_candidate(
        store=store,
        lineage_id="lin_alpha",
        staging_id=sid_ok,
        approval_record=rec_ok,
        min_support_shots=3,
    )
    assert res_low_min_arg.status == "VALIDATION_FAILED"
    assert res_low_min_arg.error_code == "INVALID_SUPPORT_REQUIREMENT"

    active = load_active_manifest(store, "lin_alpha")
    assert active is not None and active.active_version_id == "v0001"

def test_regression_gate_and_report_integrity_rejections(tmp_path: Path) -> None:
    store = ModelVersionStore(base_dir=tmp_path)
    _stage_and_promote_baseline(store)

    for dec in ("REJECT", "INCONCLUSIVE"):
        sid, _, rec = _stage_incremental_v2(
            store,
            staging_id=f"dec_{dec.lower()}",
            reg_decision=dec,
            reg_passed=False,
        )
        res = promote_staged_candidate(store=store, lineage_id="lin_alpha", staging_id=sid, approval_record=rec)
        assert res.status == "VALIDATION_FAILED"
        assert res.error_code == "REGRESSION_GATE_FAILED"

    sid_metric_bad, _, rec_metric_bad = _stage_incremental_v2(
        store,
        staging_id="bad_metric",
        reg_decision="APPROVE",
        reg_passed=True,
        old_macro_f1_drop=0.05,
    )
    res_metric_bad = promote_staged_candidate(
        store=store,
        lineage_id="lin_alpha",
        staging_id=sid_metric_bad,
        approval_record=rec_metric_bad,
    )
    assert res_metric_bad.status == "VALIDATION_FAILED"
    assert res_metric_bad.error_code == "REGRESSION_GATE_FAILED"

    sid_norep, _, rec_norep = _stage_incremental_v2(
        store,
        staging_id="no_report",
        include_report_payload=False,
    )
    res_norep = promote_staged_candidate(
        store=store,
        lineage_id="lin_alpha",
        staging_id=sid_norep,
        approval_record=rec_norep,
    )
    assert res_norep.status == "VALIDATION_FAILED"
    assert res_norep.error_code == "MISSING_VERSION_ARTIFACT"

    sid_hash, spath_hash, rec_hash = _stage_incremental_v2(store, staging_id="hash_bad")
    rep_file = spath_hash / REGRESSION_REPORT_FILENAME
    rep_file.write_text(rep_file.read_text(encoding="utf-8") + " ", encoding="utf-8")
    res_hash = promote_staged_candidate(
        store=store,
        lineage_id="lin_alpha",
        staging_id=sid_hash,
        approval_record=rec_hash,
    )
    assert res_hash.status == "VALIDATION_FAILED"
    assert res_hash.error_code == "ARTIFACT_INTEGRITY_MISMATCH"

def test_corruption_encoder_parent_and_overwrite_rejections(tmp_path: Path) -> None:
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
    _stage_and_promote_baseline(store, compat=compat)

    sid_corrupt, spath_corrupt, rec_corrupt = _stage_incremental_v2(store, staging_id="corrupt_proto", compat=compat)
    proto_file = spath_corrupt / PROTOTYPE_BANK_FILENAME
    proto_file.write_bytes(proto_file.read_bytes()[:-2])
    res_corrupt = promote_staged_candidate(
        store=store,
        lineage_id="lin_alpha",
        staging_id=sid_corrupt,
        approval_record=rec_corrupt,
    )
    assert res_corrupt.status == "VALIDATION_FAILED"
    assert res_corrupt.error_code == "ARTIFACT_INTEGRITY_MISMATCH"

    sid_enc, _, rec_enc = _stage_incremental_v2(store, staging_id="bad_enc", compat=compat)
    bad_cfg = GraphTransformerConfig(
        node_dim=len(NODE_FEATURE_COLUMNS),
        edge_dim=len(edge_names),
        hidden_dim=32,
        heads=4,
    )
    res_enc = promote_staged_candidate(
        store=store,
        lineage_id="lin_alpha",
        staging_id=sid_enc,
        approval_record=rec_enc,
        model_config=bad_cfg,
        checkpoint_payload=payload,
        compatibility_spec=spec,
        checkpoint_path=ckpt_path,
    )
    assert res_enc.status == "VALIDATION_FAILED"
    assert res_enc.error_code == "INCOMPATIBLE_ENCODER"

    sid_par, _, rec_par = _stage_incremental_v2(
        store,
        staging_id="bad_parent",
        compat=compat,
        parent_version_id="v0002",
        version_id="v0003",
        version_number=3,
    )
    res_par = promote_staged_candidate(
        store=store,
        lineage_id="lin_alpha",
        staging_id=sid_par,
        approval_record=rec_par,
    )
    assert res_par.status == "VALIDATION_FAILED"
    assert res_par.error_code == "PARENT_VERSION_MISMATCH"

    ts = _iso_now()
    sid_ow, _, _ = store.prepare_staged_candidate(
        lineage=_make_lineage(exp_id="exp_m32_01"),
        version=VersionMetadata(
            version_id="v0001",
            version_number=1,
            parent_version_id=None,
            adaptation_mode="initial_baseline",
            created_at=ts,
        ),
        encoder_compatibility=compat,
        prototype_bank=_make_bank(include_novel=False),
        class_registry=_make_registry(include_novel=False),
        approval=ApprovalMetadata(
            approval_status="APPROVED",
            reviewed=True,
            approved_by="sec_architect",
            approval_timestamp=ts,
            support_flow_count=20,
        ),
        regression_evaluation=RegressionEvaluationReference(evaluated=False, decision="NOT_APPLICABLE", passed=True),
        staging_id="ow_v1",
    )
    res_ow = promote_staged_candidate(
        store=store,
        lineage_id="lin_alpha",
        staging_id=sid_ow,
        approval_record=PromotionApprovalRecord(
            lineage_id="lin_alpha",
            version_id="v0001",
            approval_status="APPROVED",
            reviewed=True,
            approved_by="sec_architect",
            approval_timestamp=ts,
            support_flow_count=20,
        ),
    )
    assert res_ow.status == "VALIDATION_FAILED"
    assert res_ow.error_code == "VERSION_ALREADY_EXISTS"
    active = load_active_manifest(store, "lin_alpha")
    assert active is not None and active.active_version_id == "v0001"

def test_split_failure_between_directory_move_and_active_manifest_switch(tmp_path: Path) -> None:
    store = ModelVersionStore(base_dir=tmp_path)
    _stage_and_promote_baseline(store)
    sid, _, rec = _stage_incremental_v2(store, staging_id="split_fail")

    import app.ml.model_promoter as promoter_mod

    orig_replace = promoter_mod.os.replace

    def _fail_replace(src: Any, dst: Any) -> None:
        raise OSError("Simulated disk I/O error during os.replace")

    promoter_mod.os.replace = _fail_replace
    try:
        res = promote_staged_candidate(
            store=store,
            lineage_id="lin_alpha",
            staging_id=sid,
            approval_record=rec,
        )
    finally:
        promoter_mod.os.replace = orig_replace

    assert res.status == "PROMOTION_FAILED"
    assert res.activated is False
    assert res.version_finalized is True
    assert res.candidate_version_id == "v0002"
    assert res.active_version_id == "v0001"
    assert res.error_code == "ACTIVE_MANIFEST_SWITCH_FAILED"

    assert not list((tmp_path / "lin_alpha").glob("*.tmp"))
    assert (tmp_path / "lin_alpha" / "v0002").is_dir()
    active = load_active_manifest(store, "lin_alpha")
    assert active is not None and active.active_version_id == "v0001"

def test_staging_cannot_be_mistaken_for_active_version(tmp_path: Path) -> None:
    store = ModelVersionStore(base_dir=tmp_path)
    _stage_and_promote_baseline(store)
    sid, spath, _ = _stage_incremental_v2(store, staging_id="staged_only")

    assert store.list_versions("lin_alpha") == ("v0001",)
    assert sid == "staged_only"

    active_file = tmp_path / "lin_alpha" / ACTIVE_MANIFEST_FILENAME
    raw_active = json.loads(active_file.read_text(encoding="utf-8"))
    raw_active["manifest_relative_path"] = f"{spath.name}/{VERSION_MANIFEST_FILENAME}"
    active_file.write_text(json.dumps(raw_active), encoding="utf-8")

    with pytest.raises(AppException) as exc_info:
        load_active_manifest(store, "lin_alpha")
    assert exc_info.value.error_code == "INVALID_ACTIVE_MANIFEST"

def test_concurrent_promotion_protection_and_atomic_reader_consistency(tmp_path: Path) -> None:
    store = ModelVersionStore(base_dir=tmp_path)
    _stage_and_promote_baseline(store)

    sid_a, _, rec_a = _stage_incremental_v2(store, staging_id="race_a")
    sid_b, _, rec_b = _stage_incremental_v2(store, staging_id="race_b")

    entered = threading.Event()
    release = threading.Event()
    import app.ml.model_promoter as promoter_mod

    orig_write = promoter_mod._atomic_write_active_manifest

    def _pausing_write(target_path: Path, active_manifest: Any) -> None:
        entered.set()
        release.wait(timeout=5.0)
        orig_write(target_path, active_manifest)

    promoter_mod._atomic_write_active_manifest = _pausing_write
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_a = pool.submit(
                promote_staged_candidate,
                store=store,
                lineage_id="lin_alpha",
                staging_id=sid_a,
                approval_record=rec_a,
            )
            assert entered.wait(timeout=5.0)

            mid_active = load_active_manifest(store, "lin_alpha")
            assert mid_active is not None and mid_active.active_version_id == "v0001"

            res_b = promote_staged_candidate(
                store=store,
                lineage_id="lin_alpha",
                staging_id=sid_b,
                approval_record=rec_b,
            )
            release.set()
            res_a = fut_a.result(timeout=5.0)
    finally:
        promoter_mod._atomic_write_active_manifest = orig_write

    assert res_a.status == "ACTIVATED" and res_a.activated is True
    assert res_b.status == "PROMOTION_FAILED" and res_b.activated is False
    assert res_b.error_code == "PROMOTION_LOCK_CONTENTION"
    final_active = load_active_manifest(store, "lin_alpha")
    assert final_active is not None and final_active.active_version_id == "v0002"

    lock_file = tmp_path / "lin_alpha" / PROMOTION_LOCK_FILENAME
    sid_c, _, rec_c = _stage_incremental_v2(
        store,
        staging_id="os_lock_test",
        parent_version_id="v0002",
        version_id="v0003",
        version_number=3,
    )
    fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"0")
        os.lseek(fd, 0, os.SEEK_SET)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

        res_locked = promote_staged_candidate(
            store=store,
            lineage_id="lin_alpha",
            staging_id=sid_c,
            approval_record=rec_c,
        )
        assert res_locked.status == "PROMOTION_FAILED"
        assert res_locked.error_code == "PROMOTION_LOCK_CONTENTION"
        assert res_locked.activated is False
    finally:
        os.lseek(fd, 0, os.SEEK_SET)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
