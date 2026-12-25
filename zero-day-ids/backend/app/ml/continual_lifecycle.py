
from __future__ import annotations

import json
import math
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, ValidationError

from app.core.exceptions import AppException
from app.ml.checkpoint_manager import CheckpointCompatibilitySpec
from app.ml.continual_contracts import (
    DEFAULT_MIN_SUPPORT_SHOTS,
    ApprovalMetadata,
    ClassAdaptationRequest,
    ContinualLifecycleReport,
    EmbeddingExtractionSummary,
    LifecycleIntegrityChecks,
    LifecycleStageOutcome,
    ModelLineageMetadata,
    PromotionApprovalRecord,
    PromotionResult,
    PrototypeBankMetadata,
    RegisteredClassEntry,
    RegressionEvaluationReference,
    RegressionGateConfig,
    RepeatedLifecycleReport,
    RollbackAuthorizationRecord,
    RollbackResult,
    VersionMetadata,
    VersionRecoveryReport,
    parse_version_id,
)
from app.ml.embedding_extractor import (
    ExtractedEmbeddings,
    extract_edge_embeddings,
    extract_partition_embeddings,
)
from app.ml.evaluator import _to_json_safe, record_evaluation_to_registry
from app.ml.experiment_registry import ExperimentRegistry
from app.ml.few_shot_episodes import NormalLabelConfig
from app.ml.forgetting_evaluator import (
    VersionRegressionReport,
    evaluate_forgetting_and_regression,
)
from app.ml.graph_dataset import (
    EdgeLabels,
    GraphFeaturePreprocessor,
    LoadedGraphArtifacts,
)
from app.ml.graph_transformer import GraphTransformerConfig, GraphTransformerEncoder
from app.ml.incremental_adapter import (
    add_confirmed_attack_class,
    initialize_class_registry,
)
from app.ml.model_promoter import load_active_manifest, promote_staged_candidate
from app.ml.model_rollback import (
    audit_inactive_versions,
    read_rollback_audit_records,
    rollback_active_version,
)
from app.ml.model_version_store import ModelVersionStore
from app.ml.prototype_classifier import PrototypeBank
from app.ml.pyg_adapter import PyGGraphBundle


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()

def _continual_json_safe(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return _continual_json_safe(obj.model_dump(mode="json"))
    if isinstance(obj, Path):
        return obj.name
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if hasattr(obj, "__dataclass_fields__") and not isinstance(obj, type):
        return _continual_json_safe(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _continual_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_continual_json_safe(v) for v in obj]
    return obj

def _snapshot_encoder(encoder: GraphTransformerEncoder | None) -> dict[str, torch.Tensor] | None:
    if encoder is None:
        return None
    return {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}

def _encoder_unchanged(
    encoder: GraphTransformerEncoder | None,
    snapshot: dict[str, torch.Tensor] | None,
) -> bool:
    if encoder is None or snapshot is None:
        return True
    if encoder.training:
        return False
    current = encoder.state_dict()
    if set(current.keys()) != set(snapshot.keys()):
        return False
    return all(torch.equal(current[k].detach().cpu(), snapshot[k]) for k in snapshot)

def _snapshot_preprocessor(preprocessor: GraphFeaturePreprocessor | None) -> dict[str, Any] | None:
    if preprocessor is None:
        return None
    return {
        "protocol_categories": tuple(preprocessor.protocol_categories),
        "node_feature_names": tuple(preprocessor.node_feature_names),
        "edge_feature_names": tuple(preprocessor.edge_feature_names),
        "fitted_edge_count": int(preprocessor.fitted_edge_count),
        "fitted_node_count": int(preprocessor.fitted_node_count),
        "edge_imputer_stats": np.array(preprocessor.edge_imputer.statistics_, copy=True),
        "node_imputer_stats": np.array(preprocessor.node_imputer.statistics_, copy=True),
        "edge_scaler_scale": np.array(getattr(preprocessor.edge_scaler, "scale_", np.array([])), copy=True),
        "node_scaler_scale": np.array(getattr(preprocessor.node_scaler, "scale_", np.array([])), copy=True),
    }

def _preprocessor_unchanged(
    preprocessor: GraphFeaturePreprocessor | None,
    snapshot: dict[str, Any] | None,
) -> bool:
    if preprocessor is None or snapshot is None:
        return True
    current = _snapshot_preprocessor(preprocessor)
    assert current is not None
    for scalar_key in (
        "protocol_categories",
        "node_feature_names",
        "edge_feature_names",
        "fitted_edge_count",
        "fitted_node_count",
    ):
        if current[scalar_key] != snapshot[scalar_key]:
            return False
    for arr_key in ("edge_imputer_stats", "node_imputer_stats", "edge_scaler_scale", "node_scaler_scale"):
        if not np.array_equal(current[arr_key], snapshot[arr_key], equal_nan=True):
            return False
    return True

def registry_from_prototype_metadata(
    proto_meta: PrototypeBankMetadata,
    bank: PrototypeBank,
) -> tuple[RegisteredClassEntry, ...]:
    if not proto_meta.class_id_by_name:
        return initialize_class_registry(bank)

    novel_set = set(bank.novel_classes)
    entries: list[RegisteredClassEntry] = []
    for idx, cls_name in enumerate(bank.class_names):
        entries.append(
            RegisteredClassEntry(
                class_id=int(proto_meta.class_id_by_name[cls_name]),
                class_name=cls_name,
                normalized_name=cls_name.strip().lower(),
                role="novel" if cls_name in novel_set else "known",
                support_count=int(bank.support_counts[cls_name]),
                prototype_index=idx,
                support_flow_ids=tuple(proto_meta.support_flow_ids_by_class.get(cls_name, ())),
            )
        )
    return tuple(entries)

def _summarize_regression_report(report: VersionRegressionReport) -> dict[str, Any]:
    base_old = report.baseline_metrics.old_class_metrics
    cand_old = report.candidate_metrics.old_class_metrics
    return {
        "decision": report.decision,
        "passed": report.passed,
        "threshold": report.threshold,
        "metric_deltas": dict(report.metric_deltas),
        "failure_reasons": list(report.failure_reasons),
        "undefined_reasons": dict(report.undefined_reasons),
        "old_class_macro_f1_baseline": base_old.macro_f1 if base_old else None,
        "old_class_macro_f1_candidate": cand_old.macro_f1 if cand_old else None,
        "old_class_balanced_acc_baseline": base_old.balanced_accuracy if base_old else None,
        "old_class_balanced_acc_candidate": cand_old.balanced_accuracy if cand_old else None,
        "benign_attack_rate_baseline": report.baseline_metrics.benign_attack_rate,
        "benign_attack_rate_candidate": report.candidate_metrics.benign_attack_rate,
        "benign_unknown_rate_candidate": report.candidate_metrics.benign_unknown_rate,
        "new_class_recall": report.candidate_metrics.new_class_recall,
        "new_class_precision": report.candidate_metrics.new_class_precision,
        "new_class_f1": report.candidate_metrics.new_class_f1,
        "gate_results": [_to_json_safe(g) for g in report.gate_results],
    }

def _extract_embeddings_from_source(
    *,
    label: str,
    encoder: GraphTransformerEncoder | None,
    preprocessor: GraphFeaturePreprocessor | None,
    partition_view: LoadedGraphArtifacts | None,
    bundle: PyGGraphBundle | None,
    preextracted: ExtractedEmbeddings | None,
    device: str,
    checkpoint_metadata: dict[str, Any] | None,
) -> ExtractedEmbeddings:
    if preextracted is not None:
        return preextracted
    if encoder is not None and partition_view is not None and preprocessor is not None:
        return extract_partition_embeddings(
            partition_view=partition_view,
            preprocessor=preprocessor,
            encoder=encoder,
            device=device,
            checkpoint_metadata=checkpoint_metadata,
        )
    if encoder is not None and bundle is not None:
        return extract_edge_embeddings(
            encoder,
            bundle,
            device=device,
            checkpoint_metadata=checkpoint_metadata,
        )
    raise AppException(
        message=f"Missing frozen extraction inputs for '{label}' flows.",
        status_code=400,
        error_code="MISSING_EXTRACTION_SOURCE",
    )

def _verify_historical_versions_intact(
    store: ModelVersionStore,
    lineage_id: str,
    version_ids: Sequence[str],
) -> bool:
    for vid in version_ids:
        vdir = store.resolve_version_dir(lineage_id, vid)
        try:
            store.verify_directory_integrity(
                vdir,
                expected_lineage_id=lineage_id,
                expected_version_id=vid,
                is_staging=False,
            )
        except AppException:
            return False
    return True

def _verify_audit_consistency(
    store: ModelVersionStore,
    lineage_id: str,
    rollback_res: RollbackResult | None,
) -> tuple[bool, dict[str, Any]]:
    try:
        records = read_rollback_audit_records(store, lineage_id)
    except (OSError, ValueError, TypeError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return False, {"error_code": "AUDIT_READ_FAILED", "error_message": str(exc)}

    details: dict[str, Any] = {"total_audit_records": len(records)}
    if rollback_res is None:
        details["rollback_audit_checked"] = False
        return True, details

    if not rollback_res.audit_recorded:
        details["rollback_audit_checked"] = True
        details["audit_error_code"] = rollback_res.audit_error_code
        details["audit_error_message"] = rollback_res.audit_error_message
        return False, details

    assert rollback_res.audit_record is not None
    expected_id = rollback_res.audit_record.audit_id
    matched = [r for r in records if r.audit_id == expected_id]
    if len(matched) != 1:
        details["rollback_audit_checked"] = True
        details["error_code"] = "AUDIT_RECORD_MISSING"
        return False, details

    persisted = matched[0]
    expected_ok = persisted.operation_status == "SUCCEEDED"
    consistent = (
        expected_ok == rollback_res.restored
        and persisted.target_version == rollback_res.target_version_id
        and persisted.previous_active_version == rollback_res.previous_active_version_id
        and persisted.error_code == rollback_res.error_code
    )
    details["rollback_audit_checked"] = True
    details["audit_id"] = persisted.audit_id
    details["persisted_status"] = persisted.operation_status
    return consistent, details

@dataclass(frozen=True)
class ContinualStepSpec:

    adaptation_request: ClassAdaptationRequest
    eval_edge_labels: EdgeLabels
    candidate_approval_metadata: ApprovalMetadata
    promotion_approval_record: PromotionApprovalRecord | None
    threshold: float
    normal_label_config: NormalLabelConfig
    support_embeddings: ExtractedEmbeddings | None = None
    evaluation_embeddings: ExtractedEmbeddings | None = None
    support_partition_view: LoadedGraphArtifacts | None = None
    eval_partition_view: LoadedGraphArtifacts | None = None
    support_bundle: PyGGraphBundle | None = None
    eval_bundle: PyGGraphBundle | None = None
    gate_config: RegressionGateConfig | None = None
    staging_id: str | None = None

def run_continual_adaptation_lifecycle(
    *,
    store: ModelVersionStore,
    lineage_id: str,
    adaptation_request: ClassAdaptationRequest,
    eval_edge_labels: EdgeLabels,
    threshold: float,
    normal_label_config: NormalLabelConfig,
    candidate_approval_metadata: ApprovalMetadata,
    promotion_approval_record: PromotionApprovalRecord | None,
    gate_config: RegressionGateConfig | None = None,
    encoder: GraphTransformerEncoder | None = None,
    preprocessor: GraphFeaturePreprocessor | None = None,
    model_config: GraphTransformerConfig | None = None,
    checkpoint_payload: dict[str, Any] | None = None,
    compatibility_spec: CheckpointCompatibilitySpec | None = None,
    checkpoint_path: Path | None = None,
    support_partition_view: LoadedGraphArtifacts | None = None,
    eval_partition_view: LoadedGraphArtifacts | None = None,
    support_bundle: PyGGraphBundle | None = None,
    eval_bundle: PyGGraphBundle | None = None,
    support_embeddings: ExtractedEmbeddings | None = None,
    evaluation_embeddings: ExtractedEmbeddings | None = None,
    regression_baseline_version_id: str | None = None,
    perform_rollback: bool = False,
    rollback_target_version_id: str | None = None,
    rollback_authorization: RollbackAuthorizationRecord | None = None,
    experiment_registry: ExperimentRegistry | None = None,
    experiment_id: str | None = None,
    run_id: str | None = None,
    staging_id: str | None = None,
    min_support_shots: int = DEFAULT_MIN_SUPPORT_SHOTS,
    device: str = "cpu",
    skipped_scenarios: tuple[str, ...] = (),
    limitations: tuple[str, ...] = (),
) -> ContinualLifecycleReport:
    started_at = _utc_now()
    resolved_run_id = run_id or f"lifecycle_{uuid.uuid4().hex[:12]}"
    resolved_model_cfg = model_config or (encoder.config if encoder is not None else None)
    enc_snapshot = _snapshot_encoder(encoder)
    prep_snapshot = _snapshot_preprocessor(preprocessor)

    stages: list[LifecycleStageOutcome] = []
    initial_versions: tuple[str, ...] = ()
    active_initial: str | None = None
    baseline_version_id: str | None = None
    candidate_vid: str | None = None
    extraction_summary: EmbeddingExtractionSummary | None = None
    adaptation_summary: dict[str, Any] | None = None
    reg_decision: Literal["APPROVE", "REJECT", "INCONCLUSIVE", "NOT_RUN"] = "NOT_RUN"
    reg_metrics_dict: dict[str, Any] | None = None
    approval_status_str: Literal["PASSED", "FAILED", "NOT_RUN"] = "NOT_RUN"
    approval_err: str | None = None
    promo_res: PromotionResult | None = None
    active_after_promo: str | None = None
    rollback_auth_status: Literal["PASSED", "FAILED", "NOT_REQUESTED", "NOT_RUN"] = (
        "NOT_RUN" if perform_rollback else "NOT_REQUESTED"
    )
    rollback_err: str | None = None
    rollback_res: RollbackResult | None = None
    active_after_rb: str | None = None

    baseline_bank_unchanged = True
    candidate_bank_distinct = False
    support_query_disjoint = True
    approval_before_promotion = False
    final_status: Literal["SUCCEEDED", "FAILED", "REJECTED"] = "FAILED"
    final_passed = False
    final_err_code: str | None = None
    final_err_msg: str | None = None

    def _finish() -> ContinualLifecycleReport:
        enc_ok = _encoder_unchanged(encoder, enc_snapshot)
        prep_ok = _preprocessor_unchanged(preprocessor, prep_snapshot)

        recovery_report: VersionRecoveryReport | None = None
        try:
            recovery_report = audit_inactive_versions(
                store=store,
                lineage_id=lineage_id,
                model_config=resolved_model_cfg,
                checkpoint_payload=checkpoint_payload,
                compatibility_spec=compatibility_spec,
                checkpoint_path=checkpoint_path,
                record_audit=False,
            )
        except AppException:
            recovery_report = None

        hist_ok = _verify_historical_versions_intact(store, lineage_id, initial_versions)
        audit_ok, audit_details = _verify_audit_consistency(store, lineage_id, rollback_res)
        if not audit_ok:
            stages.append(
                LifecycleStageOutcome(
                    stage_name="audit_consistency_verification",
                    status="FAILED",
                    passed=False,
                    error_code=audit_details.get("error_code") or audit_details.get("audit_error_code"),
                    error_message=audit_details.get("audit_error_message") or "Audit consistency verification failed.",
                    started_at=_utc_now(),
                    completed_at=_utc_now(),
                    details=audit_details,
                )
            )
        else:
            stages.append(
                LifecycleStageOutcome(
                    stage_name="audit_consistency_verification",
                    status="SUCCEEDED",
                    passed=True,
                    started_at=_utc_now(),
                    completed_at=_utc_now(),
                    details=audit_details,
                )
            )

        out_status = final_status
        out_passed = final_passed and audit_ok and enc_ok and prep_ok and hist_ok
        out_err_code = final_err_code
        out_err_msg = final_err_msg
        if final_passed and not audit_ok:
            out_status = "FAILED"
            out_err_code = str(audit_details.get("audit_error_code") or audit_details.get("error_code") or "AUDIT_WRITE_FAILED")
            out_err_msg = str(audit_details.get("audit_error_message") or "Audit persistence or verification failed.")

        integrity = LifecycleIntegrityChecks(
            encoder_weights_unchanged=enc_ok,
            preprocessor_unchanged=prep_ok,
            baseline_bank_unchanged=baseline_bank_unchanged,
            candidate_bank_distinct=candidate_bank_distinct,
            support_query_disjoint=support_query_disjoint,
            approval_before_promotion=approval_before_promotion,
            historical_versions_immutable=hist_ok,
            audit_consistent=audit_ok,
        )

        report_obj = ContinualLifecycleReport(
            run_id=resolved_run_id,
            experiment_id=experiment_id,
            lineage_id=lineage_id,
            started_at=started_at,
            completed_at=_utc_now(),
            overall_status=out_status,
            overall_passed=out_passed,
            baseline_version_id=baseline_version_id,
            active_version_initial=active_initial,
            candidate_version_id=candidate_vid,
            new_class_name=adaptation_request.class_name,
            added_classes=(
                (adaptation_request.class_name,)
                if promo_res is not None and promo_res.activated
                else ()
            ),
            reviewed_support_count=len(adaptation_request.support_examples),
            support_flow_ids=extraction_summary.flow_ids if extraction_summary else (),
            extraction_result=extraction_summary,
            adaptation_result_summary=adaptation_summary,
            regression_decision=reg_decision,
            regression_metrics=reg_metrics_dict,
            approval_validation_status=approval_status_str,
            approval_error_code=approval_err,
            promotion_result=promo_res,
            active_version_after_promotion=active_after_promo,
            rollback_requested=perform_rollback,
            rollback_authorization_status=rollback_auth_status,
            rollback_error_code=rollback_err,
            rollback_result=rollback_res,
            active_version_after_rollback=active_after_rb,
            recovery_audit_report=recovery_report,
            integrity_checks=integrity,
            audit_consistency_verified=audit_ok,
            audit_consistency_details=audit_details,
            stage_outcomes=tuple(stages),
            error_code=out_err_code,
            error_message=out_err_msg,
            skipped_scenarios=skipped_scenarios,
            limitations=limitations,
        )

        if experiment_registry is not None and experiment_id is not None:
            stage_name = f"continual_{resolved_run_id}"
            safe_stage = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in stage_name)
            expected_artifact = f"evaluation_report_{safe_stage}.json"
            report_obj = ContinualLifecycleReport(
                **{
                    **report_obj.__dict__,
                    "report_artifact_name": expected_artifact,
                }
            )
            scalar: dict[str, float | int | str] = {
                "overall_status": report_obj.overall_status,
                "overall_passed": int(report_obj.overall_passed),
                "reviewed_support_count": report_obj.reviewed_support_count,
                "regression_decision": report_obj.regression_decision,
                "encoder_unchanged": int(enc_ok),
            }
            if reg_metrics_dict and reg_metrics_dict.get("new_class_recall") is not None:
                scalar["new_class_recall"] = float(reg_metrics_dict["new_class_recall"])
            if reg_metrics_dict and reg_metrics_dict["metric_deltas"].get("old_macro_f1_drop") is not None:
                scalar["old_macro_f1_drop"] = float(reg_metrics_dict["metric_deltas"]["old_macro_f1_drop"])
            record_evaluation_to_registry(
                experiment_registry,
                experiment_id,
                _continual_json_safe(report_obj),
                stage_name=stage_name,
                scalar_metrics=scalar,
            )
        return report_obj

    s1_start = _utc_now()
    try:
        initial_versions = store.list_versions(lineage_id)
        active_manifest = load_active_manifest(store, lineage_id)
        if active_manifest is None:
            raise AppException(
                message=f"No active_manifest.json exists for lineage '{lineage_id}'.",
                status_code=404,
                error_code="ACTIVE_MANIFEST_NOT_FOUND",
            )
        active_initial = active_manifest.active_version_id
        active_doc, active_bank = store.load_verified_version(
            lineage_id,
            active_initial,
            model_config=resolved_model_cfg,
            checkpoint_payload=checkpoint_payload,
            compatibility_spec=compatibility_spec,
            checkpoint_path=checkpoint_path,
        )
        active_bank_clone = active_bank.prototypes.clone()
        existing_registry = registry_from_prototype_metadata(active_doc.prototype_bank, active_bank)

        if regression_baseline_version_id is not None:
            _, regression_base_bank = store.load_verified_version(
                lineage_id,
                regression_baseline_version_id,
                model_config=resolved_model_cfg,
                checkpoint_payload=checkpoint_payload,
                compatibility_spec=compatibility_spec,
                checkpoint_path=checkpoint_path,
            )
            baseline_version_id = regression_baseline_version_id
        else:
            regression_base_bank = active_bank
            baseline_version_id = active_initial

        stages.append(
            LifecycleStageOutcome(
                stage_name="load_active_model",
                status="SUCCEEDED",
                passed=True,
                started_at=s1_start,
                completed_at=_utc_now(),
                details={"active_version": active_initial, "regression_baseline": baseline_version_id},
            )
        )
    except AppException as exc:
        final_status = "FAILED"
        final_err_code = exc.error_code
        final_err_msg = exc.message
        stages.append(
            LifecycleStageOutcome(
                stage_name="load_active_model",
                status="FAILED",
                passed=False,
                error_code=exc.error_code,
                error_message=exc.message,
                started_at=s1_start,
                completed_at=_utc_now(),
            )
        )
        return _finish()

    s2_start = _utc_now()
    try:
        support_embs = _extract_embeddings_from_source(
            label="support",
            encoder=encoder,
            preprocessor=preprocessor,
            partition_view=support_partition_view,
            bundle=support_bundle,
            preextracted=support_embeddings,
            device=device,
            checkpoint_metadata=checkpoint_payload,
        )
        eval_embs = _extract_embeddings_from_source(
            label="evaluation",
            encoder=encoder,
            preprocessor=preprocessor,
            partition_view=eval_partition_view,
            bundle=eval_bundle,
            preextracted=evaluation_embeddings,
            device=device,
            checkpoint_metadata=checkpoint_payload,
        )
        extraction_summary = EmbeddingExtractionSummary(
            num_flows=int(support_embs.embeddings.shape[0]),
            embedding_dim=int(support_embs.embeddings.shape[1]) if support_embs.embeddings.ndim == 2 else 0,
            flow_ids=tuple(int(x) for x in support_embs.flow_ids.tolist()),
            encoder_weights_unchanged=_encoder_unchanged(encoder, enc_snapshot),
            preprocessor_unchanged=_preprocessor_unchanged(preprocessor, prep_snapshot),
        )
        stages.append(
            LifecycleStageOutcome(
                stage_name="extract_frozen_embeddings",
                status="SUCCEEDED",
                passed=True,
                started_at=s2_start,
                completed_at=_utc_now(),
                details={
                    "support_flows": extraction_summary.num_flows,
                    "eval_flows": int(eval_embs.embeddings.shape[0]),
                },
            )
        )
    except AppException as exc:
        final_status = "FAILED"
        final_err_code = exc.error_code
        final_err_msg = exc.message
        active_after_promo = active_initial
        stages.append(
            LifecycleStageOutcome(
                stage_name="extract_frozen_embeddings",
                status="FAILED",
                passed=False,
                error_code=exc.error_code,
                error_message=exc.message,
                started_at=s2_start,
                completed_at=_utc_now(),
            )
        )
        return _finish()

    s3_start = _utc_now()
    try:
        update_res = add_confirmed_attack_class(
            existing_bank=active_bank,
            request=adaptation_request,
            class_registry=existing_registry,
            support_embeddings=support_embs,
            device=device,
        )
        baseline_bank_unchanged = bool(torch.equal(active_bank.prototypes, active_bank_clone))
        candidate_bank_distinct = (
            update_res.updated_bank is not active_bank
            and len(update_res.updated_bank.class_names) == len(active_bank.class_names) + 1
        )
        adaptation_summary = {
            "added_class_id": update_res.added_class_id,
            "added_class_name": update_res.added_class_name,
            "support_count": update_res.support_count,
            "support_flow_ids": list(update_res.support_flow_ids),
            "prototype_norm": update_res.prototype_norm,
            "metadata": dict(update_res.metadata),
        }
        stages.append(
            LifecycleStageOutcome(
                stage_name="incremental_adaptation",
                status="SUCCEEDED",
                passed=True,
                started_at=s3_start,
                completed_at=_utc_now(),
                details={"added_class_name": update_res.added_class_name, "support_count": update_res.support_count},
            )
        )
    except AppException as exc:
        final_status = "FAILED"
        final_err_code = exc.error_code
        final_err_msg = exc.message
        active_after_promo = active_initial
        baseline_bank_unchanged = bool(torch.equal(active_bank.prototypes, active_bank_clone))
        stages.append(
            LifecycleStageOutcome(
                stage_name="incremental_adaptation",
                status="FAILED",
                passed=False,
                error_code=exc.error_code,
                error_message=exc.message,
                started_at=s3_start,
                completed_at=_utc_now(),
            )
        )
        return _finish()

    s4_start = _utc_now()
    try:
        reg_report = evaluate_forgetting_and_regression(
            baseline_bank=regression_base_bank,
            candidate_bank=update_res.updated_bank,
            new_class_name=adaptation_request.class_name,
            evaluation_embeddings=eval_embs,
            edge_labels=eval_edge_labels,
            threshold=threshold,
            normal_label_config=normal_label_config,
            gate_config=gate_config,
            update_result=update_res,
            class_registry=update_res.updated_registry,
        )
        reg_decision = reg_report.decision
        reg_metrics_dict = _summarize_regression_report(reg_report)
        if reg_report.decision != "APPROVE" or not reg_report.passed:
            err_code = (
                "REGRESSION_GATE_INCONCLUSIVE"
                if reg_report.decision == "INCONCLUSIVE"
                else "REGRESSION_GATE_REJECTED"
            )
            err_msg = "; ".join(reg_report.failure_reasons) or f"Regression gate decision: {reg_report.decision}"
            final_status = "REJECTED"
            final_err_code = err_code
            final_err_msg = err_msg
            active_after_promo = active_initial
            stages.append(
                LifecycleStageOutcome(
                    stage_name="regression_evaluation",
                    status="FAILED",
                    passed=False,
                    error_code=err_code,
                    error_message=err_msg,
                    started_at=s4_start,
                    completed_at=_utc_now(),
                    details={"decision": reg_report.decision},
                )
            )
            return _finish()

        stages.append(
            LifecycleStageOutcome(
                stage_name="regression_evaluation",
                status="SUCCEEDED",
                passed=True,
                started_at=s4_start,
                completed_at=_utc_now(),
                details={
                    "decision": reg_report.decision,
                    "new_class_recall": reg_metrics_dict.get("new_class_recall"),
                    "old_macro_f1_drop": reg_metrics_dict["metric_deltas"].get("old_macro_f1_drop"),
                },
            )
        )
    except AppException as exc:
        if exc.error_code == "SUPPORT_QUERY_OVERLAP":
            support_query_disjoint = False
        final_status = "FAILED"
        final_err_code = exc.error_code
        final_err_msg = exc.message
        active_after_promo = active_initial
        stages.append(
            LifecycleStageOutcome(
                stage_name="regression_evaluation",
                status="FAILED",
                passed=False,
                error_code=exc.error_code,
                error_message=exc.message,
                started_at=s4_start,
                completed_at=_utc_now(),
            )
        )
        return _finish()

    s5_start = _utc_now()
    try:
        candidate_vid = store.next_version_id(lineage_id)
        candidate_num = parse_version_id(candidate_vid)
        resolved_staging_id, _, _ = store.prepare_staged_candidate(
            lineage=ModelLineageMetadata(
                lineage_id=lineage_id,
                base_experiment_id=active_doc.lineage.base_experiment_id,
                zero_day_protocol=active_doc.lineage.zero_day_protocol,
                dataset_id=active_doc.lineage.dataset_id,
                description=f"Incremental adaptation adding {update_res.added_class_name}",
                created_at=active_doc.lineage.created_at,
            ),
            version=VersionMetadata(
                version_id=candidate_vid,
                version_number=candidate_num,
                parent_version_id=active_initial,
                adaptation_mode="incremental_prototype",
                added_class_name=update_res.added_class_name,
                added_class_id=update_res.added_class_id,
                created_at=_utc_now(),
                created_by=candidate_approval_metadata.approved_by or "ml_pipeline",
            ),
            encoder_compatibility=active_doc.encoder_compatibility,
            prototype_bank=update_res.updated_bank,
            approval=candidate_approval_metadata,
            regression_evaluation=RegressionEvaluationReference(
                evaluated=True,
                decision=reg_report.decision,
                passed=reg_report.passed,
                threshold=reg_report.threshold,
                evaluation_flow_count=len(reg_report.evaluation_flow_ids),
                old_macro_f1_drop=reg_report.metric_deltas.get("old_macro_f1_drop"),
                benign_attack_increase=reg_report.metric_deltas.get("benign_attack_increase"),
                new_class_recall=reg_report.metric_deltas.get("new_class_recall"),
                failure_reasons=reg_report.failure_reasons,
            ),
            regression_report_payload=reg_report,
            class_registry=update_res.updated_registry,
            staging_id=staging_id or f"life_{resolved_run_id}",
        )
        stages.append(
            LifecycleStageOutcome(
                stage_name="stage_candidate_version",
                status="SUCCEEDED",
                passed=True,
                started_at=s5_start,
                completed_at=_utc_now(),
                details={"candidate_version_id": candidate_vid, "staging_id": resolved_staging_id},
            )
        )
    except (AppException, ValidationError, ValueError) as exc:
        err_code = exc.error_code if isinstance(exc, AppException) else "INVALID_VERSION_MANIFEST"
        err_msg = exc.message if isinstance(exc, AppException) else str(exc)
        final_status = "FAILED"
        final_err_code = err_code
        final_err_msg = err_msg
        active_after_promo = active_initial
        stages.append(
            LifecycleStageOutcome(
                stage_name="stage_candidate_version",
                status="FAILED",
                passed=False,
                error_code=err_code,
                error_message=err_msg,
                started_at=s5_start,
                completed_at=_utc_now(),
            )
        )
        return _finish()

    s6_start = _utc_now()
    promo_res = promote_staged_candidate(
        store=store,
        lineage_id=lineage_id,
        staging_id=resolved_staging_id,
        approval_record=promotion_approval_record,
        gate_config=gate_config,
        model_config=resolved_model_cfg,
        checkpoint_payload=checkpoint_payload,
        compatibility_spec=compatibility_spec,
        checkpoint_path=checkpoint_path,
        expected_version_id=candidate_vid,
        min_support_shots=min_support_shots,
    )
    active_after_promo = promo_res.active_version_id
    if promo_res.activated:
        approval_status_str = "PASSED"
        approval_before_promotion = True
        stages.append(
            LifecycleStageOutcome(
                stage_name="promote_candidate_version",
                status="SUCCEEDED",
                passed=True,
                started_at=s6_start,
                completed_at=_utc_now(),
                details={"active_version": active_after_promo, "status": promo_res.status},
            )
        )
    else:
        if promo_res.error_code in {
            "UNAPPROVED_CANDIDATE",
            "APPROVAL_TARGET_MISMATCH",
            "INSUFFICIENT_SUPPORT_FLOWS",
            "INVALID_SUPPORT_REQUIREMENT",
        }:
            approval_status_str = "FAILED"
            approval_err = promo_res.error_code
        else:
            approval_status_str = "PASSED" if promo_res.error_code != "PROMOTION_LOCK_CONTENTION" else "NOT_RUN"
        final_status = "FAILED"
        final_err_code = promo_res.error_code
        final_err_msg = promo_res.error_message
        stages.append(
            LifecycleStageOutcome(
                stage_name="promote_candidate_version",
                status="FAILED",
                passed=False,
                error_code=promo_res.error_code,
                error_message=promo_res.error_message,
                started_at=s6_start,
                completed_at=_utc_now(),
                details={"promotion_status": promo_res.status},
            )
        )
        return _finish()

    if not perform_rollback:
        stages.append(
            LifecycleStageOutcome(
                stage_name="explicit_rollback",
                status="SKIPPED",
                passed=True,
                started_at=_utc_now(),
                completed_at=_utc_now(),
                details={"reason": "perform_rollback=False"},
            )
        )
        final_status = "SUCCEEDED"
        final_passed = True
        return _finish()

    s7_start = _utc_now()
    if rollback_target_version_id is None:
        rollback_auth_status = "FAILED"
        rollback_err = "ROLLBACK_TARGET_REQUIRED"
        final_status = "FAILED"
        final_err_code = "ROLLBACK_TARGET_REQUIRED"
        final_err_msg = "perform_rollback=True requires rollback_target_version_id."
        active_after_rb = active_after_promo
        stages.append(
            LifecycleStageOutcome(
                stage_name="explicit_rollback",
                status="FAILED",
                passed=False,
                error_code=final_err_code,
                error_message=final_err_msg,
                started_at=s7_start,
                completed_at=_utc_now(),
            )
        )
        return _finish()

    rollback_res = rollback_active_version(
        store=store,
        lineage_id=lineage_id,
        target_version_id=rollback_target_version_id,
        authorization=rollback_authorization,
        model_config=resolved_model_cfg,
        checkpoint_payload=checkpoint_payload,
        compatibility_spec=compatibility_spec,
        checkpoint_path=checkpoint_path,
    )
    active_after_rb = rollback_res.active_version_id
    if rollback_res.restored:
        rollback_auth_status = "PASSED"
        final_status = "SUCCEEDED"
        final_passed = True
        stages.append(
            LifecycleStageOutcome(
                stage_name="explicit_rollback",
                status="SUCCEEDED",
                passed=True,
                started_at=s7_start,
                completed_at=_utc_now(),
                details={
                    "target_version_id": rollback_target_version_id,
                    "active_version": active_after_rb,
                },
            )
        )
    else:
        rollback_auth_status = (
            "FAILED"
            if rollback_res.error_code
            in {"ROLLBACK_UNAUTHORIZED", "ROLLBACK_TARGET_MISMATCH", "ROLLBACK_REASON_REQUIRED"}
            else "NOT_RUN"
        )
        rollback_err = rollback_res.error_code
        final_status = "FAILED"
        final_err_code = rollback_res.error_code
        final_err_msg = rollback_res.error_message
        stages.append(
            LifecycleStageOutcome(
                stage_name="explicit_rollback",
                status="FAILED",
                passed=False,
                error_code=rollback_res.error_code,
                error_message=rollback_res.error_message,
                started_at=s7_start,
                completed_at=_utc_now(),
                details={"rollback_status": rollback_res.status},
            )
        )

    return _finish()

def run_repeated_continual_lifecycle(
    *,
    store: ModelVersionStore,
    lineage_id: str,
    steps: Sequence[ContinualStepSpec],
    encoder: GraphTransformerEncoder | None = None,
    preprocessor: GraphFeaturePreprocessor | None = None,
    model_config: GraphTransformerConfig | None = None,
    checkpoint_payload: dict[str, Any] | None = None,
    compatibility_spec: CheckpointCompatibilitySpec | None = None,
    checkpoint_path: Path | None = None,
    regression_baseline_version_id: str | None = None,
    rollback_target_version_id: str | None = None,
    rollback_authorization: RollbackAuthorizationRecord | None = None,
    experiment_registry: ExperimentRegistry | None = None,
    experiment_id: str | None = None,
    run_id: str | None = None,
    device: str = "cpu",
) -> RepeatedLifecycleReport:
    resolved_run_id = run_id or f"repeated_{uuid.uuid4().hex[:12]}"
    enc_snapshot = _snapshot_encoder(encoder)
    resolved_model_cfg = model_config or (encoder.config if encoder is not None else None)

    initial_active = load_active_manifest(store, lineage_id)
    initial_vid = initial_active.active_version_id if initial_active is not None else None
    reg_base_vid = regression_baseline_version_id or initial_vid

    step_reports: list[ContinualLifecycleReport] = []
    added_classes: list[str] = []
    all_passed = True

    for idx, step in enumerate(steps):
        step_rep = run_continual_adaptation_lifecycle(
            store=store,
            lineage_id=lineage_id,
            adaptation_request=step.adaptation_request,
            eval_edge_labels=step.eval_edge_labels,
            threshold=step.threshold,
            normal_label_config=step.normal_label_config,
            candidate_approval_metadata=step.candidate_approval_metadata,
            promotion_approval_record=step.promotion_approval_record,
            gate_config=step.gate_config,
            encoder=encoder,
            preprocessor=preprocessor,
            model_config=resolved_model_cfg,
            checkpoint_payload=checkpoint_payload,
            compatibility_spec=compatibility_spec,
            checkpoint_path=checkpoint_path,
            support_partition_view=step.support_partition_view,
            eval_partition_view=step.eval_partition_view,
            support_bundle=step.support_bundle,
            eval_bundle=step.eval_bundle,
            support_embeddings=step.support_embeddings,
            evaluation_embeddings=step.evaluation_embeddings,
            regression_baseline_version_id=reg_base_vid,
            perform_rollback=False,
            run_id=f"{resolved_run_id}_step{idx + 1}",
            staging_id=step.staging_id,
            device=device,
        )
        step_reports.append(step_rep)
        if not step_rep.overall_passed:
            all_passed = False
            break
        added_classes.extend(step_rep.added_classes)

    post_promo_active = load_active_manifest(store, lineage_id)
    post_promo_vid = post_promo_active.active_version_id if post_promo_active is not None else None

    rb_res: RollbackResult | None = None
    if all_passed and rollback_target_version_id is not None:
        rb_res = rollback_active_version(
            store=store,
            lineage_id=lineage_id,
            target_version_id=rollback_target_version_id,
            authorization=rollback_authorization,
            model_config=resolved_model_cfg,
            checkpoint_payload=checkpoint_payload,
            compatibility_spec=compatibility_spec,
            checkpoint_path=checkpoint_path,
        )
        if not rb_res.restored or not rb_res.audit_recorded:
            all_passed = False

    final_active = load_active_manifest(store, lineage_id)
    final_active_vid = final_active.active_version_id if final_active is not None else None
    final_recovery = audit_inactive_versions(
        store=store,
        lineage_id=lineage_id,
        model_config=resolved_model_cfg,
        checkpoint_payload=checkpoint_payload,
        compatibility_spec=compatibility_spec,
        checkpoint_path=checkpoint_path,
        record_audit=False,
    )
    enc_ok = _encoder_unchanged(encoder, enc_snapshot)
    all_passed = all_passed and enc_ok

    report = RepeatedLifecycleReport(
        run_id=resolved_run_id,
        lineage_id=lineage_id,
        initial_active_version=initial_vid,
        step_reports=tuple(step_reports),
        added_classes=tuple(added_classes),
        active_version_after_promotions=post_promo_vid,
        rollback_report=rb_res,
        final_active_version=final_active_vid,
        final_recovery_report=final_recovery,
        encoder_weights_unchanged=enc_ok,
        all_steps_passed=all_passed,
    )

    if experiment_registry is not None and experiment_id is not None:
        stage_name = f"continual_{resolved_run_id}"
        safe_stage = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in stage_name)
        expected_artifact = f"evaluation_report_{safe_stage}.json"
        report = RepeatedLifecycleReport(
            **{
                **report.__dict__,
                "report_artifact_name": expected_artifact,
            }
        )
        record_evaluation_to_registry(
            experiment_registry,
            experiment_id,
            _continual_json_safe(report),
            stage_name=stage_name,
            scalar_metrics={
                "num_steps": len(step_reports),
                "all_steps_passed": int(all_passed),
                "encoder_unchanged": int(enc_ok),
            },
        )
    return report
