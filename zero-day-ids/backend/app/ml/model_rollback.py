
from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import status

from app.core.exceptions import AppException
from app.ml.checkpoint_manager import CheckpointCompatibilitySpec
from app.ml.continual_contracts import (
    ActiveVersionManifest,
    InactiveVersionInspection,
    RecoveryAuthorizationRecord,
    RollbackAuditRecord,
    RollbackAuthorizationRecord,
    RollbackResult,
    VersionRecoveryReport,
    parse_version_id,
)
from app.ml.graph_transformer import GraphTransformerConfig
from app.ml.model_promoter import (
    ACTIVE_MANIFEST_FILENAME,
    LineagePromotionLock,
    _atomic_write_active_manifest,
    _validate_iso_ts_or_raise,
    load_active_manifest,
)
from app.ml.model_version_store import (
    VERSION_MANIFEST_FILENAME,
    ModelVersionStore,
    VersionArtifactCheckResult,
    compute_file_sha256,
    validate_encoder_compatibility,
)

ROLLBACK_AUDIT_FILENAME = "rollback_audit.jsonl"

def _append_audit_record_atomically(
    lineage_path: Path,
    record: RollbackAuditRecord,
) -> tuple[bool, str | None, str | None]:
    lineage_path.mkdir(parents=True, exist_ok=True)
    audit_path = lineage_path / ROLLBACK_AUDIT_FILENAME
    tmp_path = lineage_path / f".{ROLLBACK_AUDIT_FILENAME}.{uuid.uuid4().hex}.tmp"
    try:
        existing_content = ""
        if audit_path.exists():
            existing_content = audit_path.read_text(encoding="utf-8")
            if existing_content and not existing_content.endswith("\n"):
                existing_content += "\n"
        new_content = existing_content + record.to_json_line() + "\n"
        with tmp_path.open("w", encoding="utf-8") as handle:
            handle.write(new_content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, audit_path)
    except (OSError, UnicodeDecodeError) as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return False, "AUDIT_WRITE_FAILED", f"Failed to persist rollback audit record: {exc}"
    return True, None, None

def read_rollback_audit_records(
    store: ModelVersionStore,
    lineage_id: str,
) -> list[RollbackAuditRecord]:
    lineage_path = store.resolve_lineage_dir(lineage_id)
    audit_path = lineage_path / ROLLBACK_AUDIT_FILENAME
    if not audit_path.exists():
        return []
    records: list[RollbackAuditRecord] = []
    for line in audit_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        records.append(RollbackAuditRecord.model_validate(json.loads(stripped)))
    return records

def _validate_authorization(
    *,
    authorization: RollbackAuthorizationRecord | RecoveryAuthorizationRecord | None,
    lineage_id: str,
    target_version_id: str,
    unauthorized_code: str,
    target_mismatch_code: str,
    reason_required_code: str,
    reason_text: str,
) -> None:
    if authorization is None:
        raise AppException(
            message="Explicit human authorization record is required.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code=unauthorized_code,
        )
    if authorization.lineage_id != lineage_id:
        raise AppException(
            message=(
                f"Authorization lineage_id '{authorization.lineage_id}' does not match "
                f"'{lineage_id}'."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code=target_mismatch_code,
        )
    if authorization.target_version_id != target_version_id:
        raise AppException(
            message=(
                f"Authorization target_version_id '{authorization.target_version_id}' does not match "
                f"'{target_version_id}'."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code=target_mismatch_code,
        )
    if authorization.approval_status != "APPROVED" or not authorization.reviewed:
        raise AppException(
            message=(
                f"Operation is not approved (status='{authorization.approval_status}', "
                f"reviewed={authorization.reviewed})."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code=unauthorized_code,
        )
    reviewer = authorization.approved_by.strip()
    if not reviewer or "@" in reviewer:
        raise AppException(
            message="Authorization requires a non-empty non-email approved_by operator identifier.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code=unauthorized_code,
        )
    _validate_iso_ts_or_raise(
        authorization.approval_timestamp,
        unauthorized_code,
        "authorization.approval_timestamp",
    )
    if not reason_text.strip():
        raise AppException(
            message="Explicit non-empty operational reason is required.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code=reason_required_code,
        )

def validate_rollback_authorization(
    *,
    authorization: RollbackAuthorizationRecord | None,
    lineage_id: str,
    target_version_id: str,
) -> None:
    _validate_authorization(
        authorization=authorization,
        lineage_id=lineage_id,
        target_version_id=target_version_id,
        unauthorized_code="ROLLBACK_UNAUTHORIZED",
        target_mismatch_code="ROLLBACK_TARGET_MISMATCH",
        reason_required_code="ROLLBACK_REASON_REQUIRED",
        reason_text=authorization.rollback_reason if authorization is not None else "",
    )

def _validate_target_version_for_switch(
    *,
    store: ModelVersionStore,
    lineage_id: str,
    target_version_id: str,
    model_config: GraphTransformerConfig | None,
    checkpoint_payload: dict[str, Any] | None,
    compatibility_spec: CheckpointCompatibilitySpec | None,
    checkpoint_path: Path | None,
) -> tuple[Path, VersionArtifactCheckResult]:
    target_dir = store.resolve_version_dir(lineage_id, target_version_id)
    if not target_dir.exists() or not target_dir.is_dir():
        raise AppException(
            message=f"Target version '{target_version_id}' does not exist in lineage '{lineage_id}'.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="VERSION_NOT_FOUND",
        )
    check = store.verify_directory_integrity(
        target_dir,
        expected_lineage_id=lineage_id,
        expected_version_id=target_version_id,
        is_staging=False,
    )
    validate_encoder_compatibility(
        check.manifest.encoder_compatibility,
        model_config=model_config,
        checkpoint_payload=checkpoint_payload,
        compatibility_spec=compatibility_spec,
        checkpoint_path=checkpoint_path,
        expected_prototype_embedding_dim=check.manifest.prototype_bank.embedding_dim,
    )
    return target_dir, check

def _build_audit_entry(
    *,
    operation_type: str,
    lineage_id: str,
    previous_active_version: str | None,
    target_version: str | None,
    operator_identity: str,
    authorization_timestamp: str,
    reason: str,
    operation_status: str,
    error_code: str | None = None,
    error_message: str | None = None,
) -> RollbackAuditRecord:
    clean_op = operator_identity.strip()
    if not clean_op or "@" in clean_op:
        clean_op = "unknown_operator"
    safe_auth_ts = authorization_timestamp.strip()
    if safe_auth_ts:
        try:
            datetime.fromisoformat(safe_auth_ts)
        except ValueError:
            safe_auth_ts = ""
    return RollbackAuditRecord(
        audit_id=f"audit_{uuid.uuid4().hex[:12]}",
        operation_type=operation_type,
        lineage_id=lineage_id,
        previous_active_version=previous_active_version,
        target_version=target_version,
        operator_identity=clean_op,
        authorization_timestamp=safe_auth_ts,
        reason=reason.strip()[:512],
        operation_timestamp=datetime.now(UTC).isoformat(),
        operation_status=operation_status,
        error_code=error_code,
        error_message=error_message[:512] if error_message else None,
    )

def _execute_atomic_active_switch(
    *,
    store: ModelVersionStore,
    operation_type: str,
    lineage_id: str,
    target_version_id: str,
    authorization: RollbackAuthorizationRecord | RecoveryAuthorizationRecord | None,
    require_existing_active: bool,
    unauthorized_code: str,
    target_mismatch_code: str,
    reason_required_code: str,
    reason_text: str,
    op_prefix: str,
    model_config: GraphTransformerConfig | None,
    checkpoint_payload: dict[str, Any] | None,
    compatibility_spec: CheckpointCompatibilitySpec | None,
    checkpoint_path: Path | None,
) -> RollbackResult:
    lineage_path = store.resolve_lineage_dir(lineage_id)
    prev_active_id: str | None = None
    existing_active: ActiveVersionManifest | None = None

    raw_operator = (
        authorization.approved_by
        if authorization is not None and authorization.approved_by.strip()
        else "unknown_operator"
    )
    raw_auth_ts = authorization.approval_timestamp if authorization is not None else ""

    try:
        with LineagePromotionLock(lineage_path):
            try:
                if require_existing_active:
                    existing_active = load_active_manifest(store, lineage_id)
                    if existing_active is None:
                        raise AppException(
                            message=f"No active_manifest.json exists for lineage '{lineage_id}'; cannot roll back.",
                            status_code=status.HTTP_404_NOT_FOUND,
                            error_code="ACTIVE_MANIFEST_NOT_FOUND",
                        )
                else:
                    try:
                        existing_active = load_active_manifest(store, lineage_id)
                    except AppException:
                        existing_active = None

                prev_active_id = existing_active.active_version_id if existing_active is not None else None

                store.resolve_version_dir(lineage_id, target_version_id)
                if prev_active_id is not None and target_version_id == prev_active_id:
                    raise AppException(
                        message=f"Target version '{target_version_id}' is already the active version.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="TARGET_ALREADY_ACTIVE",
                    )

                _validate_authorization(
                    authorization=authorization,
                    lineage_id=lineage_id,
                    target_version_id=target_version_id,
                    unauthorized_code=unauthorized_code,
                    target_mismatch_code=target_mismatch_code,
                    reason_required_code=reason_required_code,
                    reason_text=reason_text,
                )
                target_dir, target_check = _validate_target_version_for_switch(
                    store=store,
                    lineage_id=lineage_id,
                    target_version_id=target_version_id,
                    model_config=model_config,
                    checkpoint_payload=checkpoint_payload,
                    compatibility_spec=compatibility_spec,
                    checkpoint_path=checkpoint_path,
                )
            except AppException as val_exc:
                fail_audit = _build_audit_entry(
                    operation_type=operation_type,
                    lineage_id=lineage_id,
                    previous_active_version=prev_active_id,
                    target_version=target_version_id,
                    operator_identity=raw_operator,
                    authorization_timestamp=raw_auth_ts,
                    reason=reason_text,
                    operation_status="VALIDATION_FAILED",
                    error_code=val_exc.error_code,
                    error_message=val_exc.message,
                )
                recorded, audit_err_code, audit_err_msg = _append_audit_record_atomically(
                    lineage_path, fail_audit
                )
                return RollbackResult(
                    status="VALIDATION_FAILED",
                    restored=False,
                    lineage_id=lineage_id,
                    previous_active_version_id=prev_active_id,
                    active_version_id=prev_active_id,
                    target_version_id=target_version_id,
                    active_manifest=existing_active,
                    audit_recorded=recorded,
                    audit_record=fail_audit if recorded else None,
                    audit_error_code=audit_err_code,
                    audit_error_message=audit_err_msg,
                    error_code=val_exc.error_code,
                    error_message=val_exc.message,
                )

            assert authorization is not None
            try:
                manifest_sha, _ = compute_file_sha256(target_dir / VERSION_MANIFEST_FILENAME)
                proto_ref = target_check.manifest.artifacts["prototype_bank"]
                op_id = authorization.operation_id or f"{op_prefix}_{uuid.uuid4().hex[:12]}"
                new_active = ActiveVersionManifest(
                    lineage_id=lineage_id,
                    active_version_id=target_version_id,
                    previous_version_id=prev_active_id,
                    manifest_relative_path=f"{target_version_id}/{VERSION_MANIFEST_FILENAME}",
                    manifest_sha256=manifest_sha,
                    prototype_bank_relative_path=f"{target_version_id}/{proto_ref.relative_path}",
                    prototype_bank_sha256=proto_ref.sha256,
                    encoder_experiment_id=target_check.manifest.encoder_compatibility.encoder_experiment_id,
                    checkpoint_filename=target_check.manifest.encoder_compatibility.checkpoint_filename,
                    checkpoint_sha256=target_check.manifest.encoder_compatibility.checkpoint_sha256,
                    activated_at=datetime.now(UTC).isoformat(),
                    activated_by=authorization.approved_by.strip(),
                    promotion_id=op_id,
                )
                _atomic_write_active_manifest(
                    lineage_path / ACTIVE_MANIFEST_FILENAME,
                    new_active,
                )
                verified_active = load_active_manifest(store, lineage_id)
                if (
                    verified_active is None
                    or verified_active.active_version_id != target_version_id
                    or verified_active.promotion_id != new_active.promotion_id
                ):
                    raise AppException(
                        message="Post-restoration verification of active_manifest.json failed.",
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        error_code="POST_RESTORE_VERIFICATION_FAILED",
                    )
            except AppException as switch_exc:
                err_audit = _build_audit_entry(
                    operation_type=operation_type,
                    lineage_id=lineage_id,
                    previous_active_version=prev_active_id,
                    target_version=target_version_id,
                    operator_identity=raw_operator,
                    authorization_timestamp=raw_auth_ts,
                    reason=reason_text,
                    operation_status="RESTORATION_FAILED",
                    error_code=switch_exc.error_code,
                    error_message=switch_exc.message,
                )
                recorded, audit_err_code, audit_err_msg = _append_audit_record_atomically(
                    lineage_path, err_audit
                )
                try:
                    current_after = load_active_manifest(store, lineage_id)
                except AppException:
                    current_after = existing_active
                return RollbackResult(
                    status="RESTORATION_FAILED",
                    restored=False,
                    lineage_id=lineage_id,
                    previous_active_version_id=prev_active_id,
                    active_version_id=current_after.active_version_id if current_after else prev_active_id,
                    target_version_id=target_version_id,
                    active_manifest=current_after,
                    audit_recorded=recorded,
                    audit_record=err_audit if recorded else None,
                    audit_error_code=audit_err_code,
                    audit_error_message=audit_err_msg,
                    error_code=switch_exc.error_code,
                    error_message=switch_exc.message,
                )

            ok_audit = _build_audit_entry(
                operation_type=operation_type,
                lineage_id=lineage_id,
                previous_active_version=prev_active_id,
                target_version=target_version_id,
                operator_identity=raw_operator,
                authorization_timestamp=raw_auth_ts,
                reason=reason_text,
                operation_status="SUCCEEDED",
            )
            recorded, audit_err_code, audit_err_msg = _append_audit_record_atomically(
                lineage_path, ok_audit
            )
            return RollbackResult(
                status="RESTORED",
                restored=True,
                lineage_id=lineage_id,
                previous_active_version_id=prev_active_id,
                active_version_id=verified_active.active_version_id,
                target_version_id=target_version_id,
                active_manifest=verified_active,
                audit_recorded=recorded,
                audit_record=ok_audit if recorded else None,
                audit_error_code=audit_err_code,
                audit_error_message=audit_err_msg,
            )
    except AppException as lock_exc:
        try:
            current = load_active_manifest(store, lineage_id)
            curr_vid = current.active_version_id if current else None
        except AppException:
            current = None
            curr_vid = None
        return RollbackResult(
            status="RESTORATION_FAILED",
            restored=False,
            lineage_id=lineage_id,
            previous_active_version_id=curr_vid,
            active_version_id=curr_vid,
            target_version_id=target_version_id,
            active_manifest=current,
            audit_recorded=False,
            audit_record=None,
            audit_error_code="LOCK_HELD_BY_CONCURRENT_OPERATION",
            audit_error_message="Skipped audit write because promotion lock could not be acquired.",
            error_code=lock_exc.error_code,
            error_message=lock_exc.message,
        )

def rollback_active_version(
    *,
    store: ModelVersionStore,
    lineage_id: str,
    target_version_id: str,
    authorization: RollbackAuthorizationRecord | None,
    model_config: GraphTransformerConfig | None = None,
    checkpoint_payload: dict[str, Any] | None = None,
    compatibility_spec: CheckpointCompatibilitySpec | None = None,
    checkpoint_path: Path | None = None,
) -> RollbackResult:
    return _execute_atomic_active_switch(
        store=store,
        operation_type="rollback",
        lineage_id=lineage_id,
        target_version_id=target_version_id,
        authorization=authorization,
        require_existing_active=True,
        unauthorized_code="ROLLBACK_UNAUTHORIZED",
        target_mismatch_code="ROLLBACK_TARGET_MISMATCH",
        reason_required_code="ROLLBACK_REASON_REQUIRED",
        reason_text=authorization.rollback_reason if authorization is not None else "",
        op_prefix="rollback",
        model_config=model_config,
        checkpoint_payload=checkpoint_payload,
        compatibility_spec=compatibility_spec,
        checkpoint_path=checkpoint_path,
    )

def _collect_active_ancestry(
    store: ModelVersionStore,
    lineage_id: str,
    active_version_id: str,
) -> set[str]:
    ancestry: set[str] = {active_version_id}
    cursor: str | None = active_version_id
    for _ in range(10_000):
        if cursor is None:
            break
        try:
            vdir = store.resolve_version_dir(lineage_id, cursor)
            check = store.verify_directory_integrity(
                vdir,
                expected_lineage_id=lineage_id,
                expected_version_id=cursor,
                is_staging=False,
            )
        except AppException:
            break
        parent = check.manifest.version.parent_version_id
        if parent is None or parent in ancestry:
            break
        ancestry.add(parent)
        cursor = parent
    return ancestry

def audit_inactive_versions(
    *,
    store: ModelVersionStore,
    lineage_id: str,
    model_config: GraphTransformerConfig | None = None,
    checkpoint_payload: dict[str, Any] | None = None,
    compatibility_spec: CheckpointCompatibilitySpec | None = None,
    checkpoint_path: Path | None = None,
    operator_identity: str = "recovery_auditor",
    reason: str = "Inspect finalized inactive versions",
    record_audit: bool = False,
) -> VersionRecoveryReport:
    lineage_path = store.resolve_lineage_dir(lineage_id)
    finalized = store.list_versions(lineage_id)
    active_path = lineage_path / ACTIVE_MANIFEST_FILENAME

    active_manifest: ActiveVersionManifest | None = None
    active_valid = False
    try:
        active_manifest = load_active_manifest(store, lineage_id)
        if active_manifest is not None:
            active_valid = True
    except AppException:
        active_manifest = None
        active_valid = False

    active_vid = active_manifest.active_version_id if active_manifest is not None else None
    ancestry = (
        _collect_active_ancestry(store, lineage_id, active_vid)
        if active_valid and active_vid is not None
        else set()
    )
    active_num = parse_version_id(active_vid) if active_vid is not None else None

    inspections: list[InactiveVersionInspection] = []
    recoverable_ids: list[str] = []

    for vid in finalized:
        if active_valid and vid == active_vid:
            continue

        vdir = store.resolve_version_dir(lineage_id, vid)
        try:
            check = store.verify_directory_integrity(
                vdir,
                expected_lineage_id=lineage_id,
                expected_version_id=vid,
                is_staging=False,
            )
        except AppException as exc:
            inspections.append(
                InactiveVersionInspection(
                    version_id=vid,
                    classification="corrupt_unrecoverable",
                    recoverable=False,
                    integrity_valid=False,
                    encoder_compatible=None,
                    parent_version_id=None,
                    added_class_name=None,
                    error_code=exc.error_code,
                    error_message=exc.message,
                )
            )
            continue

        manifest = check.manifest
        try:
            validate_encoder_compatibility(
                manifest.encoder_compatibility,
                model_config=model_config,
                checkpoint_payload=checkpoint_payload,
                compatibility_spec=compatibility_spec,
                checkpoint_path=checkpoint_path,
                expected_prototype_embedding_dim=manifest.prototype_bank.embedding_dim,
            )
            enc_ok = True
        except AppException as exc:
            inspections.append(
                InactiveVersionInspection(
                    version_id=vid,
                    classification="corrupt_unrecoverable",
                    recoverable=False,
                    integrity_valid=True,
                    encoder_compatible=False,
                    parent_version_id=manifest.version.parent_version_id,
                    added_class_name=manifest.version.added_class_name,
                    error_code=exc.error_code,
                    error_message=exc.message,
                )
            )
            continue

        vid_num = parse_version_id(vid)
        parent_vid = manifest.version.parent_version_id

        if active_valid and active_vid is not None and active_num is not None:
            assert active_manifest is not None
            if vid_num > active_num and parent_vid == active_vid:
                inspections.append(
                    InactiveVersionInspection(
                        version_id=vid,
                        classification="interrupted_promotion_candidate",
                        recoverable=True,
                        integrity_valid=True,
                        encoder_compatible=enc_ok,
                        parent_version_id=parent_vid,
                        added_class_name=manifest.version.added_class_name,
                    )
                )
                recoverable_ids.append(vid)
            elif vid_num < active_num and (vid in ancestry or vid == active_manifest.previous_version_id):
                inspections.append(
                    InactiveVersionInspection(
                        version_id=vid,
                        classification="historical_inactive",
                        recoverable=True,
                        integrity_valid=True,
                        encoder_compatible=enc_ok,
                        parent_version_id=parent_vid,
                        added_class_name=manifest.version.added_class_name,
                    )
                )
                recoverable_ids.append(vid)
            else:
                inspections.append(
                    InactiveVersionInspection(
                        version_id=vid,
                        classification="uncertain_provenance",
                        recoverable=False,
                        integrity_valid=True,
                        encoder_compatible=enc_ok,
                        parent_version_id=parent_vid,
                        added_class_name=manifest.version.added_class_name,
                        uncertainty_reason=(
                            f"Version '{vid}' (parent='{parent_vid}') cannot be deterministically linked "
                            f"to active version '{active_vid}'."
                        ),
                    )
                )
        elif not active_path.exists() and len(finalized) == 1 and manifest.version.adaptation_mode == "initial_baseline":
            inspections.append(
                InactiveVersionInspection(
                    version_id=vid,
                    classification="interrupted_promotion_candidate",
                    recoverable=True,
                    integrity_valid=True,
                    encoder_compatible=enc_ok,
                    parent_version_id=parent_vid,
                    added_class_name=manifest.version.added_class_name,
                )
            )
            recoverable_ids.append(vid)
        else:
            inspections.append(
                InactiveVersionInspection(
                    version_id=vid,
                    classification="uncertain_provenance",
                    recoverable=False,
                    integrity_valid=True,
                    encoder_compatible=enc_ok,
                    parent_version_id=parent_vid,
                    added_class_name=manifest.version.added_class_name,
                    uncertainty_reason=(
                        "active_manifest.json is missing or invalid with ambiguous finalized version history; "
                        "refusing to guess which version should be active."
                    ),
                )
            )

    audit_recorded = False
    audit_err_code: str | None = None
    if record_audit:
        audit_entry = _build_audit_entry(
            operation_type="recovery_audit",
            lineage_id=lineage_id,
            previous_active_version=active_vid,
            target_version=None,
            operator_identity=operator_identity,
            authorization_timestamp=datetime.now(UTC).isoformat(),
            reason=reason,
            operation_status="SUCCEEDED",
        )
        audit_recorded, audit_err_code, _ = _append_audit_record_atomically(lineage_path, audit_entry)

    return VersionRecoveryReport(
        lineage_id=lineage_id,
        active_version_id=active_vid,
        active_manifest_valid=active_valid,
        finalized_versions=finalized,
        inactive_versions=tuple(inspections),
        recoverable_versions=tuple(recoverable_ids),
        audit_recorded=audit_recorded,
        audit_error_code=audit_err_code,
    )

def activate_recovered_version(
    *,
    store: ModelVersionStore,
    lineage_id: str,
    target_version_id: str,
    authorization: RecoveryAuthorizationRecord | None,
    model_config: GraphTransformerConfig | None = None,
    checkpoint_payload: dict[str, Any] | None = None,
    compatibility_spec: CheckpointCompatibilitySpec | None = None,
    checkpoint_path: Path | None = None,
) -> RollbackResult:
    return _execute_atomic_active_switch(
        store=store,
        operation_type="recovery_activation",
        lineage_id=lineage_id,
        target_version_id=target_version_id,
        authorization=authorization,
        require_existing_active=False,
        unauthorized_code="RECOVERY_UNAUTHORIZED",
        target_mismatch_code="RECOVERY_TARGET_MISMATCH",
        reason_required_code="RECOVERY_REASON_REQUIRED",
        reason_text=authorization.recovery_reason if authorization is not None else "",
        op_prefix="recover",
        model_config=model_config,
        checkpoint_payload=checkpoint_payload,
        compatibility_spec=compatibility_spec,
        checkpoint_path=checkpoint_path,
    )
