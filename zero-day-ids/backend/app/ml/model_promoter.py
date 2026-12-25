
from __future__ import annotations

import json
import math
import os
import sys
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import torch
from fastapi import status

from app.core.exceptions import AppException
from app.ml.checkpoint_manager import CheckpointCompatibilitySpec
from app.ml.continual_contracts import (
    DEFAULT_MIN_SUPPORT_SHOTS,
    ActiveVersionManifest,
    ModelVersionManifest,
    PromotionApprovalRecord,
    PromotionResult,
    RegressionGateConfig,
)
from app.ml.graph_transformer import GraphTransformerConfig
from app.ml.model_version_store import (
    VERSION_MANIFEST_FILENAME,
    ModelVersionStore,
    compute_file_sha256,
    load_prototype_bank_artifact,
    resolve_safe_relative_path,
    validate_encoder_compatibility,
)

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

ACTIVE_MANIFEST_FILENAME = "active_manifest.json"
PROMOTION_LOCK_FILENAME = ".promotion.lock"
_FLOAT_TOL = 1e-12

_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[Path, threading.Lock] = {}

def _get_process_lock(lineage_dir: Path) -> threading.Lock:
    resolved = lineage_dir.resolve()
    with _PROCESS_LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _PROCESS_LOCKS[resolved] = lock
        return lock

class LineagePromotionLock:

    def __init__(self, lineage_dir: Path) -> None:
        self.lineage_dir = lineage_dir.resolve()
        self.lock_path = self.lineage_dir / PROMOTION_LOCK_FILENAME
        self._thread_lock = _get_process_lock(self.lineage_dir)
        self._thread_acquired = False
        self._fd: int | None = None

    def __enter__(self) -> Self:
        if not self._thread_lock.acquire(blocking=False):
            raise AppException(
                message="Another promotion is already in progress for this lineage.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="PROMOTION_LOCK_CONTENTION",
            )
        self._thread_acquired = True

        try:
            self.lineage_dir.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            self._fd = fd
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"0")
            os.lseek(fd, 0, os.SEEK_SET)
            if sys.platform == "win32":
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self._cleanup()
            raise AppException(
                message="Promotion lock is held by another process.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="PROMOTION_LOCK_CONTENTION",
            ) from exc
        except Exception:
            self._cleanup()
            raise

        return self

    def _cleanup(self) -> None:
        if self._fd is not None:
            try:
                os.lseek(self._fd, 0, os.SEEK_SET)
                if sys.platform == "win32":
                    msvcrt.locking(self._fd, msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(self._fd, fcntl.LOCK_UN)
            except OSError:
                pass
            finally:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
                self._fd = None
        if self._thread_acquired:
            self._thread_lock.release()
            self._thread_acquired = False

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._cleanup()

def _validate_iso_ts_or_raise(ts_value: str, error_code: str, label: str) -> None:
    stripped = ts_value.strip()
    if not stripped:
        raise AppException(
            message=f"{label} is required.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code=error_code,
        )
    try:
        datetime.fromisoformat(stripped)
    except ValueError as exc:
        raise AppException(
            message=f"{label} is not a valid ISO-8601 timestamp: {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code=error_code,
        ) from exc

def validate_human_approval(
    *,
    manifest: ModelVersionManifest,
    approval_record: PromotionApprovalRecord | None,
    min_support_shots: int = DEFAULT_MIN_SUPPORT_SHOTS,
) -> None:
    if min_support_shots < DEFAULT_MIN_SUPPORT_SHOTS:
        raise AppException(
            message=(
                f"min_support_shots ({min_support_shots}) cannot be below approved minimum "
                f"{DEFAULT_MIN_SUPPORT_SHOTS}."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_SUPPORT_REQUIREMENT",
        )

    if approval_record is None:
        raise AppException(
            message="Explicit PromotionApprovalRecord is required before model promotion.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="UNAPPROVED_CANDIDATE",
        )

    if approval_record.lineage_id != manifest.lineage.lineage_id:
        raise AppException(
            message=(
                f"Approval lineage_id '{approval_record.lineage_id}' does not match candidate "
                f"lineage '{manifest.lineage.lineage_id}'."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="APPROVAL_TARGET_MISMATCH",
        )
    if approval_record.version_id != manifest.version.version_id:
        raise AppException(
            message=(
                f"Approval version_id '{approval_record.version_id}' does not match candidate "
                f"version '{manifest.version.version_id}'."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="APPROVAL_TARGET_MISMATCH",
        )

    for label, status_val, reviewed_val, reviewer_val, ts_val, support_cnt, enforced_min in (
        (
            "approval_record",
            approval_record.approval_status,
            approval_record.reviewed,
            approval_record.approved_by,
            approval_record.approval_timestamp,
            approval_record.support_flow_count,
            approval_record.min_support_shots_enforced,
        ),
        (
            "manifest.approval",
            manifest.approval.approval_status,
            manifest.approval.reviewed,
            manifest.approval.approved_by,
            manifest.approval.approval_timestamp,
            manifest.approval.support_flow_count,
            manifest.approval.min_support_shots_enforced,
        ),
    ):
        if status_val != "APPROVED" or not reviewed_val:
            raise AppException(
                message=f"{label} is not approved (status='{status_val}', reviewed={reviewed_val}).",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="UNAPPROVED_CANDIDATE",
            )
        clean_reviewer = reviewer_val.strip()
        if not clean_reviewer or "@" in clean_reviewer:
            raise AppException(
                message=f"{label}.approved_by must be a valid non-email reviewer identifier.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="UNAPPROVED_CANDIDATE",
            )
        _validate_iso_ts_or_raise(ts_val, "UNAPPROVED_CANDIDATE", f"{label}.approval_timestamp")
        if enforced_min < DEFAULT_MIN_SUPPORT_SHOTS or support_cnt < min_support_shots:
            raise AppException(
                message=(
                    f"{label} violates minimum reviewed support requirement "
                    f"({support_cnt} < {min_support_shots})."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INSUFFICIENT_SUPPORT_FLOWS",
            )

    if (
        approval_record.approved_by.strip() != manifest.approval.approved_by.strip()
        or approval_record.approval_timestamp.strip() != manifest.approval.approval_timestamp.strip()
        or approval_record.support_flow_count != manifest.approval.support_flow_count
    ):
        raise AppException(
            message="approval_record metadata does not match candidate manifest.approval provenance.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="APPROVAL_TARGET_MISMATCH",
        )

    if manifest.version.adaptation_mode == "incremental_prototype":
        added_cls = manifest.version.added_class_name
        if added_cls is None:
            raise AppException(
                message="Incremental version is missing added_class_name.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_VERSION_MANIFEST",
            )
        proto_count = int(manifest.prototype_bank.support_counts.get(added_cls, 0))
        if proto_count < min_support_shots:
            raise AppException(
                message=(
                    f"Prototype support count ({proto_count}) for '{added_cls}' is below "
                    f"minimum required {min_support_shots}."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INSUFFICIENT_SUPPORT_FLOWS",
            )
        recorded_fids = manifest.prototype_bank.support_flow_ids_by_class.get(added_cls)
        if recorded_fids is None or len(set(recorded_fids)) < min_support_shots:
            raise AppException(
                message=(
                    f"At least {min_support_shots} distinct reviewed support flow_ids must be recorded "
                    f"for permanent promotion of '{added_cls}'."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INSUFFICIENT_SUPPORT_FLOWS",
            )

def _check_regression_metric_bounds(
    *,
    old_macro_f1_drop: Any,
    benign_attack_increase: Any,
    new_class_recall: Any,
    cfg: RegressionGateConfig,
    source_name: str,
) -> None:
    if old_macro_f1_drop is None or not isinstance(old_macro_f1_drop, int | float) or not math.isfinite(old_macro_f1_drop):
        raise AppException(
            message=f"{source_name}.old_macro_f1_drop is missing or non-finite.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="REGRESSION_GATE_FAILED",
        )
    if (
        benign_attack_increase is None
        or not isinstance(benign_attack_increase, int | float)
        or not math.isfinite(benign_attack_increase)
    ):
        raise AppException(
            message=f"{source_name}.benign_attack_increase is missing or non-finite.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="REGRESSION_GATE_FAILED",
        )
    if new_class_recall is None or not isinstance(new_class_recall, int | float) or not math.isfinite(new_class_recall):
        raise AppException(
            message=f"{source_name}.new_class_recall is missing or non-finite.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="REGRESSION_GATE_FAILED",
        )

    if float(old_macro_f1_drop) > cfg.max_old_macro_f1_drop + _FLOAT_TOL:
        raise AppException(
            message=(
                f"{source_name} old_macro_f1_drop ({old_macro_f1_drop:.4f}) exceeds max "
                f"{cfg.max_old_macro_f1_drop:.4f}."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="REGRESSION_GATE_FAILED",
        )
    if float(benign_attack_increase) > cfg.max_benign_attack_increase + _FLOAT_TOL:
        raise AppException(
            message=(
                f"{source_name} benign_attack_increase ({benign_attack_increase:.4f}) exceeds max "
                f"{cfg.max_benign_attack_increase:.4f}."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="REGRESSION_GATE_FAILED",
        )
    if float(new_class_recall) + _FLOAT_TOL < cfg.min_new_class_recall:
        raise AppException(
            message=(
                f"{source_name} new_class_recall ({new_class_recall:.4f}) is below min "
                f"{cfg.min_new_class_recall:.4f}."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="REGRESSION_GATE_FAILED",
        )

def validate_regression_gate_for_promotion(
    *,
    manifest: ModelVersionManifest,
    candidate_dir: Path,
    gate_config: RegressionGateConfig | None = None,
) -> None:
    cfg = gate_config or RegressionGateConfig()
    reg_eval = manifest.regression_evaluation

    if manifest.version.adaptation_mode == "initial_baseline":
        if reg_eval.decision in {"REJECT", "INCONCLUSIVE"}:
            raise AppException(
                message=f"Regression evaluation failed with decision '{reg_eval.decision}'.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="REGRESSION_GATE_FAILED",
            )
        if reg_eval.decision == "NOT_APPLICABLE" and not reg_eval.evaluated:
            return

    if (
        not reg_eval.evaluated
        or reg_eval.decision != "APPROVE"
        or not reg_eval.passed
    ):
        raise AppException(
            message=(
                f"Incremental promotion requires regression decision 'APPROVE' with passed=True; "
                f"got decision='{reg_eval.decision}', evaluated={reg_eval.evaluated}, passed={reg_eval.passed}."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="REGRESSION_GATE_FAILED",
        )

    if reg_eval.report_artifact_path is None or reg_eval.report_sha256 is None:
        raise AppException(
            message="Incremental promotion requires a persisted regression report artifact and SHA-256.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="MISSING_VERSION_ARTIFACT",
        )

    matching_refs = [
        ref for ref in manifest.artifacts.values() if ref.relative_path == reg_eval.report_artifact_path
    ]
    if not matching_refs:
        raise AppException(
            message=f"Regression report '{reg_eval.report_artifact_path}' missing from manifest artifacts.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="MISSING_VERSION_ARTIFACT",
        )

    report_path = resolve_safe_relative_path(candidate_dir, reg_eval.report_artifact_path)
    if not report_path.exists() or not report_path.is_file():
        raise AppException(
            message=f"Referenced regression report '{reg_eval.report_artifact_path}' does not exist.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="MISSING_VERSION_ARTIFACT",
        )

    actual_sha, actual_size = compute_file_sha256(report_path)
    if (
        actual_sha != reg_eval.report_sha256
        or actual_sha != matching_refs[0].sha256
        or actual_size != matching_refs[0].size_bytes
    ):
        raise AppException(
            message="Regression report SHA-256 or byte size mismatch.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="ARTIFACT_INTEGRITY_MISMATCH",
        )

    try:
        report_payload = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AppException(
            message=f"Failed to parse regression report JSON: {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_VERSION_ARTIFACT",
        ) from exc

    if not isinstance(report_payload, dict):
        raise AppException(
            message="Regression report JSON root must be an object.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_VERSION_ARTIFACT",
        )

    if report_payload.get("decision") != "APPROVE" or report_payload.get("passed") is not True:
        raise AppException(
            message="Regression report payload does not confirm decision='APPROVE' and passed=True.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="REGRESSION_GATE_FAILED",
        )

    if (
        manifest.version.adaptation_mode == "incremental_prototype"
        and "new_class_name" in report_payload
        and report_payload.get("new_class_name") != manifest.version.added_class_name
    ):
        raise AppException(
            message=(
                f"Regression report new_class_name '{report_payload.get('new_class_name')}' "
                f"does not match '{manifest.version.added_class_name}'."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="REGRESSION_GATE_FAILED",
        )

    _check_regression_metric_bounds(
        old_macro_f1_drop=reg_eval.old_macro_f1_drop,
        benign_attack_increase=reg_eval.benign_attack_increase,
        new_class_recall=reg_eval.new_class_recall,
        cfg=cfg,
        source_name="manifest.regression_evaluation",
    )

    deltas = report_payload.get("metric_deltas")
    if isinstance(deltas, dict):
        _check_regression_metric_bounds(
            old_macro_f1_drop=deltas.get("old_macro_f1_drop"),
            benign_attack_increase=deltas.get("benign_attack_increase"),
            new_class_recall=deltas.get("new_class_recall"),
            cfg=cfg,
            source_name="regression_report.metric_deltas",
        )

def load_active_manifest(
    store: ModelVersionStore,
    lineage_id: str,
) -> ActiveVersionManifest | None:
    lineage_path = store.resolve_lineage_dir(lineage_id)
    active_path = lineage_path / ACTIVE_MANIFEST_FILENAME
    if active_path.is_symlink():
        raise AppException(
            message="active_manifest.json cannot be a symbolic link.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_ACTIVE_MANIFEST",
        )
    if not active_path.exists():
        return None
    if not active_path.is_file():
        raise AppException(
            message="active_manifest.json is not a regular file.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_ACTIVE_MANIFEST",
        )

    try:
        raw_text = active_path.read_text(encoding="utf-8")
        active = ActiveVersionManifest.from_json(raw_text)
    except Exception as exc:
        raise AppException(
            message=f"Existing active_manifest.json is invalid or corrupt: {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_ACTIVE_MANIFEST",
        ) from exc

    if active.lineage_id != lineage_id:
        raise AppException(
            message=f"Active manifest lineage_id '{active.lineage_id}' does not match '{lineage_id}'.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_ACTIVE_MANIFEST",
        )

    version_path = store.resolve_version_dir(lineage_id, active.active_version_id)
    if not version_path.exists():
        raise AppException(
            message=f"Active version directory '{active.active_version_id}' is missing.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_ACTIVE_MANIFEST",
        )

    store.verify_directory_integrity(
        version_path,
        expected_lineage_id=lineage_id,
        expected_version_id=active.active_version_id,
        is_staging=False,
    )

    manifest_file = resolve_safe_relative_path(lineage_path, active.manifest_relative_path)
    proto_file = resolve_safe_relative_path(lineage_path, active.prototype_bank_relative_path)
    actual_manifest_sha, _ = compute_file_sha256(manifest_file)
    actual_proto_sha, _ = compute_file_sha256(proto_file)
    if actual_manifest_sha != active.manifest_sha256 or actual_proto_sha != active.prototype_bank_sha256:
        raise AppException(
            message="Existing active_manifest.json hashes do not match active version files.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_ACTIVE_MANIFEST",
        )

    return active

def _validate_parent_and_version_slot(
    *,
    store: ModelVersionStore,
    lineage_id: str,
    manifest: ModelVersionManifest,
    staging_dir: Path,
    existing_active: ActiveVersionManifest | None,
    expected_version_id: str | None,
) -> None:
    candidate_vid = manifest.version.version_id
    if expected_version_id is not None and candidate_vid != expected_version_id:
        raise AppException(
            message=(
                f"Staged manifest version_id '{candidate_vid}' does not match expected "
                f"'{expected_version_id}'."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="VERSION_MISMATCH",
        )

    store.ensure_version_slot_available(lineage_id, candidate_vid)
    existing_versions = store.list_versions(lineage_id)

    if manifest.version.adaptation_mode == "initial_baseline":
        if existing_active is not None or existing_versions:
            raise AppException(
                message="initial_baseline cannot be promoted when lineage already contains finalized versions.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="PARENT_VERSION_MISMATCH",
            )
        return

    parent_vid = manifest.version.parent_version_id
    if parent_vid is None:
        raise AppException(
            message="incremental_prototype candidate is missing parent_version_id.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="PARENT_VERSION_MISMATCH",
        )

    if existing_active is not None and existing_active.active_version_id != parent_vid:
        raise AppException(
            message=(
                f"Candidate parent_version_id '{parent_vid}' does not match currently active "
                f"version '{existing_active.active_version_id}'."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="PARENT_VERSION_MISMATCH",
        )

    if parent_vid not in existing_versions:
        raise AppException(
            message=f"Declared parent_version_id '{parent_vid}' is not a finalized version in lineage '{lineage_id}'.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="PARENT_VERSION_MISMATCH",
        )

    parent_manifest, parent_bank = store.load_verified_version(lineage_id, parent_vid)
    cand_proto_path = resolve_safe_relative_path(
        staging_dir,
        manifest.artifacts["prototype_bank"].relative_path,
    )
    cand_bank = load_prototype_bank_artifact(cand_proto_path)

    parent_len = len(parent_bank.class_names)
    if cand_bank.class_names[:parent_len] != parent_bank.class_names or len(cand_bank.class_names) <= parent_len:
        raise AppException(
            message="Candidate prototype bank does not cleanly extend parent class list.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="PARENT_VERSION_MISMATCH",
        )
    if cand_bank.embedding_dim != parent_bank.embedding_dim:
        raise AppException(
            message="Candidate prototype embedding_dim differs from parent version.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="PARENT_VERSION_MISMATCH",
        )

    if not torch.allclose(cand_bank.prototypes[:parent_len], parent_bank.prototypes, atol=1e-6):
        raise AppException(
            message="Candidate prototype bank altered existing parent class prototypes.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="PARENT_VERSION_MISMATCH",
        )
    if manifest.encoder_compatibility != parent_manifest.encoder_compatibility:
        raise AppException(
            message="Candidate encoder compatibility metadata differs from parent version.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="PARENT_VERSION_MISMATCH",
        )

def _atomic_write_active_manifest(target_path: Path, active_manifest: ActiveVersionManifest) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            handle.write(active_manifest.to_canonical_json())
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise AppException(
            message=f"Failed to update active_manifest.json atomically: {exc}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="ACTIVE_MANIFEST_SWITCH_FAILED",
        ) from exc

def promote_staged_candidate(
    *,
    store: ModelVersionStore,
    lineage_id: str,
    staging_id: str,
    approval_record: PromotionApprovalRecord | None,
    gate_config: RegressionGateConfig | None = None,
    model_config: GraphTransformerConfig | None = None,
    checkpoint_payload: dict[str, Any] | None = None,
    compatibility_spec: CheckpointCompatibilitySpec | None = None,
    checkpoint_path: Path | None = None,
    expected_version_id: str | None = None,
    activated_by: str | None = None,
    promotion_id: str | None = None,
    min_support_shots: int = DEFAULT_MIN_SUPPORT_SHOTS,
) -> PromotionResult:
    lineage_path = store.resolve_lineage_dir(lineage_id)
    prev_version_id: str | None = None
    existing_active: ActiveVersionManifest | None = None
    candidate_vid = expected_version_id or "unknown"

    try:
        with LineagePromotionLock(lineage_path):
            try:
                existing_active = load_active_manifest(store, lineage_id)
                prev_version_id = existing_active.active_version_id if existing_active is not None else None

                staging_check = store.validate_staging_dir(lineage_id, staging_id)
                manifest = staging_check.manifest
                candidate_vid = manifest.version.version_id

                _validate_parent_and_version_slot(
                    store=store,
                    lineage_id=lineage_id,
                    manifest=manifest,
                    staging_dir=staging_check.target_dir,
                    existing_active=existing_active,
                    expected_version_id=expected_version_id,
                )
                validate_human_approval(
                    manifest=manifest,
                    approval_record=approval_record,
                    min_support_shots=min_support_shots,
                )
                validate_regression_gate_for_promotion(
                    manifest=manifest,
                    candidate_dir=staging_check.target_dir,
                    gate_config=gate_config,
                )
                validate_encoder_compatibility(
                    manifest.encoder_compatibility,
                    model_config=model_config,
                    checkpoint_payload=checkpoint_payload,
                    compatibility_spec=compatibility_spec,
                    checkpoint_path=checkpoint_path,
                    expected_prototype_embedding_dim=manifest.prototype_bank.embedding_dim,
                )
            except AppException as val_exc:
                return PromotionResult(
                    status="VALIDATION_FAILED",
                    activated=False,
                    version_finalized=False,
                    lineage_id=lineage_id,
                    candidate_version_id=candidate_vid,
                    active_version_id=prev_version_id,
                    previous_version_id=prev_version_id,
                    version_dir=None,
                    active_manifest=existing_active,
                    error_code=val_exc.error_code,
                    error_message=val_exc.message,
                )

            target_version_dir = store.ensure_version_slot_available(lineage_id, candidate_vid)
            try:
                os.rename(staging_check.target_dir, target_version_dir)
            except OSError as move_exc:
                return PromotionResult(
                    status="PROMOTION_FAILED",
                    activated=False,
                    version_finalized=False,
                    lineage_id=lineage_id,
                    candidate_version_id=candidate_vid,
                    active_version_id=prev_version_id,
                    previous_version_id=prev_version_id,
                    version_dir=None,
                    active_manifest=existing_active,
                    error_code="VERSION_DIRECTORY_PROMOTION_FAILED",
                    error_message=f"Failed to finalize version directory '{candidate_vid}': {move_exc}",
                )

            try:
                final_check = store.verify_directory_integrity(
                    target_version_dir,
                    expected_lineage_id=lineage_id,
                    expected_version_id=candidate_vid,
                    is_staging=False,
                )
                manifest_sha, _ = compute_file_sha256(target_version_dir / VERSION_MANIFEST_FILENAME)
                proto_ref = final_check.manifest.artifacts["prototype_bank"]
                resolved_activator = (
                    activated_by.strip()
                    if activated_by is not None and activated_by.strip()
                    else approval_record.approved_by.strip()
                )
                resolved_promo_id = promotion_id or f"promo_{uuid.uuid4().hex[:12]}"
                new_active = ActiveVersionManifest(
                    lineage_id=lineage_id,
                    active_version_id=candidate_vid,
                    previous_version_id=prev_version_id,
                    manifest_relative_path=f"{candidate_vid}/{VERSION_MANIFEST_FILENAME}",
                    manifest_sha256=manifest_sha,
                    prototype_bank_relative_path=f"{candidate_vid}/{proto_ref.relative_path}",
                    prototype_bank_sha256=proto_ref.sha256,
                    encoder_experiment_id=final_check.manifest.encoder_compatibility.encoder_experiment_id,
                    checkpoint_filename=final_check.manifest.encoder_compatibility.checkpoint_filename,
                    checkpoint_sha256=final_check.manifest.encoder_compatibility.checkpoint_sha256,
                    activated_at=datetime.now(UTC).isoformat(),
                    activated_by=resolved_activator,
                    promotion_id=resolved_promo_id,
                )
                _atomic_write_active_manifest(
                    lineage_path / ACTIVE_MANIFEST_FILENAME,
                    new_active,
                )
            except AppException as switch_exc:
                return PromotionResult(
                    status="PROMOTION_FAILED",
                    activated=False,
                    version_finalized=True,
                    lineage_id=lineage_id,
                    candidate_version_id=candidate_vid,
                    active_version_id=prev_version_id,
                    previous_version_id=prev_version_id,
                    version_dir=target_version_dir,
                    active_manifest=existing_active,
                    error_code=switch_exc.error_code,
                    error_message=switch_exc.message,
                )

            return PromotionResult(
                status="ACTIVATED",
                activated=True,
                version_finalized=True,
                lineage_id=lineage_id,
                candidate_version_id=candidate_vid,
                active_version_id=candidate_vid,
                previous_version_id=prev_version_id,
                version_dir=target_version_dir,
                active_manifest=new_active,
            )
    except AppException as lock_exc:
        try:
            existing_active = load_active_manifest(store, lineage_id)
            prev_version_id = existing_active.active_version_id if existing_active is not None else None
        except AppException:
            existing_active = None
            prev_version_id = None
        return PromotionResult(
            status="PROMOTION_FAILED",
            activated=False,
            version_finalized=False,
            lineage_id=lineage_id,
            candidate_version_id=candidate_vid,
            active_version_id=prev_version_id,
            previous_version_id=prev_version_id,
            version_dir=None,
            active_manifest=existing_active,
            error_code=lock_exc.error_code,
            error_message=lock_exc.message,
        )
