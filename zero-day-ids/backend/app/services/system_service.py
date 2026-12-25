
import hashlib
import json
import os
import shutil
import sqlite3
import stat
import threading
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from fastapi import status
from sqlalchemy import delete, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.database.session import check_database_connection
from app.ml.pipeline import PLANNED_ARCHITECTURE_STAGES
from app.models.adaptation import AdaptationProposal, ModelLineageState
from app.models.alert import (
    _TRG_ALERTS_NO_DELETE,
    _TRG_AUDIT_NO_DELETE,
    _TRG_DET_PROV_NO_DELETE,
    Alert,
    AlertAuditEvent,
    DetectionRunProvenance,
)
from app.models.detection import DetectionRun
from app.models.traffic import (
    _TRG_DATASET_DELETION_AUDIT_NO_DELETE,
    DatasetDeletionAudit,
    PreprocessingRun,
    SystemResetAudit,
    TrafficDataset,
    TrafficGraph,
)
from app.schemas.system import (
    HealthResponse,
    InfoResponse,
    PipelineStageInfo,
    SystemResetRequest,
    SystemResetResponse,
)
from app.services.adaptation_service import authenticate_operator

logger = get_logger(__name__)

REQUIRED_RESET_PHRASE = "RESET AEGISNET"
_SYSTEM_RESET_LOCK = threading.Lock()
_COMPLETED_RESET_KEYS: set[str] = set()

class SystemService:

    def get_health(self, settings: Settings, db: Session) -> HealthResponse:
        db_connected = check_database_connection(db)
        api_status = "healthy" if db_connected else "degraded"

        logger.debug(
            "Health check evaluated: status=%s database=%s",
            api_status,
            "connected" if db_connected else "disconnected",
        )

        return HealthResponse(
            status=api_status,
            application=settings.app_name,
            version=settings.app_version,
            environment=settings.environment,
            database="connected" if db_connected else "disconnected",
            timestamp=datetime.now(UTC),
        )

    def get_info(self, settings: Settings) -> InfoResponse:
        stages = [
            PipelineStageInfo(
                order=stage.order,
                name=stage.name,
                status=stage.status,
                description=stage.description,
            )
            for stage in PLANNED_ARCHITECTURE_STAGES
        ]

        return InfoResponse(
            application=settings.app_name,
            project_title="Self-Supervised Zero-Day Intrusion Detection for Unknown Cyber Attacks",
            version=settings.app_version,
            environment=settings.environment,
            milestone="Milestone 4.6 — Frozen Baseline & Explainability",
            ml_engine_status="implemented",
            summary=(
                "AEGISNET end-to-end self-supervised Graph Transformer IDS with M4.6.2 "
                "(m462_cic_webattacks_src) as the active baseline, M4.6.3 (standard_M10_global) "
                "retained as an experimental non-promoted artifact, continual adaptation with "
                "documented scope limits, local/global SHAP explainability, and auditable SOC alerts."
            ),
            planned_architecture=stages,
        )

    def reset_system(
        self,
        *,
        request: SystemResetRequest,
        operator_id: str | None,
        operator_token: str | None,
        settings: Settings,
        db: Session,
    ) -> SystemResetResponse:
        actor_id = authenticate_operator(
            operator_id=operator_id,
            operator_token=operator_token,
            settings=settings,
        )

        if request.confirmation_phrase != REQUIRED_RESET_PHRASE:
            raise AppException(
                message=f"Confirmation phrase must match '{REQUIRED_RESET_PHRASE}' exactly.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_CONFIRMATION_PHRASE",
            )

        idem_key = request.idempotency_key.strip() if request.idempotency_key else None
        if not _SYSTEM_RESET_LOCK.acquire(blocking=False):
            raise AppException(
                message="A system reset operation is already in progress.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="RESET_IN_PROGRESS",
            )

        staged_removals: list[tuple[Path, Path]] = []
        try:
            if idem_key and idem_key in _COMPLETED_RESET_KEYS:
                raise AppException(
                    message="Duplicate reset request rejected; this reset idempotency key was already executed.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="DUPLICATE_RESET_REQUEST",
                )

            if (
                db.query(PreprocessingRun.id)
                .filter(PreprocessingRun.status.in_(["pending", "running", "processing"]))
                .first()
                is not None
                or db.query(TrafficGraph.id).filter(TrafficGraph.status == "building").first() is not None
                or db.query(DetectionRun.id).filter(DetectionRun.status == "running").first() is not None
                or db.query(AdaptationProposal.id).filter(AdaptationProposal.status == "running").first() is not None
            ):
                raise AppException(
                    message="Cannot reset AEGISNET while preprocessing, graph construction, detection, or adaptation is active.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="SYSTEM_BUSY",
                )

            backups_root = Path(settings.backups_dir).resolve()
            backups_root.mkdir(parents=True, exist_ok=True)
            ts_slug = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            backup_path = (backups_root / f"pre_reset_{ts_slug}_{uuid4().hex[:8]}.db").resolve()
            if backups_root not in backup_path.parents:
                raise AppException(
                    message="Invalid backup path resolution.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    error_code="BACKUP_FAILED",
                )

            backup_sha256 = _create_verified_sqlite_backup(settings.database_url, backup_path)

            raw_root = Path(settings.raw_data_dir).resolve()
            processed_root = Path(settings.processed_data_dir).resolve()
            candidate_paths: list[Path] = []
            for root in (raw_root, processed_root):
                if root.is_dir():
                    for child in sorted(root.iterdir()):
                        resolved = child.resolve()
                        if resolved != root and root in resolved.parents:
                            candidate_paths.append(resolved)

            deleted_counts: dict[str, int] = {
                "alert_audit_events": int(db.query(AlertAuditEvent.id).count()),
                "alerts": int(db.query(Alert.id).count()),
                "detection_run_provenances": int(db.query(DetectionRunProvenance.id).count()),
                "adaptation_proposals": int(db.query(AdaptationProposal.id).count()),
                "model_lineage_states": int(db.query(ModelLineageState.id).count()),
                "detection_runs": int(db.query(DetectionRun.id).count()),
                "traffic_graphs": int(db.query(TrafficGraph.id).count()),
                "preprocessing_runs": int(db.query(PreprocessingRun.id).count()),
                "dataset_deletion_audits": int(db.query(DatasetDeletionAudit.id).count()),
                "traffic_datasets": int(db.query(TrafficDataset.id).count()),
            }

            is_sqlite = db.bind is not None and db.bind.dialect.name == "sqlite"
            if is_sqlite and db.in_transaction():
                db.commit()
            try:
                if is_sqlite:
                    db.execute(text("BEGIN IMMEDIATE"))
                    db.execute(text("DROP TRIGGER IF EXISTS trg_alert_audit_events_no_delete"))
                    db.execute(text("DROP TRIGGER IF EXISTS trg_alerts_no_delete"))
                    db.execute(text("DROP TRIGGER IF EXISTS trg_detection_run_provenances_no_delete"))
                    db.execute(text("DROP TRIGGER IF EXISTS trg_dataset_deletion_audits_no_delete"))

                db.execute(delete(AlertAuditEvent))
                db.execute(delete(Alert))
                db.execute(delete(DetectionRunProvenance))
                db.execute(delete(AdaptationProposal))
                db.execute(delete(ModelLineageState))
                db.execute(delete(DetectionRun))
                db.execute(delete(TrafficGraph))
                db.execute(delete(PreprocessingRun))
                db.execute(delete(DatasetDeletionAudit))
                db.execute(delete(TrafficDataset))

                if is_sqlite:
                    db.execute(_TRG_DET_PROV_NO_DELETE)
                    db.execute(_TRG_ALERTS_NO_DELETE)
                    db.execute(_TRG_AUDIT_NO_DELETE)
                    db.execute(_TRG_DATASET_DELETION_AUDIT_NO_DELETE)

                audit_record = SystemResetAudit(
                    actor_id=actor_id,
                    backup_filename=backup_path.name,
                    backup_sha256=backup_sha256,
                    deleted_counts_json=json.dumps(deleted_counts, sort_keys=True),
                    cleanup_status="pending",
                )
                db.add(audit_record)
                db.flush()

                for target in candidate_paths:
                    if target.exists() or target.is_symlink():
                        staged = target.with_name(f".reset_staging_{target.name}_{uuid4().hex[:8]}")
                        target.rename(staged)
                        staged_removals.append((target, staged))

                db.commit()
                db.refresh(audit_record)
            except Exception as exc:
                db.rollback()
                for orig, staged in reversed(staged_removals):
                    try:
                        if staged.exists() and not orig.exists():
                            staged.rename(orig)
                    except OSError:
                        logger.warning("Failed to restore staged path %s -> %s", staged, orig)
                if isinstance(exc, AppException):
                    raise
                if isinstance(exc, OSError):
                    logger.exception("Pre-commit filesystem staging failed during system reset")
                    raise AppException(
                        message="Failed to stage runtime files for reset; database and files rolled back.",
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        error_code="RESET_FILESYSTEM_STAGING_FAILED",
                    ) from exc
                logger.exception("Database error during full system reset")
                raise AppException(
                    message="Failed to reset operational database tables.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    error_code="RESET_DATABASE_FAILED",
                ) from exc

            if idem_key:
                _COMPLETED_RESET_KEYS.add(idem_key)

            deleted_files_count = 0
            pending_failures: list[dict[str, str]] = []
            for _, staged in staged_removals:
                try:
                    if staged.is_dir() and not staged.is_symlink():
                        count = sum(1 for p in staged.rglob("*") if p.is_file())
                        shutil.rmtree(staged)
                        deleted_files_count += count
                    elif staged.exists() or staged.is_symlink():
                        staged.unlink()
                        deleted_files_count += 1
                except OSError as exc:
                    pending_failures.append({"staged_path": staged.name, "error": str(exc)})
                    logger.error("Post-commit reset cleanup failed for %s: %s", staged, exc)

            recovery_manifest_name: str | None = None
            if pending_failures:
                manifest_path = backups_root / f"pending_cleanup_{audit_record.id}.json"
                manifest_payload = {
                    "audit_record_id": int(audit_record.id),
                    "backup_filename": backup_path.name,
                    "pending_items": pending_failures,
                }
                manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
                recovery_manifest_name = manifest_path.name
                return SystemResetResponse(
                    status="partial_cleanup_pending",
                    audit_record_id=int(audit_record.id),
                    backup_filename=backup_path.name,
                    backup_sha256=backup_sha256,
                    deleted_counts=deleted_counts,
                    deleted_files_count=deleted_files_count,
                    cleanup_pending=True,
                    pending_cleanup_count=len(pending_failures),
                    recovery_manifest_filename=recovery_manifest_name,
                    active_model_preserved=True,
                    message=(
                        f"Database reset completed and backup '{backup_path.name}' archived, "
                        f"but {len(pending_failures)} staged filesystem item(s) could not be removed. "
                        f"Recovery manifest '{recovery_manifest_name}' was written for cleanup."
                    ),
                )

            return SystemResetResponse(
                status="reset",
                audit_record_id=int(audit_record.id),
                backup_filename=backup_path.name,
                backup_sha256=backup_sha256,
                deleted_counts=deleted_counts,
                deleted_files_count=deleted_files_count,
                cleanup_pending=False,
                pending_cleanup_count=0,
                recovery_manifest_filename=None,
                active_model_preserved=True,
                message=(
                    f"AEGISNET reset completed. Immutable pre-reset backup '{backup_path.name}' "
                    "archived; active model and schema preserved."
                ),
            )
        finally:
            _SYSTEM_RESET_LOCK.release()

def _create_verified_sqlite_backup(database_url: str, backup_path: Path) -> str:
    url = make_url(database_url)
    if url.get_backend_name() != "sqlite" or not url.database or url.database == ":memory:":
        raise AppException(
            message="Verified pre-reset backup requires a file-backed SQLite database.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="BACKUP_FAILED",
        )
    src_path = Path(url.database).resolve()
    if not src_path.exists():
        raise AppException(
            message="Source SQLite database file does not exist.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="BACKUP_FAILED",
        )
    try:
        with sqlite3.connect(str(src_path)) as src_conn, sqlite3.connect(str(backup_path)) as dst_conn:
            src_conn.backup(dst_conn)
            integrity = dst_conn.execute("PRAGMA integrity_check").fetchone()
            if not integrity or integrity[0] != "ok":
                raise OSError(f"Backup integrity check failed: {integrity}")
        digest = hashlib.sha256(backup_path.read_bytes()).hexdigest()
        os.chmod(backup_path, stat.S_IREAD)
        return digest
    except Exception as exc:
        if backup_path.exists():
            try:
                os.chmod(backup_path, stat.S_IWRITE | stat.S_IREAD)
                backup_path.unlink()
            except OSError:
                pass
        if isinstance(exc, AppException):
            raise
        raise AppException(
            message=f"Failed to create verified pre-reset backup: {exc}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="BACKUP_FAILED",
        ) from exc
