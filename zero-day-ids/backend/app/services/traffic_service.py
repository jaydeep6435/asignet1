
import csv
import hashlib
import json
import shutil
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import UploadFile, status
from sqlalchemy import or_
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.models.adaptation import AdaptationProposal, ModelLineageState
from app.models.alert import Alert, AlertAuditEvent, DetectionRunProvenance
from app.models.detection import DetectionRun
from app.models.traffic import (
    DatasetDeletionAudit,
    PreprocessingRun,
    TrafficDataset,
    TrafficGraph,
)
from app.services.csv_ingestor import resolve_csv_encoding, validate_csv_encoding_choice

logger = get_logger(__name__)

_DELETING_DATASETS_LOCK = threading.Lock()
_DELETING_DATASET_IDS: set[int] = set()

ALLOWED_EXTENSIONS: dict[str, str] = {
    ".pcap": "pcap",
    ".pcapng": "pcapng",
    ".csv": "csv",
}

PCAP_MAGIC_NUMBERS: tuple[bytes, ...] = (
    b"\xd4\xc3\xb2\xa1",
    b"\xa1\xb2\xc3\xd4",
    b"\x4d\x3c\xb2\xa1",
    b"\xa1\xb2\x3c\x4d",
)
PCAP_MIN_HEADER_BYTES = 24

PCAPNG_SHB_MAGIC = b"\x0a\x0d\x0d\x0a"
PCAPNG_BYTE_ORDER_MAGICS: tuple[bytes, ...] = (
    b"\x4d\x3c\x2b\x1a",
    b"\x1a\x2b\x3c\x4d",
)
PCAPNG_MIN_SHB_BYTES = 28

def _sanitize_filename(raw_filename: str | None) -> str:
    if not raw_filename:
        raise AppException(
            message="Uploaded file must include a valid filename.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_FILENAME",
        )
    cleaned = Path(raw_filename.replace("\\", "/")).name.strip()
    if not cleaned or cleaned in {".", ".."}:
        raise AppException(
            message="Uploaded filename is invalid.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_FILENAME",
        )
    return cleaned

def _validate_extension(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    file_type = ALLOWED_EXTENSIONS.get(suffix)
    if file_type is None:
        raise AppException(
            message=(
                f"Unsupported file extension '{suffix or '(none)'}'. "
                "Allowed extensions: .pcap, .pcapng, .csv."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="UNSUPPORTED_FILE_TYPE",
        )
    return file_type

def _validate_pcap(file_path: Path, size_bytes: int) -> None:
    if size_bytes < PCAP_MIN_HEADER_BYTES:
        raise AppException(
            message="Invalid PCAP file: file is shorter than 24-byte PCAP header.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_PCAP_SIGNATURE",
        )
    with file_path.open("rb") as fh:
        magic = fh.read(4)
    if magic not in PCAP_MAGIC_NUMBERS:
        raise AppException(
            message="Invalid PCAP file signature.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_PCAP_SIGNATURE",
        )

def _validate_pcapng(file_path: Path, size_bytes: int) -> None:
    if size_bytes < PCAPNG_MIN_SHB_BYTES:
        raise AppException(
            message="Invalid PCAPNG file: shorter than 28-byte Section Header Block.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_PCAPNG_SIGNATURE",
        )
    with file_path.open("rb") as fh:
        header = fh.read(12)
    if header[:4] != PCAPNG_SHB_MAGIC or header[8:12] not in PCAPNG_BYTE_ORDER_MAGICS:
        raise AppException(
            message="Invalid PCAPNG file signature.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_PCAPNG_SIGNATURE",
        )

def _resolve_upload_csv_options(
    file_type: str,
    *,
    dataset_profile: str | None = None,
    encoding: str | None = None,
) -> tuple[str, tuple[str, ...], bool]:
    if dataset_profile is None:
        resolved_enc = (
            validate_csv_encoding_choice(encoding) if encoding is not None else "utf-8-sig"
        )
        return resolved_enc, (), True

    from app.ml.dataset_profiles import get_dataset_profile

    profile = get_dataset_profile(dataset_profile)
    expected_fmt = "pcap" if file_type in {"pcap", "pcapng"} else "csv"
    if profile.source_format != expected_fmt:
        raise AppException(
            message=(
                f"Dataset profile '{dataset_profile}' is for '{profile.source_format}' inputs, "
                f"cannot validate uploaded '.{file_type}' file."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_DATASET_PROFILE",
        )

    if expected_fmt != "csv":
        if encoding is not None:
            validate_csv_encoding_choice(encoding)
        return "utf-8-sig", (), True

    resolved_enc = (
        validate_csv_encoding_choice(encoding) if encoding is not None else profile.encoding
    )
    resolved_fb = () if encoding is not None else profile.fallback_encodings
    return resolved_enc, resolved_fb, profile.has_header

def _validate_csv(
    file_path: Path,
    *,
    encoding: str = "utf-8-sig",
    fallback_encodings: tuple[str, ...] = (),
    has_header: bool = True,
) -> None:
    resolved_encoding = resolve_csv_encoding(
        file_path,
        encoding=encoding,
        fallback_encodings=fallback_encodings,
        error_code="INVALID_CSV_FORMAT",
    )
    min_rows = 2 if has_header else 1
    try:
        with file_path.open("r", encoding=resolved_encoding, newline="") as text_fh:
            reader = csv.reader(text_fh, strict=True)
            non_empty_rows: list[list[str]] = []
            for row in reader:
                if any(cell.strip() for cell in row):
                    non_empty_rows.append(row)
                if len(non_empty_rows) >= min_rows:
                    break
    except UnicodeDecodeError as exc:
        raise AppException(
            message=f"Invalid CSV file: content is not valid {resolved_encoding} text.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_CSV_FORMAT",
        ) from exc
    except csv.Error as exc:
        raise AppException(
            message=f"Invalid CSV syntax: {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_CSV_FORMAT",
        ) from exc

    if len(non_empty_rows) < min_rows:
        msg = (
            "Invalid CSV file: must contain a non-empty header and at least one data row."
            if has_header
            else "Invalid CSV file: headerless CSV must contain at least one non-empty data row."
        )
        raise AppException(
            message=msg,
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_CSV_FORMAT",
        )

def _validate_file_content(
    file_path: Path,
    file_type: str,
    size_bytes: int,
    *,
    csv_encoding: str = "utf-8-sig",
    csv_fallback_encodings: tuple[str, ...] = (),
    csv_has_header: bool = True,
) -> None:
    if file_type == "pcap":
        _validate_pcap(file_path, size_bytes)
    elif file_type == "pcapng":
        _validate_pcapng(file_path, size_bytes)
    elif file_type == "csv":
        _validate_csv(
            file_path,
            encoding=csv_encoding,
            fallback_encodings=csv_fallback_encodings,
            has_header=csv_has_header,
        )

def _cleanup_file(path: Path | None) -> None:
    if path is not None and path.exists():
        try:
            path.unlink()
        except OSError as exc:
            logger.warning("Failed to remove temporary file %s: %s", path, exc)

class TrafficService:

    async def upload_dataset(
        self,
        file: UploadFile,
        settings: Settings,
        db: Session,
        *,
        dataset_profile: str | None = None,
        encoding: str | None = None,
    ) -> TrafficDataset:
        original_filename = _sanitize_filename(file.filename)
        file_type = _validate_extension(original_filename)
        csv_enc, csv_fb, csv_has_header = _resolve_upload_csv_options(
            file_type,
            dataset_profile=dataset_profile,
            encoding=encoding,
        )

        raw_dir = Path(settings.raw_data_dir).resolve()
        raw_dir.mkdir(parents=True, exist_ok=True)

        temp_path = (raw_dir / f"{uuid4().hex}.part").resolve()
        final_path = (raw_dir / f"{uuid4().hex}.{file_type}").resolve()

        if temp_path.parent != raw_dir or final_path.parent != raw_dir:
            raise AppException(
                message="Invalid target storage path.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="STORAGE_PATH_ERROR",
            )

        sha256 = hashlib.sha256()
        total_bytes = 0
        moved_to_final = False

        try:
            with temp_path.open("wb") as out_fh:
                while True:
                    chunk = await file.read(settings.upload_chunk_size_bytes)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > settings.max_upload_size_bytes:
                        raise AppException(
                            message=(
                                f"Uploaded file exceeds maximum allowed size of "
                                f"{settings.max_upload_size_mb} MB."
                            ),
                            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                            error_code="FILE_TOO_LARGE",
                        )
                    sha256.update(chunk)
                    out_fh.write(chunk)

            if total_bytes == 0:
                raise AppException(
                    message="Uploaded file is empty.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="EMPTY_FILE",
                )

            _validate_file_content(
                temp_path,
                file_type,
                total_bytes,
                csv_encoding=csv_enc,
                csv_fallback_encodings=csv_fb,
                csv_has_header=csv_has_header,
            )
            file_hash = sha256.hexdigest()

            existing = (
                db.query(TrafficDataset)
                .filter(TrafficDataset.file_hash == file_hash)
                .first()
            )
            if existing is not None:
                raise AppException(
                    message=(
                        f"Duplicate file detected. Matches existing dataset ID "
                        f"{existing.id} ('{existing.filename}')."
                    ),
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="DUPLICATE_DATASET",
                )

            temp_path.replace(final_path)
            moved_to_final = True

            dataset = TrafficDataset(
                filename=original_filename,
                stored_path=final_path.name,
                file_hash=file_hash,
                file_type=file_type,
                file_size_bytes=total_bytes,
                status="uploaded",
            )
            db.add(dataset)
            db.commit()
            db.refresh(dataset)

            logger.info(
                "Registered dataset id=%s filename='%s' type=%s size=%s",
                dataset.id,
                dataset.filename,
                dataset.file_type,
                dataset.file_size_bytes,
            )
            return dataset

        except AppException:
            _cleanup_file(final_path if moved_to_final else temp_path)
            raise
        except IntegrityError as exc:
            db.rollback()
            _cleanup_file(final_path if moved_to_final else temp_path)
            raise AppException(
                message="Duplicate dataset hash conflict.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="DUPLICATE_DATASET",
            ) from exc
        except SQLAlchemyError as exc:
            db.rollback()
            _cleanup_file(final_path if moved_to_final else temp_path)
            logger.exception("Database error while registering traffic dataset")
            raise AppException(
                message="Failed to persist dataset metadata.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="DATABASE_ERROR",
            ) from exc
        except Exception as exc:
            _cleanup_file(final_path if moved_to_final else temp_path)
            logger.exception("Unexpected error during traffic dataset upload")
            raise AppException(
                message="Failed to store uploaded traffic file.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="UPLOAD_FAILED",
            ) from exc
        finally:
            await file.close()

    def list_datasets(self, db: Session) -> list[TrafficDataset]:
        return (
            db.query(TrafficDataset)
            .filter(TrafficDataset.deleted_at.is_(None))
            .order_by(TrafficDataset.created_at.desc(), TrafficDataset.id.desc())
            .all()
        )

    def delete_dataset(
        self,
        *,
        dataset_id: int,
        settings: Settings,
        db: Session,
        actor_id: str | None = None,
    ) -> dict[str, Any]:
        with _DELETING_DATASETS_LOCK:
            if dataset_id in _DELETING_DATASET_IDS:
                raise AppException(
                    message=f"Deletion for dataset {dataset_id} is already in progress.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="DATASET_DELETION_IN_PROGRESS",
                )
            _DELETING_DATASET_IDS.add(dataset_id)

        staged_removals: list[tuple[Path, Path]] = []
        try:
            dataset = db.query(TrafficDataset).filter(TrafficDataset.id == dataset_id).first()
            if dataset is None or dataset.deleted_at is not None:
                raise AppException(
                    message=f"Dataset {dataset_id} was not found or has already been deleted.",
                    status_code=status.HTTP_404_NOT_FOUND,
                    error_code="DATASET_NOT_FOUND",
                )

            if dataset.status == "processing":
                raise AppException(
                    message="Dataset cannot be deleted while preprocessing is in progress.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="DATASET_IN_USE",
                )

            active_prep = (
                db.query(PreprocessingRun.id)
                .filter(
                    PreprocessingRun.dataset_id == dataset_id,
                    PreprocessingRun.status.in_(["pending", "running", "processing"]),
                )
                .first()
            )
            if active_prep is not None:
                raise AppException(
                    message="Dataset cannot be deleted while a preprocessing run is active.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="DATASET_IN_USE",
                )

            active_graph = (
                db.query(TrafficGraph.id)
                .filter(
                    TrafficGraph.dataset_id == dataset_id,
                    TrafficGraph.status == "building",
                )
                .first()
            )
            if active_graph is not None:
                raise AppException(
                    message="Dataset cannot be deleted while graph construction is in progress.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="DATASET_IN_USE",
                )

            active_detection = (
                db.query(DetectionRun.id)
                .filter(
                    DetectionRun.dataset_id == dataset_id,
                    DetectionRun.status == "running",
                )
                .first()
            )
            if active_detection is not None:
                raise AppException(
                    message="Dataset cannot be deleted while a detection run is active.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="DATASET_IN_USE",
                )

            lineage_ref = (
                db.query(ModelLineageState.lineage_id)
                .filter(ModelLineageState.baseline_dataset_id == dataset_id)
                .first()
            )
            proposal_ref = (
                db.query(AdaptationProposal.id)
                .filter(
                    or_(
                        AdaptationProposal.support_dataset_id == dataset_id,
                        AdaptationProposal.evaluation_dataset_id == dataset_id,
                    )
                )
                .first()
            )
            if lineage_ref is not None or proposal_ref is not None:
                raise AppException(
                    message=(
                        "Dataset is referenced by continual adaptation lineage/proposal records "
                        "and cannot be deleted."
                    ),
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="DATASET_REFERENCED_BY_LINEAGE",
                )

            raw_root = Path(settings.raw_data_dir).resolve()
            processed_root = Path(settings.processed_data_dir).resolve()
            candidate_paths: list[Path] = []

            if dataset.stored_path:
                raw_candidate = (raw_root / dataset.stored_path).resolve()
                if raw_candidate != raw_root and raw_root in raw_candidate.parents:
                    candidate_paths.append(raw_candidate)

            dataset_processed_dir = (processed_root / f"dataset_{dataset_id}").resolve()
            if dataset_processed_dir != processed_root and processed_root in dataset_processed_dir.parents:
                candidate_paths.append(dataset_processed_dir)

            prep_runs = db.query(PreprocessingRun).filter(PreprocessingRun.dataset_id == dataset_id).all()
            graphs = db.query(TrafficGraph).filter(TrafficGraph.dataset_id == dataset_id).all()
            det_runs = db.query(DetectionRun).filter(DetectionRun.dataset_id == dataset_id).all()

            for rec in [*prep_runs, *graphs, *det_runs]:
                rel = getattr(rec, "artifact_dir", None)
                if rel:
                    p = (processed_root / rel).resolve()
                    if (
                        p != processed_root
                        and processed_root in p.parents
                        and p != dataset_processed_dir
                        and dataset_processed_dir not in p.parents
                    ):
                        candidate_paths.append(p)

            corpus_dir = (processed_root / "corpus").resolve()
            if corpus_dir.is_dir() and processed_root in corpus_dir.parents:
                for cache_file in corpus_dir.glob("*.json"):
                    try:
                        payload = json.loads(cache_file.read_text(encoding="utf-8"))
                        ds_ids = payload.get("dataset_ids")
                        if isinstance(ds_ids, list) and dataset_id in ds_ids:
                            candidate_paths.append(cache_file.resolve())
                    except (OSError, ValueError) as exc:
                        logger.debug("Skipping unreadable corpus cache file %s: %s", cache_file, exc)

            det_run_ids = [int(r.id) for r in det_runs]
            alert_rows = (
                db.query(Alert.id)
                .filter(
                    or_(
                        Alert.dataset_id == dataset_id,
                        Alert.detection_run_id.in_(det_run_ids) if det_run_ids else False,
                    )
                )
                .all()
            )
            alert_ids = [int(row[0]) for row in alert_rows]
            audit_event_count = (
                db.query(AlertAuditEvent.id)
                .filter(AlertAuditEvent.alert_id.in_(alert_ids))
                .count()
                if alert_ids
                else 0
            )

            prov_filter = (
                or_(
                    DetectionRunProvenance.dataset_id == dataset_id,
                    DetectionRunProvenance.detection_run_id.in_(det_run_ids),
                )
                if det_run_ids
                else (DetectionRunProvenance.dataset_id == dataset_id)
            )
            prov_count = db.query(DetectionRunProvenance.id).filter(prov_filter).count()

            deleted_at_ts = datetime.now(UTC)
            unique_paths = list(dict.fromkeys(candidate_paths))
            cleanup_summary = {
                "raw_file_purged": bool(dataset.stored_path),
                "candidate_paths_count": len(unique_paths),
                "preserved_preprocessing_runs": len(prep_runs),
                "preserved_graphs": len(graphs),
                "preserved_detection_runs": len(det_run_ids),
                "preserved_alerts": len(alert_ids),
                "preserved_audit_events": int(audit_event_count),
                "preserved_provenance_records": int(prov_count),
            }

            try:
                dataset.deleted_at = deleted_at_ts
                dataset.deletion_reason = "Deleted by operator; source artifacts purged."
                audit_record = DatasetDeletionAudit(
                    dataset_id=int(dataset.id),
                    filename=str(dataset.filename),
                    file_hash=str(dataset.file_hash),
                    actor_id=(actor_id.strip()[:128] if actor_id and actor_id.strip() else "operator"),
                    artifact_cleanup_summary_json=json.dumps(cleanup_summary, sort_keys=True),
                    deleted_at=deleted_at_ts,
                )
                db.add(audit_record)
                db.flush()

                for target in unique_paths:
                    if target.exists() or target.is_symlink():
                        staged = target.with_name(f".deleting_{target.name}_{uuid4().hex[:8]}")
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
                    logger.exception("Filesystem cleanup failure while deleting dataset %s", dataset_id)
                    raise AppException(
                        message="Failed to clean up dataset files on disk; deletion rolled back.",
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        error_code="DATASET_FILESYSTEM_CLEANUP_FAILED",
                    ) from exc
                logger.exception("Database error while deleting dataset %s", dataset_id)
                raise AppException(
                    message="Failed to soft-delete dataset records in database.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    error_code="DATABASE_ERROR",
                ) from exc

            deleted_files_count = 0
            for _, staged in staged_removals:
                try:
                    if staged.is_dir() and not staged.is_symlink():
                        deleted_files_count += sum(1 for p in staged.rglob("*") if p.is_file())
                        shutil.rmtree(staged)
                    elif staged.exists() or staged.is_symlink():
                        staged.unlink()
                        deleted_files_count += 1
                except OSError:
                    logger.warning("Post-commit cleanup warning for staged path %s", staged)

            return {
                "status": "deleted",
                "dataset_id": int(dataset_id),
                "filename": str(dataset.filename),
                "audit_record_id": int(audit_record.id),
                "deleted_preprocessing_runs": 0,
                "deleted_graphs": 0,
                "deleted_detection_runs": 0,
                "deleted_alerts": 0,
                "deleted_provenance_records": 0,
                "preserved_detection_runs": len(det_run_ids),
                "preserved_alerts": len(alert_ids),
                "preserved_audit_events": int(audit_event_count),
                "preserved_provenance_records": int(prov_count),
                "deleted_files_count": deleted_files_count,
                "message": (
                    f"Dataset '{dataset.filename}' marked deleted and {deleted_files_count} "
                    "artifact file(s) purged; historical audit and provenance records preserved."
                ),
            }
        finally:
            with _DELETING_DATASETS_LOCK:
                _DELETING_DATASET_IDS.discard(dataset_id)
