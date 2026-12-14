"""Service layer for safe traffic file validation, storage, and registration."""

import csv
import hashlib
from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile, status
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.models.traffic import TrafficDataset

logger = get_logger(__name__)

ALLOWED_EXTENSIONS: dict[str, str] = {
    ".pcap": "pcap",
    ".pcapng": "pcapng",
    ".csv": "csv",
}

PCAP_MAGIC_NUMBERS: tuple[bytes, ...] = (
    b"\xd4\xc3\xb2\xa1",  # Little-endian microsecond
    b"\xa1\xb2\xc3\xd4",  # Big-endian microsecond
    b"\x4d\x3c\xb2\xa1",  # Little-endian nanosecond
    b"\xa1\xb2\x3c\x4d",  # Big-endian nanosecond
)
PCAP_MIN_HEADER_BYTES = 24

PCAPNG_SHB_MAGIC = b"\x0a\x0d\x0d\x0a"
PCAPNG_BYTE_ORDER_MAGICS: tuple[bytes, ...] = (
    b"\x4d\x3c\x2b\x1a",  # Little-endian
    b"\x1a\x2b\x3c\x4d",  # Big-endian
)
PCAPNG_MIN_SHB_BYTES = 28


def _sanitize_filename(raw_filename: str | None) -> str:
    """Strip any directory components and validate a non-empty filename."""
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
    """Return normalized file type for allowed extensions or raise 400."""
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
    """Verify PCAP global header magic bytes and minimum length."""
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
    """Verify PCAPNG Section Header Block magic bytes and byte-order marker."""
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


def _validate_csv(file_path: Path) -> None:
    """Verify CSV is valid UTF-8 text without NUL bytes and has header + data rows."""
    try:
        with file_path.open("rb") as raw_fh:
            sample = raw_fh.read(65536)
        if b"\x00" in sample:
            raise AppException(
                message="Invalid CSV file: binary NUL bytes detected.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_CSV_FORMAT",
            )
        with file_path.open("r", encoding="utf-8-sig", newline="") as text_fh:
            reader = csv.reader(text_fh)
            non_empty_rows: list[list[str]] = []
            for row in reader:
                if any(cell.strip() for cell in row):
                    non_empty_rows.append(row)
                if len(non_empty_rows) >= 2:
                    break
    except UnicodeDecodeError as exc:
        raise AppException(
            message="Invalid CSV file: content is not valid UTF-8 text.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_CSV_FORMAT",
        ) from exc
    except csv.Error as exc:
        raise AppException(
            message=f"Invalid CSV syntax: {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_CSV_FORMAT",
        ) from exc

    if len(non_empty_rows) < 2:
        raise AppException(
            message="Invalid CSV file: must contain a non-empty header and at least one data row.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_CSV_FORMAT",
        )


def _validate_file_content(file_path: Path, file_type: str, size_bytes: int) -> None:
    """Dispatch format-specific content validation."""
    if file_type == "pcap":
        _validate_pcap(file_path, size_bytes)
    elif file_type == "pcapng":
        _validate_pcapng(file_path, size_bytes)
    elif file_type == "csv":
        _validate_csv(file_path)


def _cleanup_file(path: Path | None) -> None:
    """Best-effort removal of a temporary or partial file."""
    if path is not None and path.exists():
        try:
            path.unlink()
        except OSError as exc:
            logger.warning("Failed to remove temporary file %s: %s", path, exc)


class TrafficService:
    """Business logic for traffic dataset upload, validation, and listing."""

    async def upload_dataset(
        self,
        file: UploadFile,
        settings: Settings,
        db: Session,
    ) -> TrafficDataset:
        """Stream, validate, deduplicate, and register an uploaded traffic file."""
        original_filename = _sanitize_filename(file.filename)
        file_type = _validate_extension(original_filename)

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

            _validate_file_content(temp_path, file_type, total_bytes)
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
        """Return all registered datasets ordered from newest to oldest."""
        return (
            db.query(TrafficDataset)
            .order_by(TrafficDataset.created_at.desc(), TrafficDataset.id.desc())
            .all()
        )
