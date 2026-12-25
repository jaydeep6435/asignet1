
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import stat
import sys
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import status
from sqlalchemy import desc
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.ml.baseline_artifacts import load_baseline_artifacts
from app.ml.continual_contracts import (
    ActiveVersionManifest,
    ApprovalMetadata,
    ClassAdaptationRequest,
    EncoderCompatibilityMetadata,
    ModelLineageMetadata,
    ModelVersionManifest,
    PromotionApprovalRecord,
    RecoveryAuthorizationRecord,
    RegisteredClassEntry,
    RegressionEvaluationReference,
    RegressionGateConfig,
    ReviewedSupportExample,
    RollbackAuthorizationRecord,
    VersionMetadata,
    parse_version_id,
)
from app.ml.embedding_extractor import ExtractedEmbeddings, extract_partition_embeddings
from app.ml.experiment_registry import FeatureSchemaMetadata
from app.ml.few_shot_episodes import normalize_label
from app.ml.forgetting_evaluator import (
    VersionRegressionReport,
    evaluate_forgetting_and_regression,
)
from app.ml.graph_dataset import (
    EdgeLabels,
    LoadedGraphArtifacts,
    build_partition_graph_view,
    load_edge_labels,
    load_graph_artifacts,
)
from app.ml.incremental_adapter import (
    add_confirmed_attack_class,
    initialize_class_registry,
)
from app.ml.model_promoter import (
    ACTIVE_MANIFEST_FILENAME,
    LineagePromotionLock,
    load_active_manifest,
    promote_staged_candidate,
)
from app.ml.model_rollback import (
    activate_recovered_version,
    audit_inactive_versions,
    rollback_active_version,
)
from app.ml.model_version_store import (
    ModelVersionStore,
    compute_file_sha256,
)
from app.models.adaptation import AdaptationProposal, ModelLineageState
from app.models.traffic import PreprocessingRun, TrafficDataset, TrafficGraph
from app.schemas.models import (
    AdaptationApprovalRequest,
    AdaptationProposalCreateRequest,
    AdaptationProposalListResponse,
    AdaptationProposalResponse,
    AdaptationRejectionRequest,
    DbFlowRef,
    InactiveVersionInspectionItem,
    LineageBootstrapRequest,
    LineageListResponse,
    LineageRecoverRequest,
    LineageRecoveryResponse,
    LineageRollbackRequest,
    LineageSummaryResponse,
    ModelStatusResponse,
    ParentModelFingerprintSchema,
    RegressionGatesInput,
)
from app.services.model_lifecycle_service import (
    ActiveRuntimeBundle,
    ModelLifecycleManager,
    _build_compat_spec,
    _validate_safe_experiment_id,
    _validate_safe_lineage_id,
    build_stage_b_runtime_bundle,
    canonical_sha256_json,
    compute_parent_model_fingerprint,
    resolve_verified_baseline_paths,
)

logger = get_logger(__name__)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PROCESSED_LABELS_FILENAME = "labels.parquet"

_MAX_DB_DATASET_ID = (1 << 20) - 1
_MAX_DB_RUN_ID = (1 << 20) - 1
_MAX_DB_FLOW_ID = (1 << 22) - 1
_MAX_OFFLINE_FLOW_ID = (1 << 62) - 1
_OFFLINE_BIT = 1 << 62

@dataclass(frozen=True)
class VerifiedRawSource:

    dataset_id: int
    source_sha256: str
    file_size_bytes: int
    stored_filename: str

@dataclass(frozen=True)
class VerifiedDatasetGraph:

    dataset: TrafficDataset
    prep_run: PreprocessingRun
    graph_rec: TrafficGraph
    raw_source: VerifiedRawSource
    graph_dir: Path
    prep_dir: Path

@dataclass(frozen=True)
class ParsedHistoricalLedger:

    entries: tuple[dict[str, Any], ...]
    ledger_json: str
    ledger_sha256: str
    db_run_keys: set[tuple[int, int, int]]
    offline_keys: set[tuple[str, str, int]]
    source_content_keys: set[tuple[str, int]]
    db_dataset_ids: set[int]

def _utc_now() -> datetime:
    return datetime.now(UTC)

def _hash_int_sequence(values: list[int] | tuple[int, ...]) -> str:
    hasher = hashlib.sha256()
    for v in values:
        hasher.update(f"{int(v)},".encode("ascii"))
    return hasher.hexdigest()

def encode_db_flow_identity(dataset_id: int, preprocessing_run_id: int, flow_id: int) -> int:
    if not (1 <= dataset_id <= _MAX_DB_DATASET_ID):
        raise AppException(
            message=f"dataset_id={dataset_id} exceeds bounded 63-bit identity encoding limits.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="FLOW_IDENTITY_ENCODING_OVERFLOW",
        )
    if not (1 <= preprocessing_run_id <= _MAX_DB_RUN_ID):
        raise AppException(
            message=(
                f"preprocessing_run_id={preprocessing_run_id} exceeds bounded 63-bit identity "
                "encoding limits."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="FLOW_IDENTITY_ENCODING_OVERFLOW",
        )
    if not (0 <= flow_id <= _MAX_DB_FLOW_ID):
        raise AppException(
            message=f"flow_id={flow_id} exceeds bounded 63-bit identity encoding limits.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="FLOW_IDENTITY_ENCODING_OVERFLOW",
        )
    return (dataset_id << 42) | (preprocessing_run_id << 22) | flow_id

def encode_offline_flow_identity(flow_id: int) -> int:
    if not (0 <= flow_id <= _MAX_OFFLINE_FLOW_ID):
        raise AppException(
            message=f"offline flow_id={flow_id} exceeds bounded 63-bit identity encoding limits.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="FLOW_IDENTITY_ENCODING_OVERFLOW",
        )
    return _OFFLINE_BIT | flow_id

def _validate_clean_operator_id(operator_id: str | None) -> str:
    if not isinstance(operator_id, str):
        raise AppException(
            message="Missing X-Aegis-Operator-Id authentication header.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            error_code="UNAUTHORIZED_OPERATOR",
        )
    cleaned = operator_id.strip()
    if (
        cleaned != operator_id
        or not cleaned
        or "@" in cleaned
        or _SAFE_ID_RE.fullmatch(cleaned) is None
    ):
        raise AppException(
            message="Operator identifier is invalid or malformed.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            error_code="UNAUTHORIZED_OPERATOR",
        )
    return cleaned

def authenticate_operator(
    *,
    operator_id: str | None,
    operator_token: str | None,
    settings: Settings,
) -> str:
    env = (settings.environment or "").strip().lower()
    try:
        credentials = settings.parsed_operator_credentials()
    except (ValueError, TypeError) as exc:
        raise AppException(
            message="Configured operator credentials are invalid.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="OPERATOR_AUTH_NOT_CONFIGURED",
        ) from exc

    if env != "development":
        if len(credentials) < 2:
            raise AppException(
                message=(
                    "At least two distinct authenticated operators must be configured in "
                    "non-development environments."
                ),
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                error_code="OPERATOR_AUTH_NOT_CONFIGURED",
            )
    elif not credentials:
        return _validate_clean_operator_id(operator_id)

    clean_op = _validate_clean_operator_id(operator_id)
    presented = operator_token if isinstance(operator_token, str) else ""

    expected_tokens = credentials.get(clean_op)
    if not expected_tokens:
        hmac.compare_digest(presented.encode(), b"dummy-aegis-verification-token-pad")
        raise AppException(
            message="Operator credentials could not be verified.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            error_code="UNAUTHORIZED_OPERATOR",
        )

    matched = 0
    presented_bytes = presented.encode()
    for valid_tok in expected_tokens:
        matched |= int(hmac.compare_digest(presented_bytes, valid_tok.encode()))
    if not presented or matched != 1:
        raise AppException(
            message="Operator credentials could not be verified.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            error_code="UNAUTHORIZED_OPERATOR",
        )
    return clean_op

def _enforce_two_person_review(
    *,
    proposed_by: str,
    approving_operator: str,
    settings: Settings,
) -> None:
    env = (settings.environment or "").strip().lower()
    must_enforce = env != "development" or bool(settings.enforce_two_person_review)
    if must_enforce and proposed_by.lower() == approving_operator.lower():
        raise AppException(
            message=(
                f"Operator '{approving_operator}' cannot approve or promote their own adaptation proposal."
            ),
            status_code=status.HTTP_409_CONFLICT,
            error_code="SAME_ACTOR_APPROVAL_FORBIDDEN",
        )

def _validate_raw_storage_inputs(raw_data_dir: str, stored_path: str) -> tuple[str, str]:
    if not isinstance(raw_data_dir, str) or not raw_data_dir.strip() or "\x00" in raw_data_dir:
        raise AppException(
            message="Configured raw_data_dir is invalid.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_STORAGE_PATH",
        )
    raw_dir_segments = [seg for seg in re.split(r"[\\/]+", raw_data_dir.strip()) if seg != ""]
    if any(seg in {".", ".."} for seg in raw_dir_segments):
        raise AppException(
            message="Configured raw_data_dir must not contain '.' or '..' traversal segments.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_STORAGE_PATH",
        )

    if (
        not isinstance(stored_path, str)
        or not stored_path
        or stored_path.strip() != stored_path
        or stored_path in {".", ".."}
        or "\x00" in stored_path
        or "/" in stored_path
        or "\\" in stored_path
        or ":" in stored_path
    ):
        raise AppException(
            message="Dataset stored_path must be a single safe relative filename inside raw_data_dir.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_STORAGE_PATH",
        )

    return os.path.abspath(raw_data_dir), stored_path

def _resolve_safe_processed_dir(processed_root_str: str, rel_path: str | None) -> Path:
    if not rel_path or "\x00" in rel_path:
        raise AppException(
            message="Missing or invalid processed artifact path.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_STORAGE_PATH",
        )
    root = Path(processed_root_str).resolve()
    rel = Path(rel_path)
    if rel.is_absolute() or any(part in {"", ".", ".."} for part in rel.parts):
        raise AppException(
            message="Processed artifact path contains unsafe traversal components.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_STORAGE_PATH",
        )
    candidate = (root / rel).resolve()
    if not candidate.is_relative_to(root) or candidate == root or candidate.is_symlink():
        raise AppException(
            message="Processed artifact path escapes processed_data_dir.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_STORAGE_PATH",
        )
    return candidate

def _hash_stream(fh: Any) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    while True:
        chunk = fh.read(65536)
        if not chunk:
            break
        digest.update(chunk)
        total += len(chunk)
    return digest.hexdigest(), total

def _stat_invariance_tuple(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns), int(st.st_ctime_ns))

def _normalize_win_final_path(raw_final: str) -> str:
    cleaned = raw_final
    if cleaned.startswith("\\\\?\\UNC\\"):
        cleaned = "\\\\" + cleaned[8:]
    elif cleaned.startswith("\\\\?\\"):
        cleaned = cleaned[4:]
    return os.path.normcase(os.path.normpath(cleaned))

def _verify_raw_source_windows(
    *,
    abs_raw_root: str,
    stored_filename: str,
    failure_error_code: str,
) -> tuple[str, int]:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    generic_read = 0x80000000
    file_share_read = 0x00000001
    file_share_write = 0x00000002
    open_existing = 3
    flag_backup_semantics = 0x02000000
    flag_open_reparse_point = 0x00200000
    attr_reparse_point = 0x0400
    attr_directory = 0x0010
    file_type_disk = 0x0001
    invalid_handle = ctypes.c_void_p(-1).value

    create_file_w = kernel32.CreateFileW
    create_file_w.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    create_file_w.restype = wintypes.HANDLE

    get_final_path = kernel32.GetFinalPathNameByHandleW
    get_final_path.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
    get_final_path.restype = wintypes.DWORD

    get_file_type = kernel32.GetFileType
    get_file_type.argtypes = [wintypes.HANDLE]
    get_file_type.restype = wintypes.DWORD

    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    close_handle.restype = wintypes.BOOL

    def _final_path(handle: Any) -> str:
        buf_size = 512
        for _ in range(4):
            buf = ctypes.create_unicode_buffer(buf_size)
            res = get_final_path(handle, buf, buf_size, 0)
            if res == 0:
                err = ctypes.get_last_error()
                raise AppException(
                    message=f"Could not resolve canonical path for verified handle (winerr={err}).",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code=failure_error_code,
                )
            if res < buf_size:
                return _normalize_win_final_path(buf.value)
            buf_size = res + 1
        raise AppException(
            message="Canonical path exceeds supported buffer length.",
            status_code=status.HTTP_409_CONFLICT,
            error_code=failure_error_code,
        )

    root_fd: int | None = None
    child_fd: int | None = None
    fh: Any = None
    try:
        root_handle = create_file_w(
            abs_raw_root,
            generic_read,
            file_share_read | file_share_write,
            None,
            open_existing,
            flag_backup_semantics | flag_open_reparse_point,
            None,
        )
        if root_handle == invalid_handle or root_handle is None:
            raise AppException(
                message="Raw storage root directory could not be opened safely.",
                status_code=status.HTTP_409_CONFLICT,
                error_code=failure_error_code,
            )
        try:
            root_fd = msvcrt.open_osfhandle(root_handle, os.O_RDONLY)
        except OSError:
            close_handle(root_handle)
            raise

        root_os_handle = msvcrt.get_osfhandle(root_fd)
        root_pre_stat = os.fstat(root_fd)
        root_attrs = int(getattr(root_pre_stat, "st_file_attributes", 0))
        root_reparse = int(getattr(root_pre_stat, "st_reparse_tag", 0))
        if (
            not stat.S_ISDIR(root_pre_stat.st_mode)
            or (root_attrs & attr_reparse_point) != 0
            or root_reparse != 0
        ):
            raise AppException(
                message="Raw storage root must be a real directory, not a symlink or reparse point.",
                status_code=status.HTTP_409_CONFLICT,
                error_code=failure_error_code,
            )
        root_final_pre = _final_path(root_os_handle)
        if _normalize_win_final_path(abs_raw_root) != root_final_pre:
            raise AppException(
                message="Configured raw_data_dir traverses a symlink or reparse ancestor.",
                status_code=status.HTTP_409_CONFLICT,
                error_code=failure_error_code,
            )

        child_path = os.path.join(abs_raw_root, stored_filename)
        root_recheck_stat = os.fstat(root_fd)
        if (
            _final_path(root_os_handle) != root_final_pre
            or (root_recheck_stat.st_dev, root_recheck_stat.st_ino)
            != (root_pre_stat.st_dev, root_pre_stat.st_ino)
        ):
            raise AppException(
                message="Raw storage root changed immediately prior to source verification.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="SOURCE_CONCURRENT_MODIFICATION",
            )

        child_handle = create_file_w(
            child_path,
            generic_read,
            file_share_read,
            None,
            open_existing,
            flag_open_reparse_point,
            None,
        )
        if child_handle == invalid_handle or child_handle is None:
            err = ctypes.get_last_error()
            raise AppException(
                message=f"Raw dataset source file is missing, locked for writing, or inaccessible (winerr={err}).",
                status_code=status.HTTP_409_CONFLICT,
                error_code=failure_error_code,
            )
        try:
            if get_file_type(child_handle) != file_type_disk:
                close_handle(child_handle)
                raise AppException(
                    message="Raw dataset source is not a disk regular file.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code=failure_error_code,
                )
            child_fd = msvcrt.open_osfhandle(child_handle, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        except OSError:
            close_handle(child_handle)
            raise

        fh = os.fdopen(child_fd, "rb", closefd=True)
        child_fd = None
        child_os_handle = msvcrt.get_osfhandle(fh.fileno())
        pre_stat = os.fstat(fh.fileno())
        child_attrs = int(getattr(pre_stat, "st_file_attributes", 0))
        child_reparse = int(getattr(pre_stat, "st_reparse_tag", 0))
        if (
            not stat.S_ISREG(pre_stat.st_mode)
            or (child_attrs & (attr_reparse_point | attr_directory)) != 0
            or child_reparse != 0
        ):
            raise AppException(
                message="Raw dataset source must be a regular non-reparse file.",
                status_code=status.HTTP_409_CONFLICT,
                error_code=failure_error_code,
            )

        child_final_pre = _final_path(child_os_handle)
        if (
            _normalize_win_final_path(os.path.dirname(child_final_pre)) != root_final_pre
            or os.path.normcase(os.path.basename(child_final_pre)) != os.path.normcase(stored_filename)
        ):
            raise AppException(
                message="Raw dataset source handle does not resolve directly inside verified raw_data_dir.",
                status_code=status.HTTP_409_CONFLICT,
                error_code=failure_error_code,
            )

        root_post_open_stat = os.fstat(root_fd)
        if (
            _final_path(root_os_handle) != root_final_pre
            or (root_post_open_stat.st_dev, root_post_open_stat.st_ino)
            != (root_pre_stat.st_dev, root_pre_stat.st_ino)
        ):
            raise AppException(
                message="Raw storage root identity changed during source open.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="SOURCE_CONCURRENT_MODIFICATION",
            )

        lstat_child = os.lstat(child_path)
        if (lstat_child.st_dev, lstat_child.st_ino) != (pre_stat.st_dev, pre_stat.st_ino):
            raise AppException(
                message="Raw source directory entry identity changed concurrently.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="SOURCE_CONCURRENT_MODIFICATION",
            )

        actual_sha256, total_bytes = _hash_stream(fh)

        post_stat = os.fstat(fh.fileno())
        if (
            _stat_invariance_tuple(post_stat) != _stat_invariance_tuple(pre_stat)
            or total_bytes != int(pre_stat.st_size)
            or _final_path(child_os_handle) != child_final_pre
            or _final_path(root_os_handle) != root_final_pre
            or (os.fstat(root_fd).st_dev, os.fstat(root_fd).st_ino)
            != (root_pre_stat.st_dev, root_pre_stat.st_ino)
        ):
            raise AppException(
                message="Raw dataset source or storage root changed during SHA-256 verification.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="SOURCE_CONCURRENT_MODIFICATION",
            )
        return actual_sha256, total_bytes
    except AppException:
        raise
    except OSError as exc:
        raise AppException(
            message=f"Failed TOCTOU-safe raw source verification: {exc}",
            status_code=status.HTTP_409_CONFLICT,
            error_code=failure_error_code,
        ) from exc
    finally:
        if fh is not None:
            fh.close()
        elif child_fd is not None:
            os.close(child_fd)
        if root_fd is not None:
            os.close(root_fd)

def _open_posix_root_dir_nofollow(abs_raw_root: str, *, failure_error_code: str) -> int:
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    o_directory = getattr(os, "O_DIRECTORY", 0)
    o_nonblock = getattr(os, "O_NONBLOCK", 0)

    if not os.path.isabs(abs_raw_root):
        raise AppException(
            message="Configured raw_data_dir must resolve to an absolute path.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_STORAGE_PATH",
        )

    parts = [part for part in abs_raw_root.split("/") if part]
    cur_fd = os.open("/", os.O_RDONLY | o_directory | o_nonblock)
    try:
        for part in parts:
            next_fd = os.open(
                part,
                os.O_RDONLY | o_nofollow | o_directory | o_nonblock,
                dir_fd=cur_fd,
            )
            os.close(cur_fd)
            cur_fd = next_fd
        return cur_fd
    except OSError as exc:
        os.close(cur_fd)
        raise AppException(
            message=f"Raw storage root contains a symlink or inaccessible directory: {exc}",
            status_code=status.HTTP_409_CONFLICT,
            error_code=failure_error_code,
        ) from exc

def _verify_raw_source_posix(
    *,
    abs_raw_root: str,
    stored_filename: str,
    failure_error_code: str,
) -> tuple[str, int]:
    o_nofollow = getattr(os, "O_NOFOLLOW", 0)
    o_nonblock = getattr(os, "O_NONBLOCK", 0)

    root_fd: int | None = None
    fd: int | None = None
    fh: Any = None
    verify_root_fd: int | None = None
    try:
        root_fd = _open_posix_root_dir_nofollow(abs_raw_root, failure_error_code=failure_error_code)
        root_pre_stat = os.fstat(root_fd)
        if not stat.S_ISDIR(root_pre_stat.st_mode):
            raise AppException(
                message="Verified raw root descriptor is not a directory.",
                status_code=status.HTTP_409_CONFLICT,
                error_code=failure_error_code,
            )

        fd = os.open(stored_filename, os.O_RDONLY | o_nofollow | o_nonblock, dir_fd=root_fd)
        pre_stat = os.fstat(fd)
        if not stat.S_ISREG(pre_stat.st_mode):
            raise AppException(
                message="Raw dataset source must be a regular file (FIFOs/sockets/symlinks rejected).",
                status_code=status.HTTP_409_CONFLICT,
                error_code=failure_error_code,
            )

        entry_stat = os.stat(stored_filename, dir_fd=root_fd, follow_symlinks=False)
        if (entry_stat.st_dev, entry_stat.st_ino) != (pre_stat.st_dev, pre_stat.st_ino):
            raise AppException(
                message="Raw dataset directory entry identity does not match opened descriptor.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="SOURCE_CONCURRENT_MODIFICATION",
            )

        fh = os.fdopen(fd, "rb", closefd=True)
        fd = None
        actual_sha256, total_bytes = _hash_stream(fh)

        post_stat = os.fstat(fh.fileno())
        post_entry_stat = os.stat(stored_filename, dir_fd=root_fd, follow_symlinks=False)
        root_post_stat = os.fstat(root_fd)
        if (
            _stat_invariance_tuple(post_stat) != _stat_invariance_tuple(pre_stat)
            or total_bytes != int(pre_stat.st_size)
            or (post_entry_stat.st_dev, post_entry_stat.st_ino) != (pre_stat.st_dev, pre_stat.st_ino)
            or (root_post_stat.st_dev, root_post_stat.st_ino)
            != (root_pre_stat.st_dev, root_pre_stat.st_ino)
        ):
            raise AppException(
                message="Raw dataset source changed concurrently during SHA-256 verification.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="SOURCE_CONCURRENT_MODIFICATION",
            )

        verify_root_fd = _open_posix_root_dir_nofollow(
            abs_raw_root, failure_error_code="SOURCE_CONCURRENT_MODIFICATION"
        )
        verify_root_stat = os.fstat(verify_root_fd)
        if (verify_root_stat.st_dev, verify_root_stat.st_ino) != (
            root_pre_stat.st_dev,
            root_pre_stat.st_ino,
        ):
            raise AppException(
                message="Raw storage root path target changed during SHA-256 verification.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="SOURCE_CONCURRENT_MODIFICATION",
            )
        return actual_sha256, total_bytes
    except AppException:
        raise
    except OSError as exc:
        raise AppException(
            message=f"Raw dataset source could not be opened or verified safely: {exc}",
            status_code=status.HTTP_409_CONFLICT,
            error_code=failure_error_code,
        ) from exc
    finally:
        if verify_root_fd is not None:
            os.close(verify_root_fd)
        if fh is not None:
            fh.close()
        elif fd is not None:
            os.close(fd)
        if root_fd is not None:
            os.close(root_fd)

def verify_dataset_raw_source(
    *,
    dataset: TrafficDataset,
    settings: Settings,
    failure_error_code: str = "SOURCE_PROVENANCE_UNAVAILABLE",
) -> VerifiedRawSource:
    abs_raw_root, stored_filename = _validate_raw_storage_inputs(
        settings.raw_data_dir,
        dataset.stored_path,
    )
    if not _SHA256_RE.fullmatch(dataset.file_hash or "") or int(dataset.file_size_bytes) < 0:
        raise AppException(
            message=f"Dataset {dataset.id} has invalid persisted file_hash or byte size metadata.",
            status_code=status.HTTP_409_CONFLICT,
            error_code=failure_error_code,
        )

    if sys.platform == "win32":
        actual_sha256, total_bytes = _verify_raw_source_windows(
            abs_raw_root=abs_raw_root,
            stored_filename=stored_filename,
            failure_error_code=failure_error_code,
        )
    else:
        actual_sha256, total_bytes = _verify_raw_source_posix(
            abs_raw_root=abs_raw_root,
            stored_filename=stored_filename,
            failure_error_code=failure_error_code,
        )

    if actual_sha256 != dataset.file_hash or total_bytes != int(dataset.file_size_bytes):
        mismatch_code = (
            failure_error_code
            if failure_error_code == "BASELINE_SOURCE_VERIFICATION_FAILED"
            else "SOURCE_HASH_MISMATCH"
        )
        raise AppException(
            message=(
                f"Dataset {dataset.id} raw source integrity mismatch against persisted "
                "file_hash/file_size_bytes."
            ),
            status_code=status.HTTP_409_CONFLICT,
            error_code=mismatch_code,
        )

    return VerifiedRawSource(
        dataset_id=int(dataset.id),
        source_sha256=actual_sha256,
        file_size_bytes=total_bytes,
        stored_filename=stored_filename,
    )

def _serialize_ledger(entries: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> tuple[str, str]:
    payload = {"schema_version": "1.0", "entries": list(entries)}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(raw.encode()).hexdigest()
    return raw, digest

def _parse_and_verify_ledger(
    *,
    ledger_json: str,
    expected_sha256: str,
    version_manifest: ModelVersionManifest | None = None,
) -> ParsedHistoricalLedger:
    if not ledger_json or not _SHA256_RE.fullmatch(expected_sha256 or ""):
        raise AppException(
            message="Historical support provenance metadata is missing or invalid.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="HISTORICAL_SUPPORT_PROVENANCE_UNAVAILABLE",
        )
    actual_sha = hashlib.sha256(ledger_json.encode()).hexdigest()
    if actual_sha != expected_sha256:
        raise AppException(
            message="Historical support ledger SHA-256 verification failed.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="HISTORICAL_SUPPORT_PROVENANCE_UNAVAILABLE",
        )

    try:
        decoded = json.loads(ledger_json)
    except json.JSONDecodeError as exc:
        raise AppException(
            message=f"Malformed historical support ledger JSON: {exc}",
            status_code=status.HTTP_409_CONFLICT,
            error_code="HISTORICAL_SUPPORT_PROVENANCE_UNAVAILABLE",
        ) from exc

    if not isinstance(decoded, dict) or decoded.get("schema_version") != "1.0":
        raise AppException(
            message="Unsupported or malformed historical support ledger schema.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="HISTORICAL_SUPPORT_PROVENANCE_UNAVAILABLE",
        )
    raw_entries = decoded.get("entries")
    if not isinstance(raw_entries, list) or len(raw_entries) < 5:
        raise AppException(
            message="Historical support ledger must contain at least 5 baseline entries.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="HISTORICAL_SUPPORT_PROVENANCE_UNAVAILABLE",
        )

    db_run_keys: set[tuple[int, int, int]] = set()
    offline_keys: set[tuple[str, str, int]] = set()
    source_content_keys: set[tuple[str, int]] = set()
    db_dataset_ids: set[int] = set()
    cleaned_entries: list[dict[str, Any]] = []

    for item in raw_entries:
        if not isinstance(item, dict):
            raise AppException(
                message="Historical support ledger entry must be a JSON object.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="HISTORICAL_SUPPORT_PROVENANCE_UNAVAILABLE",
            )
        origin = item.get("origin")
        src_sha = item.get("source_sha256")
        fid = item.get("flow_id")
        if (
            origin not in {"offline_baseline", "db_baseline", "stage_b_adaptation"}
            or not isinstance(src_sha, str)
            or not _SHA256_RE.fullmatch(src_sha)
            or not isinstance(fid, int)
            or isinstance(fid, bool)
            or fid < 0
        ):
            raise AppException(
                message="Historical support entry missing required source_sha256 or flow_id provenance.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="HISTORICAL_SUPPORT_PROVENANCE_UNAVAILABLE",
            )

        source_content_keys.add((src_sha, int(fid)))
        if origin == "offline_baseline":
            exp_id = item.get("experiment_id")
            if not isinstance(exp_id, str) or not exp_id.strip():
                raise AppException(
                    message="Offline baseline ledger entry missing experiment_id.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="HISTORICAL_SUPPORT_PROVENANCE_UNAVAILABLE",
                )
            offline_keys.add((exp_id, src_sha, int(fid)))
        else:
            ds_id = item.get("dataset_id")
            run_id = item.get("preprocessing_run_id")
            if (
                not isinstance(ds_id, int)
                or isinstance(ds_id, bool)
                or ds_id < 1
                or not isinstance(run_id, int)
                or isinstance(run_id, bool)
                or run_id < 1
            ):
                raise AppException(
                    message="DB/Stage-B ledger entry missing dataset_id or preprocessing_run_id.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="HISTORICAL_SUPPORT_PROVENANCE_UNAVAILABLE",
                )
            db_run_keys.add((int(ds_id), int(run_id), int(fid)))
            db_dataset_ids.add(int(ds_id))
        cleaned_entries.append(dict(item))

    if version_manifest is not None:
        manifest_meta = version_manifest.metadata.get("historical_support_provenance")
        if not isinstance(manifest_meta, dict):
            raise AppException(
                message="Version manifest missing required historical_support_provenance snapshot.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="HISTORICAL_SUPPORT_PROVENANCE_UNAVAILABLE",
            )
        m_entries = manifest_meta.get("entries")
        m_sha = manifest_meta.get("ledger_sha256")
        if (
            not isinstance(m_entries, list)
            or not isinstance(m_sha, str)
            or not _SHA256_RE.fullmatch(m_sha)
        ):
            raise AppException(
                message="Version manifest historical_support_provenance metadata is malformed.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="HISTORICAL_SUPPORT_PROVENANCE_UNAVAILABLE",
            )
        _, recomputed_m_sha = _serialize_ledger(m_entries)
        if recomputed_m_sha != m_sha:
            raise AppException(
                message="Version manifest historical support ledger SHA-256 mismatch.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="HISTORICAL_SUPPORT_PROVENANCE_UNAVAILABLE",
            )

    return ParsedHistoricalLedger(
        entries=tuple(cleaned_entries),
        ledger_json=ledger_json,
        ledger_sha256=expected_sha256,
        db_run_keys=db_run_keys,
        offline_keys=offline_keys,
        source_content_keys=source_content_keys,
        db_dataset_ids=db_dataset_ids,
    )

def _resolve_verified_dataset_graph(
    *,
    db: Session,
    dataset_id: int,
    settings: Settings,
    failure_error_code: str = "SOURCE_PROVENANCE_UNAVAILABLE",
    cache: dict[int, VerifiedDatasetGraph] | None = None,
) -> VerifiedDatasetGraph:
    if cache is not None and dataset_id in cache:
        return cache[dataset_id]

    dataset = db.get(TrafficDataset, dataset_id)
    if dataset is None:
        raise AppException(
            message=f"Traffic dataset {dataset_id} was not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="DATASET_NOT_FOUND",
        )

    prep_run = (
        db.query(PreprocessingRun)
        .filter(
            PreprocessingRun.dataset_id == dataset_id,
            PreprocessingRun.status == "completed",
        )
        .order_by(desc(PreprocessingRun.run_number), desc(PreprocessingRun.id))
        .first()
    )
    if prep_run is None or not prep_run.artifact_dir:
        raise AppException(
            message=f"Dataset {dataset_id} has no completed preprocessing run.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="DATASET_NOT_PREPROCESSED",
        )

    graph_rec = (
        db.query(TrafficGraph)
        .filter(
            TrafficGraph.dataset_id == dataset_id,
            TrafficGraph.preprocessing_run_id == prep_run.id,
            TrafficGraph.status == "completed",
        )
        .order_by(desc(TrafficGraph.graph_number), desc(TrafficGraph.id))
        .first()
    )
    if graph_rec is None or not graph_rec.artifact_dir:
        raise AppException(
            message=f"Dataset {dataset_id} preprocessing run {prep_run.id} has no completed graph.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="GRAPH_NOT_BUILT",
        )

    raw_source = verify_dataset_raw_source(
        dataset=dataset,
        settings=settings,
        failure_error_code=failure_error_code,
    )
    prep_dir = _resolve_safe_processed_dir(settings.processed_data_dir, prep_run.artifact_dir)
    graph_dir = _resolve_safe_processed_dir(settings.processed_data_dir, graph_rec.artifact_dir)
    result = VerifiedDatasetGraph(
        dataset=dataset,
        prep_run=prep_run,
        graph_rec=graph_rec,
        raw_source=raw_source,
        graph_dir=graph_dir,
        prep_dir=prep_dir,
    )
    if cache is not None:
        cache[dataset_id] = result
    return result

def _reverify_historical_sources(
    *,
    db: Session,
    ledger: ParsedHistoricalLedger,
    settings: Settings,
    ds_cache: dict[int, VerifiedDatasetGraph],
) -> None:
    for entry in ledger.entries:
        origin = entry["origin"]
        if origin not in {"db_baseline", "stage_b_adaptation"}:
            continue
        ds_id = int(entry["dataset_id"])
        err_code = (
            "BASELINE_SOURCE_VERIFICATION_FAILED"
            if origin == "db_baseline"
            else "HISTORICAL_SUPPORT_PROVENANCE_UNAVAILABLE"
        )
        ds = db.get(TrafficDataset, ds_id)
        if ds is None:
            raise AppException(
                message=f"Historical support dataset {ds_id} no longer exists in database.",
                status_code=status.HTTP_409_CONFLICT,
                error_code=err_code,
            )
        verified = verify_dataset_raw_source(
            dataset=ds,
            settings=settings,
            failure_error_code=err_code,
        )
        if verified.source_sha256 != entry["source_sha256"]:
            raise AppException(
                message=f"Historical dataset {ds_id} raw digest no longer matches ledger provenance.",
                status_code=status.HTTP_409_CONFLICT,
                error_code=err_code,
            )
        if ds_id not in ds_cache:
            try:
                _resolve_verified_dataset_graph(
                    db=db,
                    dataset_id=ds_id,
                    settings=settings,
                    failure_error_code=err_code,
                    cache=ds_cache,
                )
            except AppException as cache_exc:
                logger.debug(
                    "Deferred latest graph cache lookup for historical dataset %s: %s",
                    ds_id,
                    cache_exc.error_code,
                )

def _extract_selected_indices(
    *,
    artifacts: LoadedGraphArtifacts,
    flow_ids: list[int],
    missing_code: str,
    label_desc: str,
) -> list[int]:
    if len(set(flow_ids)) != len(flow_ids):
        raise AppException(
            message=f"Duplicate flow_id values detected in {label_desc}.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="DUPLICATE_FLOW_IDS",
        )
    trace_fids = artifacts.edge_traceability["flow_id"].astype(np.int64).tolist()
    fid_to_idx: dict[int, int] = {}
    for idx, fid in enumerate(trace_fids):
        if fid in fid_to_idx:
            raise AppException(
                message="Graph edge_traceability contains duplicate flow_id entries.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="AMBIGUOUS_FLOW_TRACEABILITY",
            )
        fid_to_idx[fid] = idx

    indices: list[int] = []
    missing: list[int] = []
    for fid in flow_ids:
        pos = fid_to_idx.get(int(fid))
        if pos is None:
            missing.append(int(fid))
        else:
            indices.append(pos)
    if missing:
        raise AppException(
            message=f"Missing {label_desc} flow_ids in graph: {missing[:10]}.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code=missing_code,
        )
    return indices

def _serialize_regression_report_dict(report: VersionRegressionReport) -> dict[str, Any]:
    return asdict(report)

def _rehydrate_class_registry(
    ver_manifest: ModelVersionManifest,
    bank: Any,
) -> tuple[RegisteredClassEntry, ...]:
    pb_meta = ver_manifest.prototype_bank
    base_entries = initialize_class_registry(bank)
    return tuple(
        RegisteredClassEntry(
            class_id=int(pb_meta.class_id_by_name.get(entry.class_name, entry.class_id)),
            class_name=entry.class_name,
            normalized_name=normalize_label(entry.class_name),
            role=entry.role,
            support_count=entry.support_count,
            prototype_index=entry.prototype_index,
            support_flow_ids=tuple(
                int(x) for x in pb_meta.support_flow_ids_by_class.get(entry.class_name, ())
            ),
        )
        for entry in base_entries
    )

def _lineage_to_response(
    lineage: ModelLineageState,
    *,
    known_classes: list[str],
    novel_classes: list[str],
    active_runtime: ModelStatusResponse | None = None,
) -> LineageSummaryResponse:
    parsed = json.loads(lineage.historical_support_ledger_json)
    hist_count = len(parsed.get("entries") or [])
    return LineageSummaryResponse(
        lineage_id=lineage.lineage_id,
        experiment_id=lineage.experiment_id,
        experiment_name=lineage.experiment_name,
        zero_day_protocol=lineage.zero_day_protocol,
        baseline_origin=lineage.baseline_origin,
        baseline_dataset_id=lineage.baseline_dataset_id,
        baseline_preprocessing_run_id=lineage.baseline_preprocessing_run_id,
        baseline_source_sha256=lineage.baseline_source_sha256,
        active_version_id=lineage.active_version_id,
        previous_version_id=lineage.previous_version_id,
        status=lineage.status,
        known_classes=known_classes,
        novel_classes=novel_classes,
        historical_support_count=hist_count,
        historical_support_ledger_sha256=lineage.historical_support_ledger_sha256,
        last_operation_id=lineage.last_operation_id,
        last_operation_type=lineage.last_operation_type,
        error_code=lineage.error_code,
        error_message=lineage.error_message,
        created_at=lineage.created_at,
        updated_at=lineage.updated_at,
        active_runtime=active_runtime,
    )

def _proposal_to_response(
    proposal: AdaptationProposal,
    *,
    active_runtime: ModelStatusResponse | None = None,
) -> AdaptationProposalResponse:
    fp_schema = ParentModelFingerprintSchema.model_validate(
        json.loads(proposal.parent_model_fingerprint_json)
    )
    failed_gates = json.loads(proposal.failed_gates_json or "[]")
    return AdaptationProposalResponse(
        proposal_uuid=proposal.proposal_uuid,
        lineage_id=proposal.lineage_id,
        status=proposal.status,
        parent_version_id=proposal.parent_version_id,
        candidate_version_id=proposal.candidate_version_id,
        promoted_version_id=proposal.promoted_version_id,
        new_class_name=proposal.new_class_name,
        normalized_class_name=proposal.normalized_class_name,
        assigned_class_id=proposal.assigned_class_id,
        support_dataset_id=proposal.support_dataset_id,
        support_preprocessing_run_id=proposal.support_preprocessing_run_id,
        support_flow_count=proposal.support_flow_count,
        evaluation_dataset_id=proposal.evaluation_dataset_id,
        evaluation_preprocessing_run_id=proposal.evaluation_preprocessing_run_id,
        evaluation_flow_count=proposal.evaluation_flow_count,
        reserved_flow_count=proposal.reserved_flow_count,
        parent_model_fingerprint_sha256=proposal.parent_model_fingerprint_sha256,
        parent_model_fingerprint=fp_schema,
        min_support_shots=proposal.min_support_shots,
        regression_passed=proposal.regression_passed,
        old_class_macro_f1_delta=proposal.old_class_macro_f1_delta,
        benign_as_attack_delta=proposal.benign_as_attack_delta,
        new_class_recall=proposal.new_class_recall,
        failed_gates=[str(x) for x in failed_gates],
        proposed_by=proposal.proposed_by,
        proposal_reason=proposal.proposal_reason,
        proposal_timestamp=proposal.proposal_timestamp,
        approval_status=proposal.approval_status,
        reviewed=proposal.reviewed,
        approved_by=proposal.approved_by,
        approval_reason=proposal.approval_reason,
        approval_timestamp=proposal.approval_timestamp,
        promoted_manifest_sha256=proposal.promoted_manifest_sha256,
        error_code=proposal.error_code,
        error_message=proposal.error_message,
        active_runtime=active_runtime,
        created_at=proposal.created_at,
        updated_at=proposal.updated_at,
    )

def _build_encoded_extracted_and_labels(
    *,
    dataset_id: int,
    prep_run_id: int,
    extracted: ExtractedEmbeddings,
    labels: EdgeLabels | None = None,
) -> tuple[ExtractedEmbeddings, EdgeLabels | None, list[int]]:
    raw_fids = [int(x) for x in extracted.flow_ids.tolist()]
    encoded_list = [encode_db_flow_identity(dataset_id, prep_run_id, fid) for fid in raw_fids]
    encoded_arr = np.asarray(encoded_list, dtype=np.int64)
    encoded_ext = ExtractedEmbeddings(
        embeddings=extracted.embeddings,
        flow_ids=encoded_arr,
        edge_traceability=extracted.edge_traceability,
        metadata=dict(extracted.metadata),
    )
    encoded_labels: EdgeLabels | None = None
    if labels is not None:
        encoded_labels = EdgeLabels(
            label_column=labels.label_column,
            raw_labels=labels.raw_labels,
            y_ids=labels.y_ids,
            labeled_mask=labels.labeled_mask,
            label_to_id=dict(labels.label_to_id),
            id_to_label=dict(labels.id_to_label),
            flow_ids=np.asarray(
                [
                    encode_db_flow_identity(dataset_id, prep_run_id, int(x))
                    for x in labels.flow_ids.tolist()
                ],
                dtype=np.int64,
            ),
        )
    return encoded_ext, encoded_labels, encoded_list

class AdaptationService:

    @staticmethod
    def _recon_factory(db: Session) -> sessionmaker[Session]:
        return sessionmaker(bind=db.get_bind(), autoflush=False, autocommit=False, expire_on_commit=False)

    def _validate_six_way_disjointness(
        self,
        *,
        s_identities: list[dict[str, Any]],
        e_identities: list[dict[str, Any]],
        r_identities: list[dict[str, Any]],
        historical: ParsedHistoricalLedger,
    ) -> None:
        s_db = {(x["dataset_id"], x["preprocessing_run_id"], x["flow_id"]) for x in s_identities}
        s_src = {(x["source_sha256"], x["flow_id"]) for x in s_identities}

        e_db = {(x["dataset_id"], x["preprocessing_run_id"], x["flow_id"]) for x in e_identities}
        e_src = {(x["source_sha256"], x["flow_id"]) for x in e_identities}

        r_db = {(x["dataset_id"], x["preprocessing_run_id"], x["flow_id"]) for x in r_identities}
        r_src = {(x["source_sha256"], x["flow_id"]) for x in r_identities}

        h_db = historical.db_run_keys
        h_src = historical.source_content_keys

        if (s_db & e_db) or (s_src & e_src):
            raise AppException(
                message="Support flows overlap with evaluation flows by run identity or raw source content.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="SUPPORT_EVALUATION_OVERLAP",
            )
        if (s_db & r_db) or (s_src & r_src):
            raise AppException(
                message="Support flows overlap with reserved query flows.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="SUPPORT_RESERVED_OVERLAP",
            )
        if (e_db & r_db) or (e_src & r_src):
            raise AppException(
                message="Evaluation flows overlap with reserved query flows.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="EVALUATION_RESERVED_OVERLAP",
            )
        if (s_db & h_db) or (s_src & h_src):
            raise AppException(
                message="Proposed support flows reuse flows already committed in historical support.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="HISTORICAL_SUPPORT_OVERLAP",
            )
        if (e_db & h_db) or (e_src & h_src):
            raise AppException(
                message="Proposed evaluation flows reuse flows committed in historical support.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="HISTORICAL_SUPPORT_OVERLAP",
            )
        if (r_db & h_db) or (r_src & h_src):
            raise AppException(
                message="Reserved query flows reuse flows committed in historical support.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="HISTORICAL_SUPPORT_OVERLAP",
            )

    def _prepare_and_evaluate_candidate(
        self,
        *,
        db: Session,
        lineage: ModelLineageState,
        historical: ParsedHistoricalLedger,
        bundle: ActiveRuntimeBundle,
        class_registry: tuple[RegisteredClassEntry, ...],
        new_class_name: str,
        support_dataset_id: int,
        support_flow_ids: list[int],
        evaluation_dataset_id: int,
        evaluation_flow_ids: list[int],
        reserved_query_flows: list[DbFlowRef],
        min_support_shots: int,
        gates: RegressionGatesInput,
        actor_id: str,
        actor_ts_iso: str,
        settings: Settings,
    ) -> tuple[
        VerifiedDatasetGraph,
        VerifiedDatasetGraph,
        list[dict[str, Any]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        Any,
        VersionRegressionReport,
    ]:
        if min_support_shots < 5:
            raise AppException(
                message="min_support_shots must be at least 5 for permanent promotion.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INSUFFICIENT_SUPPORT_SHOTS",
            )
        if len(set(support_flow_ids)) < min_support_shots:
            raise AppException(
                message=(
                    f"At least {min_support_shots} distinct support_flow_ids are required "
                    f"(received {len(set(support_flow_ids))})."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INSUFFICIENT_SUPPORT_SHOTS",
            )
        if len(set(evaluation_flow_ids)) < 1:
            raise AppException(
                message="At least one evaluation_flow_id is required.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="EMPTY_EVALUATION_SET",
            )

        ds_cache: dict[int, VerifiedDatasetGraph] = {}
        _reverify_historical_sources(
            db=db,
            ledger=historical,
            settings=settings,
            ds_cache=ds_cache,
        )

        support_ds = _resolve_verified_dataset_graph(
            db=db,
            dataset_id=support_dataset_id,
            settings=settings,
            cache=ds_cache,
        )
        eval_ds = _resolve_verified_dataset_graph(
            db=db,
            dataset_id=evaluation_dataset_id,
            settings=settings,
            cache=ds_cache,
        )

        graph_cache: dict[int, LoadedGraphArtifacts] = {}
        graph_cache[support_ds.dataset.id] = load_graph_artifacts(support_ds.graph_dir)
        if eval_ds.dataset.id not in graph_cache:
            graph_cache[eval_ds.dataset.id] = load_graph_artifacts(eval_ds.graph_dir)

        s_artifacts = graph_cache[support_ds.dataset.id]
        e_artifacts = graph_cache[eval_ds.dataset.id]

        s_indices = _extract_selected_indices(
            artifacts=s_artifacts,
            flow_ids=support_flow_ids,
            missing_code="MISSING_SUPPORT_FLOW_IDS",
            label_desc="support",
        )
        e_indices = _extract_selected_indices(
            artifacts=e_artifacts,
            flow_ids=evaluation_flow_ids,
            missing_code="MISSING_EVALUATION_FLOW_IDS",
            label_desc="evaluation",
        )

        s_identities = [
            {
                "kind": "db_run",
                "dataset_id": int(support_ds.dataset.id),
                "preprocessing_run_id": int(support_ds.prep_run.id),
                "flow_id": int(fid),
                "source_sha256": support_ds.raw_source.source_sha256,
            }
            for fid in support_flow_ids
        ]
        e_identities = [
            {
                "kind": "db_run",
                "dataset_id": int(eval_ds.dataset.id),
                "preprocessing_run_id": int(eval_ds.prep_run.id),
                "flow_id": int(fid),
                "source_sha256": eval_ds.raw_source.source_sha256,
            }
            for fid in evaluation_flow_ids
        ]

        seen_r_refs: set[tuple[int, int]] = set()
        r_identities: list[dict[str, Any]] = []
        encoded_r_ids: list[int] = []
        for ref in reserved_query_flows:
            key_ref = (int(ref.dataset_id), int(ref.flow_id))
            if key_ref in seen_r_refs:
                raise AppException(
                    message=f"Duplicate reserved query flow reference {key_ref}.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="DUPLICATE_FLOW_IDS",
                )
            seen_r_refs.add(key_ref)
            r_ds = _resolve_verified_dataset_graph(
                db=db,
                dataset_id=int(ref.dataset_id),
                settings=settings,
                cache=ds_cache,
            )
            if r_ds.dataset.id not in graph_cache:
                graph_cache[r_ds.dataset.id] = load_graph_artifacts(r_ds.graph_dir)
            r_art = graph_cache[r_ds.dataset.id]
            _extract_selected_indices(
                artifacts=r_art,
                flow_ids=[int(ref.flow_id)],
                missing_code="RESERVED_FLOW_NOT_FOUND",
                label_desc="reserved query",
            )
            r_identities.append(
                {
                    "kind": "db_run",
                    "dataset_id": int(r_ds.dataset.id),
                    "preprocessing_run_id": int(r_ds.prep_run.id),
                    "flow_id": int(ref.flow_id),
                    "source_sha256": r_ds.raw_source.source_sha256,
                }
            )
            encoded_r_ids.append(
                encode_db_flow_identity(int(r_ds.dataset.id), int(r_ds.prep_run.id), int(ref.flow_id))
            )

        self._validate_six_way_disjointness(
            s_identities=s_identities,
            e_identities=e_identities,
            r_identities=r_identities,
            historical=historical,
        )

        support_view = build_partition_graph_view(s_artifacts, s_indices)
        eval_view = build_partition_graph_view(e_artifacts, e_indices)

        support_emb = extract_partition_embeddings(
            partition_view=support_view,
            preprocessor=bundle.baseline.preprocessor,
            encoder=bundle.baseline.encoder,
            device="cpu",
            checkpoint_metadata=bundle.baseline.checkpoint_payload,
        )
        eval_emb = extract_partition_embeddings(
            partition_view=eval_view,
            preprocessor=bundle.baseline.preprocessor,
            encoder=bundle.baseline.encoder,
            device="cpu",
            checkpoint_metadata=bundle.baseline.checkpoint_payload,
        )

        labels_path = eval_ds.prep_dir / _PROCESSED_LABELS_FILENAME
        if labels_path.is_symlink():
            raise AppException(
                message="Evaluation labels artifact cannot be a symlink.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_LABELS_ARTIFACT",
            )
        eval_labels = load_edge_labels(labels_path, eval_view.edge_traceability)

        s_enc_emb, _, s_enc_ids = _build_encoded_extracted_and_labels(
            dataset_id=int(support_ds.dataset.id),
            prep_run_id=int(support_ds.prep_run.id),
            extracted=support_emb,
        )
        e_enc_emb, e_enc_labels, _ = _build_encoded_extracted_and_labels(
            dataset_id=int(eval_ds.dataset.id),
            prep_run_id=int(eval_ds.prep_run.id),
            extracted=eval_emb,
            labels=eval_labels,
        )

        adaptation_req = ClassAdaptationRequest(
            class_name=new_class_name,
            support_examples=tuple(
                ReviewedSupportExample(
                    flow_id=enc_fid,
                    reviewed=True,
                    approved_by=actor_id,
                    approval_timestamp=actor_ts_iso,
                )
                for enc_fid in s_enc_ids
            ),
            min_support_shots=min_support_shots,
            reserved_query_flow_ids=tuple(encoded_r_ids),
        )
        update_result = add_confirmed_attack_class(
            existing_bank=bundle.active_bank,
            request=adaptation_req,
            class_registry=class_registry,
            support_embeddings=s_enc_emb,
            device="cpu",
        )
        if e_enc_labels is None:
            raise AppException(
                message="Failed to encode evaluation labels.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="EVALUATION_LABELS_ERROR",
            )

        reg_report = evaluate_forgetting_and_regression(
            baseline_bank=bundle.active_bank,
            candidate_bank=update_result.updated_bank,
            new_class_name=update_result.added_class_name,
            evaluation_embeddings=e_enc_emb,
            edge_labels=e_enc_labels,
            threshold=float(bundle.baseline.threshold_calibration.threshold),
            normal_label_config=bundle.normal_label_config,
            gate_config=RegressionGateConfig(
                max_old_macro_f1_drop=gates.max_old_macro_f1_drop,
                max_benign_attack_increase=gates.max_benign_attack_increase,
                min_new_class_recall=gates.min_new_class_recall,
            ),
            support_flow_ids=s_enc_ids,
            update_result=update_result,
            class_registry=update_result.updated_registry,
        )
        return (
            support_ds,
            eval_ds,
            s_identities,
            e_identities,
            r_identities,
            update_result,
            reg_report,
        )

    def initialize_lineage(
        self,
        *,
        db: Session,
        request: LineageBootstrapRequest,
        operator_id: str | None,
        operator_token: str | None,
        settings: Settings,
        lifecycle_manager: ModelLifecycleManager,
    ) -> LineageSummaryResponse:
        actor = authenticate_operator(
            operator_id=operator_id,
            operator_token=operator_token,
            settings=settings,
        )
        safe_lineage = _validate_safe_lineage_id(request.lineage_id)
        safe_exp = _validate_safe_experiment_id(request.experiment_id)
        reason = request.reason.strip()
        if not reason:
            raise AppException(
                message="Bootstrap reason must not be empty.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_BOOTSTRAP_REASON",
            )

        with lifecycle_manager.lineage_operation_guard(safe_lineage):
            existing = (
                db.query(ModelLineageState)
                .filter(ModelLineageState.lineage_id == safe_lineage)
                .first()
            )
            store = ModelVersionStore(Path(settings.model_versions_dir).resolve())

            if existing is not None:
                if (
                    existing.status == "active"
                    and existing.active_version_id == "v0001"
                    and existing.experiment_id == safe_exp
                    and existing.baseline_dataset_id == request.baseline_dataset_id
                ):
                    bundle, _, _ = build_stage_b_runtime_bundle(
                        lineage_id=safe_lineage,
                        settings=settings,
                        expected_experiment_id=safe_exp,
                        verify_checksums=True,
                    )
                    runtime_resp: ModelStatusResponse | None = None
                    if request.activate:
                        with lifecycle_manager.hold_mutation_lock():
                            runtime_resp = lifecycle_manager.swap_active_bundle(bundle)
                    return _lineage_to_response(
                        existing,
                        known_classes=list(bundle.active_bank.known_classes),
                        novel_classes=list(bundle.active_bank.novel_classes),
                        active_runtime=runtime_resp,
                    )
                raise AppException(
                    message=f"Model lineage '{safe_lineage}' already exists with different state.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="LINEAGE_ALREADY_EXISTS",
                )

            lineage_dir = store.resolve_lineage_dir(safe_lineage)
            if lineage_dir.exists() and (
                store.list_versions(safe_lineage)
                or (lineage_dir / ACTIVE_MANIFEST_FILENAME).exists()
            ):
                raise AppException(
                    message=f"Lineage storage directory for '{safe_lineage}' already exists on disk.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="LINEAGE_ALREADY_EXISTS",
                )

            loaded = load_baseline_artifacts(
                safe_exp,
                experiments_dir=Path(settings.experiments_dir).resolve(),
                checkpoints_dir=Path(settings.checkpoints_dir).resolve(),
                verify_checksums=True,
                device="cpu",
            )
            split_prov = loaded.manifest.split_provenance or {}
            raw_support_ids = split_prov.get("support_flow_ids")
            declared_count = split_prov.get("support_flow_id_count")
            declared_sha = split_prov.get("support_flow_ids_sha256")
            if (
                not isinstance(raw_support_ids, list)
                or len(raw_support_ids) < 5
                or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in raw_support_ids)
                or len(set(raw_support_ids)) != len(raw_support_ids)
                or declared_count != len(raw_support_ids)
                or _hash_int_sequence(raw_support_ids) != declared_sha
            ):
                raise AppException(
                    message=(
                        f"Baseline experiment '{safe_exp}' lacks verified support_flow_ids split "
                        "provenance required for Stage B adaptation."
                    ),
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="BASELINE_SUPPORT_PROVENANCE_UNAVAILABLE",
                )

            source_prov = loaded.manifest.dataset_source or {}
            baseline_source_sha = source_prov.get("source_sha256")
            if not isinstance(baseline_source_sha, str) or not _SHA256_RE.fullmatch(baseline_source_sha):
                raise AppException(
                    message=f"Baseline experiment '{safe_exp}' lacks source_sha256 provenance.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="BASELINE_SUPPORT_PROVENANCE_UNAVAILABLE",
                )

            ledger_entries: list[dict[str, Any]] = []
            baseline_origin: str
            baseline_prep_id: int | None = None
            if request.baseline_dataset_id is not None:
                ds_graph = _resolve_verified_dataset_graph(
                    db=db,
                    dataset_id=request.baseline_dataset_id,
                    settings=settings,
                    failure_error_code="BASELINE_SOURCE_VERIFICATION_FAILED",
                )
                if ds_graph.raw_source.source_sha256 != baseline_source_sha:
                    raise AppException(
                        message=(
                            f"Dataset {request.baseline_dataset_id} raw SHA-256 does not match "
                            f"baseline '{safe_exp}' source_sha256."
                        ),
                        status_code=status.HTTP_409_CONFLICT,
                        error_code="BASELINE_SOURCE_VERIFICATION_FAILED",
                    )
                ds_artifacts = load_graph_artifacts(ds_graph.graph_dir)
                _extract_selected_indices(
                    artifacts=ds_artifacts,
                    flow_ids=raw_support_ids,
                    missing_code="BASELINE_SUPPORT_PROVENANCE_UNAVAILABLE",
                    label_desc="baseline support",
                )
                baseline_origin = "db_registered"
                baseline_prep_id = int(ds_graph.prep_run.id)
                for fid in raw_support_ids:
                    enc_id = encode_db_flow_identity(
                        int(ds_graph.dataset.id), baseline_prep_id, int(fid)
                    )
                    ledger_entries.append(
                        {
                            "origin": "db_baseline",
                            "experiment_id": safe_exp,
                            "dataset_id": int(ds_graph.dataset.id),
                            "preprocessing_run_id": baseline_prep_id,
                            "source_sha256": baseline_source_sha,
                            "flow_id": int(fid),
                            "encoded_id": enc_id,
                            "version_id": "v0001",
                        }
                    )
            else:
                baseline_origin = "offline_baseline"
                for fid in raw_support_ids:
                    enc_id = encode_offline_flow_identity(int(fid))
                    ledger_entries.append(
                        {
                            "origin": "offline_baseline",
                            "experiment_id": safe_exp,
                            "source_sha256": baseline_source_sha,
                            "flow_id": int(fid),
                            "encoded_id": enc_id,
                            "version_id": "v0001",
                        }
                    )

            ledger_json, ledger_sha = _serialize_ledger(ledger_entries)
            now_iso = _utc_now().isoformat()
            feat_schema = FeatureSchemaMetadata.model_validate(loaded.manifest.feature_schema)
            zd_protocol = split_prov["zero_day_protocol"]
            withheld_classes = tuple(split_prov.get("withheld_classes") or ())
            compat_spec, _ = _build_compat_spec(loaded, safe_exp)
            ckpt_path, _, _ = resolve_verified_baseline_paths(loaded)
            ckpt_sha, _ = compute_file_sha256(ckpt_path)

            class_registry = initialize_class_registry(loaded.prototype_bank)

            with lifecycle_manager.hold_mutation_lock():
                staging_id, _, _ = store.prepare_staged_candidate(
                    lineage=ModelLineageMetadata(
                        lineage_id=safe_lineage,
                        base_experiment_id=safe_exp,
                        zero_day_protocol=zd_protocol,
                        dataset_id=request.baseline_dataset_id,
                        description=reason,
                        created_at=now_iso,
                    ),
                    version=VersionMetadata(
                        version_id="v0001",
                        version_number=1,
                        parent_version_id=None,
                        adaptation_mode="initial_baseline",
                        added_class_name=None,
                        added_class_id=None,
                        created_at=now_iso,
                        created_by=actor,
                    ),
                    encoder_compatibility=EncoderCompatibilityMetadata(
                        encoder_experiment_id=safe_exp,
                        checkpoint_filename=ckpt_path.name,
                        checkpoint_sha256=ckpt_sha,
                        embedding_dim=int(loaded.model_config.embedding_dim),
                        hidden_dim=int(loaded.model_config.hidden_dim),
                        edge_hidden_dim=int(loaded.model_config.edge_hidden_dim),
                        proj_dim=int(loaded.model_config.proj_dim),
                        num_layers=int(loaded.model_config.num_layers),
                        heads=int(loaded.model_config.heads),
                        node_feature_names=tuple(feat_schema.node_feature_names),
                        edge_feature_names=tuple(feat_schema.edge_feature_names),
                        node_dim=len(feat_schema.node_feature_names),
                        edge_dim=len(feat_schema.edge_feature_names),
                        zero_day_protocol=zd_protocol,
                        withheld_attack_classes=withheld_classes,
                    ),
                    prototype_bank=loaded.prototype_bank,
                    approval=ApprovalMetadata(
                        approval_status="APPROVED",
                        reviewed=True,
                        approved_by=actor,
                        approval_timestamp=now_iso,
                        min_support_shots_enforced=5,
                        support_flow_count=len(raw_support_ids),
                        approval_note=reason,
                    ),
                    regression_evaluation=RegressionEvaluationReference(
                        evaluated=False,
                        decision="NOT_APPLICABLE",
                        passed=True,
                    ),
                    class_registry=class_registry,
                    extra_metadata={
                        "historical_support_provenance": {
                            "schema_version": "1.0",
                            "ledger_sha256": ledger_sha,
                            "entry_count": len(ledger_entries),
                            "entries": ledger_entries,
                        }
                    },
                )
                promo_res = promote_staged_candidate(
                    store=store,
                    lineage_id=safe_lineage,
                    staging_id=staging_id,
                    approval_record=PromotionApprovalRecord(
                        lineage_id=safe_lineage,
                        version_id="v0001",
                        approval_status="APPROVED",
                        reviewed=True,
                        approved_by=actor,
                        approval_timestamp=now_iso,
                        support_flow_count=len(raw_support_ids),
                        min_support_shots_enforced=5,
                        approval_note=reason,
                    ),
                    model_config=loaded.model_config,
                    checkpoint_payload=loaded.checkpoint_payload,
                    compatibility_spec=compat_spec,
                    checkpoint_path=ckpt_path,
                    expected_version_id="v0001",
                    activated_by=actor,
                    promotion_id=f"bootstrap_{uuid.uuid4().hex[:12]}",
                    min_support_shots=5,
                )
                if not promo_res.activated or promo_res.active_manifest is None:
                    store.cleanup_abandoned_staging_dirs(safe_lineage)
                    raise AppException(
                        message=promo_res.error_message or "Failed to promote initial v0001 lineage.",
                        status_code=status.HTTP_409_CONFLICT,
                        error_code=promo_res.error_code or "LINEAGE_BOOTSTRAP_FAILED",
                    )

                lineage_row = ModelLineageState(
                    lineage_id=safe_lineage,
                    experiment_id=safe_exp,
                    experiment_name=loaded.manifest.experiment_name,
                    zero_day_protocol=zd_protocol,
                    baseline_origin=baseline_origin,
                    baseline_dataset_id=request.baseline_dataset_id,
                    baseline_preprocessing_run_id=baseline_prep_id,
                    baseline_source_sha256=baseline_source_sha,
                    active_version_id="v0001",
                    previous_version_id=None,
                    status="active",
                    last_operation_id=promo_res.active_manifest.promotion_id,
                    last_operation_type="bootstrap",
                    historical_support_ledger_json=ledger_json,
                    historical_support_ledger_sha256=ledger_sha,
                )
                db.add(lineage_row)
                try:
                    db.commit()
                    db.refresh(lineage_row)
                except SQLAlchemyError as db_exc:
                    db.rollback()
                    raise AppException(
                        message=f"Failed to persist bootstrapped lineage state cleanly: {db_exc}",
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        error_code="LINEAGE_PERSISTENCE_FAILED",
                    ) from db_exc

                runtime_status: ModelStatusResponse | None = None
                if request.activate:
                    candidate_bundle, _, _ = build_stage_b_runtime_bundle(
                        lineage_id=safe_lineage,
                        settings=settings,
                        expected_experiment_id=safe_exp,
                        verify_checksums=True,
                    )
                    runtime_status = lifecycle_manager.swap_active_bundle(candidate_bundle)

                return _lineage_to_response(
                    lineage_row,
                    known_classes=list(loaded.prototype_bank.known_classes),
                    novel_classes=list(loaded.prototype_bank.novel_classes),
                    active_runtime=runtime_status,
                )

    def list_lineages(self, *, db: Session, settings: Settings) -> LineageListResponse:
        rows = (
            db.query(ModelLineageState)
            .order_by(desc(ModelLineageState.updated_at), desc(ModelLineageState.id))
            .all()
        )
        store = ModelVersionStore(Path(settings.model_versions_dir).resolve())
        items: list[LineageSummaryResponse] = []
        for row in rows:
            known: list[str] = []
            novel: list[str] = []
            try:
                _, bank = store.load_verified_version(row.lineage_id, row.active_version_id)
                known = list(bank.known_classes)
                novel = list(bank.novel_classes)
            except (AppException, OSError, ValueError):
                pass
            items.append(_lineage_to_response(row, known_classes=known, novel_classes=novel))
        return LineageListResponse(total=len(items), lineages=items)

    def get_lineage(
        self, *, db: Session, lineage_id: str, settings: Settings
    ) -> LineageSummaryResponse:
        safe_lineage = _validate_safe_lineage_id(lineage_id)
        row = (
            db.query(ModelLineageState)
            .filter(ModelLineageState.lineage_id == safe_lineage)
            .first()
        )
        if row is None:
            raise AppException(
                message=f"Model lineage '{safe_lineage}' does not exist.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="LINEAGE_NOT_FOUND",
            )
        store = ModelVersionStore(Path(settings.model_versions_dir).resolve())
        known: list[str] = []
        novel: list[str] = []
        try:
            _, bank = store.load_verified_version(row.lineage_id, row.active_version_id)
            known = list(bank.known_classes)
            novel = list(bank.novel_classes)
        except (AppException, OSError, ValueError):
            pass
        return _lineage_to_response(row, known_classes=known, novel_classes=novel)

    def propose_adaptation(
        self,
        *,
        db: Session,
        request: AdaptationProposalCreateRequest,
        operator_id: str | None,
        operator_token: str | None,
        settings: Settings,
        lifecycle_manager: ModelLifecycleManager,
    ) -> AdaptationProposalResponse:
        proposer = authenticate_operator(
            operator_id=operator_id,
            operator_token=operator_token,
            settings=settings,
        )
        safe_lineage = _validate_safe_lineage_id(request.lineage_id)
        req_fp = canonical_sha256_json(request.model_dump(mode="json", exclude={"idempotency_key"}))
        norm_idem = request.idempotency_key.strip() if request.idempotency_key else None

        if norm_idem is not None:
            existing_idem = (
                db.query(AdaptationProposal)
                .filter(AdaptationProposal.idempotency_key == norm_idem)
                .first()
            )
            if existing_idem is not None:
                if existing_idem.request_fingerprint != req_fp:
                    raise AppException(
                        message="Idempotency key already used with a different proposal payload.",
                        status_code=status.HTTP_409_CONFLICT,
                        error_code="IDEMPOTENCY_CONFLICT",
                    )
                return _proposal_to_response(existing_idem)

        reason = request.reason.strip()
        if not reason:
            raise AppException(
                message="Proposal reason must not be empty.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_PROPOSAL_REASON",
            )

        with lifecycle_manager.lineage_operation_guard(safe_lineage):
            lineage = (
                db.query(ModelLineageState)
                .filter(ModelLineageState.lineage_id == safe_lineage)
                .first()
            )
            if lineage is None:
                raise AppException(
                    message=(
                        f"Model lineage '{safe_lineage}' has not been initialized; "
                        "bootstrap v0001 via POST /models/lineages before proposing adaptations."
                    ),
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="LINEAGE_NOT_INITIALIZED",
                )
            if lineage.status != "active":
                raise AppException(
                    message=f"Lineage '{safe_lineage}' is currently in status '{lineage.status}'.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="LINEAGE_RECOVERY_REQUIRED"
                    if lineage.status == "recovery_required"
                    else "LINEAGE_BUSY",
                )

            store = ModelVersionStore(Path(settings.model_versions_dir).resolve())
            bundle, ver_manifest, active_manifest = build_stage_b_runtime_bundle(
                lineage_id=safe_lineage,
                settings=settings,
                expected_experiment_id=lineage.experiment_id,
                verify_checksums=True,
            )
            if active_manifest.active_version_id != lineage.active_version_id:
                raise AppException(
                    message="Lineage active version on disk differs from tracked SQLite state.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="LINEAGE_RECOVERY_REQUIRED",
                )

            historical = _parse_and_verify_ledger(
                ledger_json=lineage.historical_support_ledger_json,
                expected_sha256=lineage.historical_support_ledger_sha256,
                version_manifest=ver_manifest,
            )
            parent_fp = compute_parent_model_fingerprint(
                lineage_id=safe_lineage,
                store=store,
                active_manifest=active_manifest,
                version_manifest=ver_manifest,
                loaded_baseline=bundle.baseline,
                historical_support_ledger_sha256=lineage.historical_support_ledger_sha256,
            )

            now_dt = _utc_now()
            class_registry = _rehydrate_class_registry(ver_manifest, bundle.active_bank)
            (
                support_ds,
                eval_ds,
                s_identities,
                e_identities,
                r_identities,
                update_result,
                reg_report,
            ) = self._prepare_and_evaluate_candidate(
                db=db,
                lineage=lineage,
                historical=historical,
                bundle=bundle,
                class_registry=class_registry,
                new_class_name=request.new_class_name,
                support_dataset_id=request.support_dataset_id,
                support_flow_ids=request.support_flow_ids,
                evaluation_dataset_id=request.evaluation_dataset_id,
                evaluation_flow_ids=request.evaluation_flow_ids,
                reserved_query_flows=request.reserved_query_flows,
                min_support_shots=request.min_support_shots,
                gates=request.regression_gates,
                actor_id=proposer,
                actor_ts_iso=now_dt.isoformat(),
                settings=settings,
            )

            parent_fp_json = json.dumps(
                parent_fp.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
            )
            proposal = AdaptationProposal(
                proposal_uuid=f"prop_{uuid.uuid4().hex[:16]}",
                lineage_id=safe_lineage,
                idempotency_key=norm_idem,
                request_fingerprint=req_fp,
                parent_version_id=active_manifest.active_version_id,
                candidate_version_id=None,
                new_class_name=update_result.added_class_name,
                normalized_class_name=update_result.normalized_name,
                assigned_class_id=int(update_result.added_class_id),
                support_dataset_id=int(support_ds.dataset.id),
                support_graph_id=int(support_ds.graph_rec.id),
                support_preprocessing_run_id=int(support_ds.prep_run.id),
                support_source_sha256=support_ds.raw_source.source_sha256,
                evaluation_dataset_id=int(eval_ds.dataset.id),
                evaluation_graph_id=int(eval_ds.graph_rec.id),
                evaluation_preprocessing_run_id=int(eval_ds.prep_run.id),
                evaluation_source_sha256=eval_ds.raw_source.source_sha256,
                support_identities_json=json.dumps(s_identities, sort_keys=True),
                support_flow_count=len(s_identities),
                evaluation_identities_json=json.dumps(e_identities, sort_keys=True),
                evaluation_flow_count=len(e_identities),
                reserved_identities_json=json.dumps(r_identities, sort_keys=True),
                reserved_flow_count=len(r_identities),
                parent_model_fingerprint_json=parent_fp_json,
                parent_model_fingerprint_sha256=parent_fp.composite_digest,
                min_support_shots=request.min_support_shots,
                regression_gates_json=json.dumps(
                    request.regression_gates.model_dump(mode="json"), sort_keys=True
                ),
                regression_passed=bool(reg_report.passed),
                regression_report_json=json.dumps(
                    _serialize_regression_report_dict(reg_report), sort_keys=True
                ),
                old_class_macro_f1_delta=reg_report.metric_deltas.get("old_macro_f1_drop"),
                benign_as_attack_delta=reg_report.metric_deltas.get("benign_attack_increase"),
                new_class_recall=reg_report.candidate_metrics.new_class_recall,
                failed_gates_json=json.dumps(list(reg_report.failure_reasons)),
                status="pending_review",
                proposed_by=proposer,
                proposal_reason=reason,
                proposal_timestamp=now_dt,
                approval_status="PENDING",
                reviewed=False,
            )
            db.add(proposal)
            try:
                db.commit()
                db.refresh(proposal)
            except IntegrityError as int_exc:
                db.rollback()
                if norm_idem is not None:
                    concurrent = (
                        db.query(AdaptationProposal)
                        .filter(AdaptationProposal.idempotency_key == norm_idem)
                        .first()
                    )
                    if concurrent is not None:
                        if concurrent.request_fingerprint != req_fp:
                            raise AppException(
                                message="Idempotency key already used with different payload.",
                                status_code=status.HTTP_409_CONFLICT,
                                error_code="IDEMPOTENCY_CONFLICT",
                            ) from int_exc
                        return _proposal_to_response(concurrent)
                raise AppException(
                    message=f"Could not persist adaptation proposal cleanly: {int_exc}",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="PROPOSAL_CONFLICT",
                ) from int_exc
            return _proposal_to_response(proposal)

    def list_proposals(
        self, *, db: Session, lineage_id: str | None = None
    ) -> AdaptationProposalListResponse:
        query = db.query(AdaptationProposal)
        if lineage_id is not None:
            safe_lineage = _validate_safe_lineage_id(lineage_id)
            query = query.filter(AdaptationProposal.lineage_id == safe_lineage)
        rows = query.order_by(desc(AdaptationProposal.created_at), desc(AdaptationProposal.id)).all()
        return AdaptationProposalListResponse(
            total=len(rows),
            proposals=[_proposal_to_response(row) for row in rows],
        )

    def get_proposal(self, *, db: Session, proposal_uuid: str) -> AdaptationProposalResponse:
        row = (
            db.query(AdaptationProposal)
            .filter(AdaptationProposal.proposal_uuid == proposal_uuid)
            .first()
        )
        if row is None:
            raise AppException(
                message=f"Adaptation proposal '{proposal_uuid}' not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="PROPOSAL_NOT_FOUND",
            )
        return _proposal_to_response(row)

    def approve_adaptation(
        self,
        *,
        db: Session,
        proposal_uuid: str,
        request: AdaptationApprovalRequest,
        operator_id: str | None,
        operator_token: str | None,
        settings: Settings,
        lifecycle_manager: ModelLifecycleManager,
    ) -> AdaptationProposalResponse:
        approver = authenticate_operator(
            operator_id=operator_id,
            operator_token=operator_token,
            settings=settings,
        )
        reason = request.reason.strip()
        if not reason:
            raise AppException(
                message="Approval reason must not be empty.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_APPROVAL_REASON",
            )

        proposal_lookup = (
            db.query(AdaptationProposal)
            .filter(AdaptationProposal.proposal_uuid == proposal_uuid)
            .first()
        )
        if proposal_lookup is None:
            raise AppException(
                message=f"Adaptation proposal '{proposal_uuid}' not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="PROPOSAL_NOT_FOUND",
            )

        safe_lineage = _validate_safe_lineage_id(proposal_lookup.lineage_id)

        with lifecycle_manager.lineage_operation_guard(safe_lineage):
            proposal = (
                db.query(AdaptationProposal)
                .filter(AdaptationProposal.proposal_uuid == proposal_uuid)
                .first()
            )
            if proposal is None:
                raise AppException(
                    message=f"Adaptation proposal '{proposal_uuid}' not found.",
                    status_code=status.HTTP_404_NOT_FOUND,
                    error_code="PROPOSAL_NOT_FOUND",
                )

            _enforce_two_person_review(
                proposed_by=proposal.proposed_by,
                approving_operator=approver,
                settings=settings,
            )

            lineage = (
                db.query(ModelLineageState)
                .filter(ModelLineageState.lineage_id == safe_lineage)
                .first()
            )
            if lineage is None:
                raise AppException(
                    message=f"Model lineage '{safe_lineage}' does not exist.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="LINEAGE_NOT_INITIALIZED",
                )

            if proposal.status == "promoted" and proposal.promoted_version_id:
                runtime_status: ModelStatusResponse | None = None
                if request.activate:
                    bundle, _, _ = build_stage_b_runtime_bundle(
                        lineage_id=safe_lineage,
                        settings=settings,
                        expected_experiment_id=lineage.experiment_id,
                        verify_checksums=True,
                    )
                    with lifecycle_manager.hold_mutation_lock():
                        runtime_status = lifecycle_manager.swap_active_bundle(bundle)
                return _proposal_to_response(proposal, active_runtime=runtime_status)

            if proposal.status != "pending_review":
                raise AppException(
                    message=f"Proposal '{proposal_uuid}' is in state '{proposal.status}' and cannot be approved.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="INVALID_PROPOSAL_STATE",
                )
            if lineage.status != "active":
                raise AppException(
                    message=f"Lineage '{safe_lineage}' is in state '{lineage.status}'.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="LINEAGE_RECOVERY_REQUIRED"
                    if lineage.status == "recovery_required"
                    else "LINEAGE_BUSY",
                )

            store = ModelVersionStore(Path(settings.model_versions_dir).resolve())
            bundle, ver_manifest, active_manifest = build_stage_b_runtime_bundle(
                lineage_id=safe_lineage,
                settings=settings,
                expected_experiment_id=lineage.experiment_id,
                verify_checksums=True,
            )
            historical = _parse_and_verify_ledger(
                ledger_json=lineage.historical_support_ledger_json,
                expected_sha256=lineage.historical_support_ledger_sha256,
                version_manifest=ver_manifest,
            )
            current_fp = compute_parent_model_fingerprint(
                lineage_id=safe_lineage,
                store=store,
                active_manifest=active_manifest,
                version_manifest=ver_manifest,
                loaded_baseline=bundle.baseline,
                historical_support_ledger_sha256=lineage.historical_support_ledger_sha256,
            )
            if current_fp.composite_digest != proposal.parent_model_fingerprint_sha256:
                raise AppException(
                    message=(
                        f"Proposal '{proposal_uuid}' parent fingerprint is stale "
                        "(lineage active version, artifacts, or historical ledger changed since proposal)."
                    ),
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="STALE_ADAPTATION_PROPOSAL",
                )

            s_raw = json.loads(proposal.support_identities_json)
            e_raw = json.loads(proposal.evaluation_identities_json)
            r_raw = json.loads(proposal.reserved_identities_json)
            gates_cfg = RegressionGatesInput.model_validate(
                json.loads(proposal.regression_gates_json)
            )
            s_flow_ids = [int(item["flow_id"]) for item in s_raw]
            e_flow_ids = [int(item["flow_id"]) for item in e_raw]
            r_refs = [
                DbFlowRef(dataset_id=int(item["dataset_id"]), flow_id=int(item["flow_id"]))
                for item in r_raw
            ]

            approval_dt = _utc_now()
            approval_iso = approval_dt.isoformat()
            class_registry = _rehydrate_class_registry(ver_manifest, bundle.active_bank)
            (
                support_ds,
                eval_ds,
                s_identities,
                _,
                _,
                update_result,
                reg_report,
            ) = self._prepare_and_evaluate_candidate(
                db=db,
                lineage=lineage,
                historical=historical,
                bundle=bundle,
                class_registry=class_registry,
                new_class_name=proposal.new_class_name,
                support_dataset_id=proposal.support_dataset_id,
                support_flow_ids=s_flow_ids,
                evaluation_dataset_id=proposal.evaluation_dataset_id,
                evaluation_flow_ids=e_flow_ids,
                reserved_query_flows=r_refs,
                min_support_shots=proposal.min_support_shots,
                gates=gates_cfg,
                actor_id=approver,
                actor_ts_iso=approval_iso,
                settings=settings,
            )
            if (
                support_ds.raw_source.source_sha256 != proposal.support_source_sha256
                or int(support_ds.prep_run.id) != proposal.support_preprocessing_run_id
                or eval_ds.raw_source.source_sha256 != proposal.evaluation_source_sha256
                or int(eval_ds.prep_run.id) != proposal.evaluation_preprocessing_run_id
            ):
                raise AppException(
                    message="Dataset preprocessing run or raw digest changed since proposal creation.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="STALE_ADAPTATION_PROPOSAL",
                )

            if not reg_report.passed:
                proposal.regression_passed = False
                proposal.regression_report_json = json.dumps(
                    _serialize_regression_report_dict(reg_report), sort_keys=True
                )
                proposal.old_class_macro_f1_delta = reg_report.metric_deltas.get("old_macro_f1_drop")
                proposal.benign_as_attack_delta = reg_report.metric_deltas.get(
                    "benign_attack_increase"
                )
                proposal.new_class_recall = reg_report.candidate_metrics.new_class_recall
                proposal.failed_gates_json = json.dumps(list(reg_report.failure_reasons))
                db.commit()
                raise AppException(
                    message=f"Regression gates failed; promotion blocked: {'; '.join(reg_report.failure_reasons)}",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="REGRESSION_GATE_FAILED",
                )

            with lifecycle_manager.hold_mutation_lock():
                existing_versions = store.list_versions(safe_lineage)
                next_ver_num = (
                    max((parse_version_id(v) for v in existing_versions), default=0) + 1
                )
                cand_vid = f"v{next_ver_num:04d}"

                new_entries = list(historical.entries)
                for item in s_identities:
                    enc_id = encode_db_flow_identity(
                        int(item["dataset_id"]),
                        int(item["preprocessing_run_id"]),
                        int(item["flow_id"]),
                    )
                    new_entries.append(
                        {
                            "origin": "stage_b_adaptation",
                            "proposal_uuid": proposal.proposal_uuid,
                            "class_name": update_result.added_class_name,
                            "dataset_id": int(item["dataset_id"]),
                            "preprocessing_run_id": int(item["preprocessing_run_id"]),
                            "source_sha256": item["source_sha256"],
                            "flow_id": int(item["flow_id"]),
                            "encoded_id": enc_id,
                            "version_id": cand_vid,
                        }
                    )
                next_ledger_json, next_ledger_sha = _serialize_ledger(new_entries)

                promo_op_id = f"promo_{uuid.uuid4().hex[:12]}"
                proposal.status = "promoting"
                proposal.candidate_version_id = cand_vid
                proposal.approval_status = "APPROVED"
                proposal.reviewed = True
                proposal.approved_by = approver
                proposal.approval_reason = reason
                proposal.approval_timestamp = approval_dt
                lineage.status = "promoting"
                lineage.pending_target_version_id = cand_vid
                lineage.pending_operation_id = promo_op_id
                lineage.pending_operator_id = approver
                lineage.pending_reason = reason
                db.commit()

                feat_schema = FeatureSchemaMetadata.model_validate(bundle.baseline.manifest.feature_schema)
                zd_protocol = bundle.baseline.manifest.split_provenance["zero_day_protocol"]
                withheld_classes = tuple(
                    bundle.baseline.manifest.split_provenance.get("withheld_classes") or ()
                )
                ckpt_path, _, _ = resolve_verified_baseline_paths(bundle.baseline)
                ckpt_sha, _ = compute_file_sha256(ckpt_path)

                staging_id: str | None = None
                try:
                    staging_id, _, _ = store.prepare_staged_candidate(
                        lineage=ModelLineageMetadata(
                            lineage_id=safe_lineage,
                            base_experiment_id=bundle.experiment_id,
                            zero_day_protocol=zd_protocol,
                            dataset_id=lineage.baseline_dataset_id,
                            description=ver_manifest.lineage.description,
                            created_at=ver_manifest.lineage.created_at,
                        ),
                        version=VersionMetadata(
                            version_id=cand_vid,
                            version_number=next_ver_num,
                            parent_version_id=active_manifest.active_version_id,
                            adaptation_mode="incremental_prototype",
                            added_class_name=update_result.added_class_name,
                            added_class_id=int(update_result.added_class_id),
                            created_at=approval_iso,
                            created_by=approver,
                        ),
                        encoder_compatibility=EncoderCompatibilityMetadata(
                            encoder_experiment_id=bundle.experiment_id,
                            checkpoint_filename=ckpt_path.name,
                            checkpoint_sha256=ckpt_sha,
                            embedding_dim=int(bundle.baseline.model_config.embedding_dim),
                            hidden_dim=int(bundle.baseline.model_config.hidden_dim),
                            edge_hidden_dim=int(bundle.baseline.model_config.edge_hidden_dim),
                            proj_dim=int(bundle.baseline.model_config.proj_dim),
                            num_layers=int(bundle.baseline.model_config.num_layers),
                            heads=int(bundle.baseline.model_config.heads),
                            node_feature_names=tuple(feat_schema.node_feature_names),
                            edge_feature_names=tuple(feat_schema.edge_feature_names),
                            node_dim=len(feat_schema.node_feature_names),
                            edge_dim=len(feat_schema.edge_feature_names),
                            zero_day_protocol=zd_protocol,
                            withheld_attack_classes=withheld_classes,
                        ),
                        prototype_bank=update_result.updated_bank,
                        approval=ApprovalMetadata(
                            approval_status="APPROVED",
                            reviewed=True,
                            approved_by=approver,
                            approval_timestamp=approval_iso,
                            min_support_shots_enforced=proposal.min_support_shots,
                            support_flow_count=len(s_identities),
                            approval_note=reason,
                        ),
                        regression_evaluation=RegressionEvaluationReference(
                            evaluated=True,
                            decision=reg_report.decision,
                            passed=True,
                            threshold=float(reg_report.threshold),
                            evaluation_flow_count=len(reg_report.evaluation_flow_ids),
                            old_macro_f1_drop=reg_report.metric_deltas.get("old_macro_f1_drop"),
                            benign_attack_increase=reg_report.metric_deltas.get(
                                "benign_attack_increase"
                            ),
                            new_class_recall=reg_report.candidate_metrics.new_class_recall,
                            failure_reasons=reg_report.failure_reasons,
                        ),
                        regression_report_payload=reg_report,
                        class_registry=update_result.updated_registry,
                        extra_metadata={
                            "historical_support_provenance": {
                                "schema_version": "1.0",
                                "ledger_sha256": next_ledger_sha,
                                "entry_count": len(new_entries),
                                "entries": new_entries,
                            }
                        },
                    )
                    promo_res = promote_staged_candidate(
                        store=store,
                        lineage_id=safe_lineage,
                        staging_id=staging_id,
                        approval_record=PromotionApprovalRecord(
                            lineage_id=safe_lineage,
                            version_id=cand_vid,
                            approval_status="APPROVED",
                            reviewed=True,
                            approved_by=approver,
                            approval_timestamp=approval_iso,
                            support_flow_count=len(s_identities),
                            min_support_shots_enforced=proposal.min_support_shots,
                            approval_note=reason,
                        ),
                        gate_config=RegressionGateConfig(
                            max_old_macro_f1_drop=gates_cfg.max_old_macro_f1_drop,
                            max_benign_attack_increase=gates_cfg.max_benign_attack_increase,
                            min_new_class_recall=gates_cfg.min_new_class_recall,
                        ),
                        model_config=bundle.baseline.model_config,
                        checkpoint_payload=bundle.baseline.checkpoint_payload,
                        compatibility_spec=bundle.checkpoint_compatibility,
                        checkpoint_path=ckpt_path,
                        expected_version_id=cand_vid,
                        activated_by=approver,
                        promotion_id=promo_op_id,
                        min_support_shots=proposal.min_support_shots,
                    )
                except AppException as exc:
                    self._handle_promotion_failure(
                        db=db,
                        proposal=proposal,
                        lineage=lineage,
                        store=store,
                        cand_vid=cand_vid,
                        version_finalized=False,
                        error_code=exc.error_code,
                        error_message=exc.message,
                    )
                    raise

                if not promo_res.activated or promo_res.active_manifest is None:
                    self._handle_promotion_failure(
                        db=db,
                        proposal=proposal,
                        lineage=lineage,
                        store=store,
                        cand_vid=cand_vid,
                        version_finalized=promo_res.version_finalized,
                        error_code=promo_res.error_code or "PROMOTION_FAILED",
                        error_message=promo_res.error_message or "Staged candidate promotion failed.",
                    )
                    raise AppException(
                        message=promo_res.error_message or "Candidate promotion failed.",
                        status_code=status.HTTP_409_CONFLICT,
                        error_code=promo_res.error_code or "PROMOTION_FAILED",
                    )

                proposal.status = "promoted"
                proposal.promoted_version_id = cand_vid
                proposal.promoted_manifest_sha256 = promo_res.active_manifest.manifest_sha256
                proposal.regression_passed = True
                proposal.regression_report_json = json.dumps(
                    _serialize_regression_report_dict(reg_report), sort_keys=True
                )
                proposal.old_class_macro_f1_delta = reg_report.metric_deltas.get("old_macro_f1_drop")
                proposal.benign_as_attack_delta = reg_report.metric_deltas.get(
                    "benign_attack_increase"
                )
                proposal.new_class_recall = reg_report.candidate_metrics.new_class_recall
                proposal.failed_gates_json = "[]"
                proposal.error_code = None
                proposal.error_message = None

                lineage.previous_version_id = promo_res.active_manifest.previous_version_id
                lineage.active_version_id = cand_vid
                lineage.status = "active"
                lineage.pending_target_version_id = None
                lineage.pending_operation_id = None
                lineage.pending_operator_id = None
                lineage.pending_reason = None
                lineage.last_operation_id = promo_op_id
                lineage.last_operation_type = "promotion"
                lineage.historical_support_ledger_json = next_ledger_json
                lineage.historical_support_ledger_sha256 = next_ledger_sha
                lineage.error_code = None
                lineage.error_message = None

                try:
                    db.commit()
                    db.refresh(proposal)
                except SQLAlchemyError as commit_exc:
                    db.rollback()
                    reconciled = self._reconcile_promotion_commit(
                        recon_factory=self._recon_factory(db),
                        proposal_uuid=proposal.proposal_uuid,
                        lineage_id=safe_lineage,
                        cand_vid=cand_vid,
                        manifest_sha256=promo_res.active_manifest.manifest_sha256,
                    )
                    if reconciled is None:
                        raise AppException(
                            message=(
                                f"Candidate {cand_vid} finalized on disk, but SQLite promotion "
                                f"commit failed ({commit_exc}); run recovery."
                            ),
                            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            error_code="PROMOTION_DB_OUTCOME_UNCERTAIN",
                        ) from commit_exc
                    proposal = reconciled

                runtime_status: ModelStatusResponse | None = None
                if request.activate:
                    promoted_bundle, _, _ = build_stage_b_runtime_bundle(
                        lineage_id=safe_lineage,
                        settings=settings,
                        expected_experiment_id=lineage.experiment_id,
                        verify_checksums=True,
                    )
                    runtime_status = lifecycle_manager.swap_active_bundle(promoted_bundle)
                return _proposal_to_response(proposal, active_runtime=runtime_status)

    def _handle_promotion_failure(
        self,
        *,
        db: Session,
        proposal: AdaptationProposal,
        lineage: ModelLineageState,
        store: ModelVersionStore,
        cand_vid: str,
        version_finalized: bool,
        error_code: str,
        error_message: str,
    ) -> None:
        if version_finalized:
            proposal.status = "recovery_required"
            lineage.status = "recovery_required"
            lineage.error_code = error_code[:64]
            lineage.error_message = error_message[:2000]
        else:
            store.cleanup_abandoned_staging_dirs(lineage.lineage_id)
            proposal.status = "promotion_failed"
            lineage.status = "active"
            lineage.pending_target_version_id = None
            lineage.pending_operation_id = None
            lineage.pending_operator_id = None
            lineage.pending_reason = None
        proposal.error_code = error_code[:64]
        proposal.error_message = error_message[:2000]
        try:
            db.commit()
        except SQLAlchemyError:
            db.rollback()

    def _reconcile_promotion_commit(
        self,
        *,
        recon_factory: sessionmaker[Session],
        proposal_uuid: str,
        lineage_id: str,
        cand_vid: str,
        manifest_sha256: str,
    ) -> AdaptationProposal | None:
        try:
            with recon_factory() as recon_db:
                row = (
                    recon_db.query(AdaptationProposal)
                    .filter(AdaptationProposal.proposal_uuid == proposal_uuid)
                    .first()
                )
                lin = (
                    recon_db.query(ModelLineageState)
                    .filter(ModelLineageState.lineage_id == lineage_id)
                    .first()
                )
                if (
                    row is not None
                    and lin is not None
                    and row.status == "promoted"
                    and row.promoted_version_id == cand_vid
                    and row.promoted_manifest_sha256 == manifest_sha256
                    and lin.active_version_id == cand_vid
                    and lin.status == "active"
                ):
                    return row
        except SQLAlchemyError:
            return None
        return None

    def reject_adaptation(
        self,
        *,
        db: Session,
        proposal_uuid: str,
        request: AdaptationRejectionRequest,
        operator_id: str | None,
        operator_token: str | None,
        settings: Settings,
        lifecycle_manager: ModelLifecycleManager,
    ) -> AdaptationProposalResponse:
        reviewer = authenticate_operator(
            operator_id=operator_id,
            operator_token=operator_token,
            settings=settings,
        )
        reason = request.reason.strip()
        if not reason:
            raise AppException(
                message="Rejection reason must not be empty.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_REJECTION_REASON",
            )

        lookup = (
            db.query(AdaptationProposal)
            .filter(AdaptationProposal.proposal_uuid == proposal_uuid)
            .first()
        )
        if lookup is None:
            raise AppException(
                message=f"Adaptation proposal '{proposal_uuid}' not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="PROPOSAL_NOT_FOUND",
            )

        with lifecycle_manager.lineage_operation_guard(lookup.lineage_id):
            proposal = (
                db.query(AdaptationProposal)
                .filter(AdaptationProposal.proposal_uuid == proposal_uuid)
                .first()
            )
            if proposal is None:
                raise AppException(
                    message=f"Adaptation proposal '{proposal_uuid}' not found.",
                    status_code=status.HTTP_404_NOT_FOUND,
                    error_code="PROPOSAL_NOT_FOUND",
                )
            if proposal.status == "rejected":
                return _proposal_to_response(proposal)
            if proposal.status != "pending_review":
                raise AppException(
                    message=f"Proposal '{proposal_uuid}' is in state '{proposal.status}' and cannot be rejected.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="INVALID_PROPOSAL_STATE",
                )

            proposal.status = "rejected"
            proposal.approval_status = "REJECTED"
            proposal.reviewed = True
            proposal.approved_by = reviewer
            proposal.approval_reason = reason
            proposal.approval_timestamp = _utc_now()
            db.commit()
            db.refresh(proposal)
            return _proposal_to_response(proposal)

    def _switch_lineage_version(
        self,
        *,
        db: Session,
        lineage_id: str,
        operation_type: str,
        target_version_id: str | None,
        reason: str,
        operation_id: str | None,
        activate: bool,
        operator_id: str | None,
        operator_token: str | None,
        settings: Settings,
        lifecycle_manager: ModelLifecycleManager,
    ) -> LineageRecoveryResponse:
        actor = authenticate_operator(
            operator_id=operator_id,
            operator_token=operator_token,
            settings=settings,
        )
        safe_lineage = _validate_safe_lineage_id(lineage_id)
        clean_reason = reason.strip()
        if not clean_reason:
            raise AppException(
                message="Operation reason must not be empty.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="ROLLBACK_REASON_REQUIRED",
            )

        with lifecycle_manager.lineage_operation_guard(safe_lineage):
            lineage = (
                db.query(ModelLineageState)
                .filter(ModelLineageState.lineage_id == safe_lineage)
                .first()
            )
            if lineage is None:
                raise AppException(
                    message=f"Model lineage '{safe_lineage}' does not exist.",
                    status_code=status.HTTP_404_NOT_FOUND,
                    error_code="LINEAGE_NOT_FOUND",
                )

            _parse_and_verify_ledger(
                ledger_json=lineage.historical_support_ledger_json,
                expected_sha256=lineage.historical_support_ledger_sha256,
            )

            store = ModelVersionStore(Path(settings.model_versions_dir).resolve())
            loaded_base = load_baseline_artifacts(
                lineage.experiment_id,
                experiments_dir=Path(settings.experiments_dir).resolve(),
                checkpoints_dir=Path(settings.checkpoints_dir).resolve(),
                verify_checksums=True,
                device="cpu",
            )
            compat_spec, _ = _build_compat_spec(loaded_base, lineage.experiment_id)
            ckpt_path, _, _ = resolve_verified_baseline_paths(loaded_base)

            op_id = operation_id or f"{operation_type}_{uuid.uuid4().hex[:12]}"

            with lifecycle_manager.hold_mutation_lock():
                audit_report = audit_inactive_versions(
                    store=store,
                    lineage_id=safe_lineage,
                    model_config=loaded_base.model_config,
                    checkpoint_payload=loaded_base.checkpoint_payload,
                    compatibility_spec=compat_spec,
                    checkpoint_path=ckpt_path,
                    operator_identity=actor,
                    reason=clean_reason,
                    record_audit=(operation_type == "recover" and target_version_id is None),
                )
                inactive_items = [
                    InactiveVersionInspectionItem(
                        version_id=item.version_id,
                        classification=item.classification,
                        recoverable=item.recoverable,
                        integrity_valid=item.integrity_valid,
                        encoder_compatible=item.encoder_compatible,
                        parent_version_id=item.parent_version_id,
                        added_class_name=item.added_class_name,
                        error_code=item.error_code,
                        error_message=item.error_message,
                        uncertainty_reason=item.uncertainty_reason,
                    )
                    for item in audit_report.inactive_versions
                ]

                if operation_type == "recover" and target_version_id is None:
                    return LineageRecoveryResponse(
                        lineage_id=safe_lineage,
                        operation_type="recover",
                        status=lineage.status,
                        active_version_id=audit_report.active_version_id,
                        previous_version_id=lineage.previous_version_id,
                        audit_recorded=audit_report.audit_recorded,
                        idempotent_noop=True,
                        inactive_versions=inactive_items,
                        recoverable_versions=list(audit_report.recoverable_versions),
                    )

                assert target_version_id is not None
                existing_active: ActiveVersionManifest | None = None
                try:
                    existing_active = load_active_manifest(store, safe_lineage)
                except AppException:
                    existing_active = None

                if (
                    existing_active is not None
                    and existing_active.active_version_id == target_version_id
                    and lineage.active_version_id == target_version_id
                    and lineage.status == "active"
                ):
                    runtime_status: ModelStatusResponse | None = None
                    if activate:
                        bundle, _, _ = build_stage_b_runtime_bundle(
                            lineage_id=safe_lineage,
                            settings=settings,
                            expected_experiment_id=lineage.experiment_id,
                            verify_checksums=True,
                        )
                        runtime_status = lifecycle_manager.swap_active_bundle(bundle)
                    return LineageRecoveryResponse(
                        lineage_id=safe_lineage,
                        operation_type=operation_type,
                        status="active",
                        active_version_id=target_version_id,
                        previous_version_id=existing_active.previous_version_id,
                        audit_recorded=False,
                        idempotent_noop=True,
                        inactive_versions=inactive_items,
                        recoverable_versions=list(audit_report.recoverable_versions),
                        active_runtime=runtime_status,
                    )

                lineage.status = "rolling_back" if operation_type == "rollback" else "recovering"
                lineage.pending_target_version_id = target_version_id
                lineage.pending_operation_id = op_id
                lineage.pending_operator_id = actor
                lineage.pending_reason = clean_reason
                db.commit()

                now_iso = _utc_now().isoformat()
                try:
                    if operation_type == "rollback":
                        res = rollback_active_version(
                            store=store,
                            lineage_id=safe_lineage,
                            target_version_id=target_version_id,
                            authorization=RollbackAuthorizationRecord(
                                lineage_id=safe_lineage,
                                target_version_id=target_version_id,
                                approval_status="APPROVED",
                                reviewed=True,
                                approved_by=actor,
                                approval_timestamp=now_iso,
                                rollback_reason=clean_reason,
                                operation_id=op_id,
                            ),
                            model_config=loaded_base.model_config,
                            checkpoint_payload=loaded_base.checkpoint_payload,
                            compatibility_spec=compat_spec,
                            checkpoint_path=ckpt_path,
                        )
                    else:
                        res = activate_recovered_version(
                            store=store,
                            lineage_id=safe_lineage,
                            target_version_id=target_version_id,
                            authorization=RecoveryAuthorizationRecord(
                                lineage_id=safe_lineage,
                                target_version_id=target_version_id,
                                approval_status="APPROVED",
                                reviewed=True,
                                approved_by=actor,
                                approval_timestamp=now_iso,
                                recovery_reason=clean_reason,
                                operation_id=op_id,
                            ),
                            model_config=loaded_base.model_config,
                            checkpoint_payload=loaded_base.checkpoint_payload,
                            compatibility_spec=compat_spec,
                            checkpoint_path=ckpt_path,
                        )
                except AppException as val_exc:
                    lineage.status = "active" if existing_active is not None else "recovery_required"
                    lineage.pending_target_version_id = None
                    lineage.pending_operation_id = None
                    lineage.pending_operator_id = None
                    lineage.pending_reason = None
                    lineage.error_code = val_exc.error_code[:64]
                    lineage.error_message = val_exc.message[:2000]
                    db.commit()
                    raise

                if not res.restored or res.active_manifest is None:
                    lineage.status = "active" if res.active_version_id else "recovery_required"
                    if res.active_version_id:
                        lineage.active_version_id = res.active_version_id
                    lineage.pending_target_version_id = None
                    lineage.pending_operation_id = None
                    lineage.pending_operator_id = None
                    lineage.pending_reason = None
                    lineage.error_code = (res.error_code or "RESTORATION_FAILED")[:64]
                    lineage.error_message = (res.error_message or "Switch failed.")[:2000]
                    db.commit()
                    raise AppException(
                        message=res.error_message or "Lineage version switch failed.",
                        status_code=status.HTTP_409_CONFLICT,
                        error_code=res.error_code or "RESTORATION_FAILED",
                    )

                lineage.active_version_id = res.active_manifest.active_version_id
                lineage.previous_version_id = res.active_manifest.previous_version_id
                lineage.status = "active"
                lineage.pending_target_version_id = None
                lineage.pending_operation_id = None
                lineage.pending_operator_id = None
                lineage.pending_reason = None
                lineage.last_operation_id = op_id
                lineage.last_operation_type = operation_type
                lineage.error_code = None
                lineage.error_message = None

                if operation_type == "recover":
                    interrupted_prop = (
                        db.query(AdaptationProposal)
                        .filter(
                            AdaptationProposal.lineage_id == safe_lineage,
                            AdaptationProposal.candidate_version_id == target_version_id,
                            AdaptationProposal.status.in_(["promoting", "recovery_required"]),
                        )
                        .first()
                    )
                    if interrupted_prop is not None:
                        _, t_bank = store.load_verified_version(safe_lineage, target_version_id)
                        t_dir = store.resolve_version_dir(safe_lineage, target_version_id)
                        t_check = store.verify_directory_integrity(
                            t_dir,
                            expected_lineage_id=safe_lineage,
                            expected_version_id=target_version_id,
                            is_staging=False,
                        )
                        if t_check.manifest.metadata.get("historical_support_provenance"):
                            m_entries = t_check.manifest.metadata["historical_support_provenance"][
                                "entries"
                            ]
                            nxt_json, nxt_sha = _serialize_ledger(m_entries)
                            lineage.historical_support_ledger_json = nxt_json
                            lineage.historical_support_ledger_sha256 = nxt_sha
                        interrupted_prop.status = "promoted"
                        interrupted_prop.promoted_version_id = target_version_id
                        interrupted_prop.promoted_manifest_sha256 = res.active_manifest.manifest_sha256
                        interrupted_prop.error_code = None
                        interrupted_prop.error_message = None
                        _ = t_bank

                try:
                    db.commit()
                    db.refresh(lineage)
                except SQLAlchemyError as commit_exc:
                    db.rollback()
                    reconciled = self._reconcile_lineage_switch_commit(
                        recon_factory=self._recon_factory(db),
                        lineage_id=safe_lineage,
                        target_version_id=target_version_id,
                        previous_version_id=res.active_manifest.previous_version_id,
                        op_id=op_id,
                        operation_type=operation_type,
                    )
                    if reconciled is None:
                        raise AppException(
                            message=(
                                f"Disk active manifest switched to '{target_version_id}', but "
                                f"SQLite commit failed ({commit_exc}); runtime left unchanged."
                            ),
                            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            error_code="ROLLBACK_DB_OUTCOME_UNCERTAIN",
                        ) from commit_exc
                    lineage = reconciled

                active_runtime_resp: ModelStatusResponse | None = None
                if activate:
                    try:
                        bundle, _, _ = build_stage_b_runtime_bundle(
                            lineage_id=safe_lineage,
                            settings=settings,
                            expected_experiment_id=lineage.experiment_id,
                            verify_checksums=True,
                        )
                        active_runtime_resp = lifecycle_manager.swap_active_bundle(bundle)
                    except (AppException, OSError, ValueError, RuntimeError) as swap_exc:
                        lifecycle_manager.unload_if_lineage(safe_lineage)
                        raise AppException(
                            message=(
                                f"Disk and DB switched to '{target_version_id}', but runtime "
                                f"bundle activation failed: {swap_exc}"
                            ),
                            status_code=status.HTTP_409_CONFLICT,
                            error_code="LINEAGE_RUNTIME_SYNC_FAILED",
                        ) from swap_exc

                return LineageRecoveryResponse(
                    lineage_id=safe_lineage,
                    operation_type=operation_type,
                    status=lineage.status,
                    active_version_id=lineage.active_version_id,
                    previous_version_id=lineage.previous_version_id,
                    audit_recorded=res.audit_recorded,
                    idempotent_noop=False,
                    inactive_versions=inactive_items,
                    recoverable_versions=list(audit_report.recoverable_versions),
                    active_runtime=active_runtime_resp,
                )

    def _reconcile_lineage_switch_commit(
        self,
        *,
        recon_factory: sessionmaker[Session],
        lineage_id: str,
        target_version_id: str,
        previous_version_id: str | None,
        op_id: str,
        operation_type: str,
    ) -> ModelLineageState | None:
        try:
            with recon_factory() as recon_db:
                row = (
                    recon_db.query(ModelLineageState)
                    .filter(ModelLineageState.lineage_id == lineage_id)
                    .first()
                )
                if row is None:
                    return None
                if row.status == "active" and row.active_version_id == target_version_id:
                    return row
                if row.status in {"rolling_back", "recovering"} and row.pending_operation_id == op_id:
                    row.active_version_id = target_version_id
                    row.previous_version_id = previous_version_id
                    row.status = "active"
                    row.pending_target_version_id = None
                    row.pending_operation_id = None
                    row.pending_operator_id = None
                    row.pending_reason = None
                    row.last_operation_id = op_id
                    row.last_operation_type = operation_type
                    row.error_code = None
                    row.error_message = None
                    recon_db.commit()
                    recon_db.refresh(row)
                    return row
        except SQLAlchemyError:
            return None
        return None

    def rollback_lineage(
        self,
        *,
        db: Session,
        lineage_id: str,
        request: LineageRollbackRequest,
        operator_id: str | None,
        operator_token: str | None,
        settings: Settings,
        lifecycle_manager: ModelLifecycleManager,
    ) -> LineageRecoveryResponse:
        return self._switch_lineage_version(
            db=db,
            lineage_id=lineage_id,
            operation_type="rollback",
            target_version_id=request.target_version_id,
            reason=request.reason,
            operation_id=request.operation_id,
            activate=request.activate,
            operator_id=operator_id,
            operator_token=operator_token,
            settings=settings,
            lifecycle_manager=lifecycle_manager,
        )

    def recover_lineage(
        self,
        *,
        db: Session,
        lineage_id: str,
        request: LineageRecoverRequest,
        operator_id: str | None,
        operator_token: str | None,
        settings: Settings,
        lifecycle_manager: ModelLifecycleManager,
    ) -> LineageRecoveryResponse:
        return self._switch_lineage_version(
            db=db,
            lineage_id=lineage_id,
            operation_type="recover",
            target_version_id=request.target_version_id,
            reason=request.reason,
            operation_id=request.operation_id,
            activate=request.activate,
            operator_id=operator_id,
            operator_token=operator_token,
            settings=settings,
            lifecycle_manager=lifecycle_manager,
        )

def get_adaptation_service() -> AdaptationService:
    return AdaptationService()

def recover_interrupted_adaptations(*, db: Session, settings: Settings) -> int:
    store = ModelVersionStore(Path(settings.model_versions_dir).resolve())
    reconciled = 0

    in_flight_lineages = db.query(ModelLineageState).all()

    for lineage in in_flight_lineages:
        safe_lineage = lineage.lineage_id
        with LineagePromotionLock(store.resolve_lineage_dir(safe_lineage)):
            store.cleanup_abandoned_staging_dirs(safe_lineage)

            active_manifest: ActiveVersionManifest | None = None
            active_valid = False
            try:
                active_manifest = load_active_manifest(store, safe_lineage)
                if active_manifest is not None:
                    active_dir = store.resolve_version_dir(
                        safe_lineage, active_manifest.active_version_id
                    )
                    store.verify_directory_integrity(
                        active_dir,
                        expected_lineage_id=safe_lineage,
                        expected_version_id=active_manifest.active_version_id,
                        is_staging=False,
                    )
                    active_valid = True
            except AppException:
                active_manifest = None
                active_valid = False

            if not active_valid or active_manifest is None:
                if lineage.status != "recovery_required":
                    lineage.status = "recovery_required"
                    lineage.error_code = "RECOVERY_REQUIRED"
                    lineage.error_message = (
                        "active_manifest.json is missing or corrupt on startup; "
                        "invoke POST /models/lineages/{lineage_id}/recover after inspection."
                    )
                    reconciled += 1
                continue

            if lineage.status in {"rolling_back", "recovering"}:
                pending_target = lineage.pending_target_version_id
                if (
                    pending_target is not None
                    and active_manifest.active_version_id == pending_target
                ):
                    lineage.active_version_id = active_manifest.active_version_id
                    lineage.previous_version_id = active_manifest.previous_version_id
                    lineage.last_operation_id = lineage.pending_operation_id
                    lineage.last_operation_type = (
                        "rollback" if lineage.status == "rolling_back" else "recover"
                    )
                    lineage.error_code = None
                    lineage.error_message = None
                else:
                    lineage.active_version_id = active_manifest.active_version_id
                    lineage.previous_version_id = active_manifest.previous_version_id
                    lineage.error_code = None
                    lineage.error_message = None
                lineage.status = "active"
                lineage.pending_target_version_id = None
                lineage.pending_operation_id = None
                lineage.pending_operator_id = None
                lineage.pending_reason = None
                reconciled += 1
                continue

            if lineage.status == "promoting":
                cand_vid = lineage.pending_target_version_id
                proposals = (
                    db.query(AdaptationProposal)
                    .filter(
                        AdaptationProposal.lineage_id == safe_lineage,
                        AdaptationProposal.status == "promoting",
                    )
                    .all()
                )
                if cand_vid and active_manifest.active_version_id == cand_vid:
                    cand_dir = store.resolve_version_dir(safe_lineage, cand_vid)
                    cand_check = store.verify_directory_integrity(
                        cand_dir,
                        expected_lineage_id=safe_lineage,
                        expected_version_id=cand_vid,
                        is_staging=False,
                    )
                    prov_meta = cand_check.manifest.metadata.get("historical_support_provenance")
                    if isinstance(prov_meta, dict) and isinstance(prov_meta.get("entries"), list):
                        nxt_json, nxt_sha = _serialize_ledger(prov_meta["entries"])
                        lineage.historical_support_ledger_json = nxt_json
                        lineage.historical_support_ledger_sha256 = nxt_sha
                    lineage.active_version_id = cand_vid
                    lineage.previous_version_id = active_manifest.previous_version_id
                    lineage.status = "active"
                    lineage.last_operation_id = lineage.pending_operation_id
                    lineage.last_operation_type = "promotion"
                    lineage.pending_target_version_id = None
                    lineage.pending_operation_id = None
                    lineage.pending_operator_id = None
                    lineage.pending_reason = None
                    lineage.error_code = None
                    lineage.error_message = None
                    for prop in proposals:
                        if prop.candidate_version_id == cand_vid:
                            prop.status = "promoted"
                            prop.promoted_version_id = cand_vid
                            prop.promoted_manifest_sha256 = active_manifest.manifest_sha256
                            prop.error_code = None
                            prop.error_message = None
                elif cand_vid and store.resolve_version_dir(safe_lineage, cand_vid).exists():
                    cand_dir = store.resolve_version_dir(safe_lineage, cand_vid)
                    cand_intact = False
                    try:
                        store.verify_directory_integrity(
                            cand_dir,
                            expected_lineage_id=safe_lineage,
                            expected_version_id=cand_vid,
                            is_staging=False,
                        )
                        cand_intact = True
                    except AppException:
                        cand_intact = False
                    err_c = (
                        "FINALIZED_CANDIDATE_AWAITING_RECOVERY"
                        if cand_intact
                        else "INCOMPLETE_CANDIDATE_DIRECTORY"
                    )
                    err_m = (
                        f"Candidate directory '{cand_vid}' preserved on disk; run recover to audit/activate."
                    )
                    lineage.status = "recovery_required"
                    lineage.error_code = err_c
                    lineage.error_message = err_m
                    for prop in proposals:
                        prop.status = "recovery_required"
                        prop.error_code = err_c
                        prop.error_message = err_m
                else:
                    lineage.active_version_id = active_manifest.active_version_id
                    lineage.previous_version_id = active_manifest.previous_version_id
                    lineage.status = "active"
                    lineage.pending_target_version_id = None
                    lineage.pending_operation_id = None
                    lineage.pending_operator_id = None
                    lineage.pending_reason = None
                    for prop in proposals:
                        prop.status = "promotion_failed"
                        prop.error_code = "INTERRUPTED_BEFORE_PROMOTION"
                        prop.error_message = "Process interrupted before candidate promotion finalized."
                reconciled += 1

    db.flush()

    orphan_promoting = (
        db.query(AdaptationProposal)
        .filter(AdaptationProposal.status == "promoting")
        .all()
    )
    for prop in orphan_promoting:
        lineage = (
            db.query(ModelLineageState)
            .filter(ModelLineageState.lineage_id == prop.lineage_id)
            .first()
        )
        if lineage is not None and lineage.status == "active":
            if prop.candidate_version_id and prop.candidate_version_id == lineage.active_version_id:
                try:
                    cand_dir = store.resolve_version_dir(lineage.lineage_id, prop.candidate_version_id)
                    active_m = load_active_manifest(store, lineage.lineage_id)
                    if active_m is not None and active_m.active_version_id == prop.candidate_version_id:
                        store.verify_directory_integrity(
                            cand_dir,
                            expected_lineage_id=lineage.lineage_id,
                            expected_version_id=prop.candidate_version_id,
                            is_staging=False,
                        )
                        prop.status = "promoted"
                        prop.promoted_version_id = prop.candidate_version_id
                        prop.promoted_manifest_sha256 = active_m.manifest_sha256
                        prop.error_code = None
                        prop.error_message = None
                        reconciled += 1
                        continue
                except AppException as recon_exc:
                    logger.warning(
                        "Failed forward reconciliation of orphan proposal %s on %s: %s",
                        prop.proposal_uuid,
                        lineage.lineage_id,
                        recon_exc.error_code,
                    )
            prop.status = "promotion_failed"
            prop.error_code = "INTERRUPTED_BEFORE_PROMOTION"
            prop.error_message = "Proposal marked promoting without active transition."
            reconciled += 1

    if reconciled:
        db.commit()
        logger.warning("Reconciled %s interrupted adaptation/lineage state(s) at startup.", reconciled)
    return reconciled
