
from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import status
from sqlalchemy import asc, case, desc, func, or_, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.models.alert import Alert, AlertAuditEvent, DetectionRunProvenance
from app.models.detection import DetectionRun
from app.models.traffic import TrafficDataset
from app.schemas.alert import (
    AlertAuditEventSchema,
    AlertDetailResponse,
    AlertFlowSnapshotSchema,
    AlertListResponse,
    AlertModelEvidenceSchema,
    AlertRunProvenanceSchema,
    AlertSortField,
    AlertSummarySchema,
    AlertSummaryStatsResponse,
    AlertTriageUpdateRequest,
    SortOrder,
)
from app.services.adaptation_service import authenticate_operator

logger = get_logger(__name__)

ALERT_POLICY_VERSION = "1.0.0"
PRIORITY_BASIS = "model_score_margin_heuristic"
SYSTEM_ACTOR_ID = "system:detection_engine"
_SAFE_ACTOR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_PRIORITY_ORDER: tuple[str, ...] = ("CRITICAL", "HIGH", "MEDIUM", "LOW")

PREDICTIONS_FILENAME = "predictions.parquet"
SUMMARY_FILENAME = "detection_summary.json"

ALLOWED_PREDICTION_CATEGORIES: frozenset[str] = frozenset(
    {"NORMAL", "KNOWN_ATTACK", "UNKNOWN", "NOVEL_ATTACK"}
)
ALERT_TYPES: frozenset[str] = frozenset({"KNOWN_ATTACK", "NOVEL_ATTACK", "ZERO_DAY_CANDIDATE"})
TRIAGE_PRIORITIES: frozenset[str] = frozenset({"LOW", "MEDIUM", "HIGH", "CRITICAL"})
ALERT_STATUSES: frozenset[str] = frozenset(
    {"NEW", "ACKNOWLEDGED", "INVESTIGATING", "RESOLVED", "FALSE_POSITIVE"}
)
ANALYST_VERDICTS: frozenset[str] = frozenset(
    {
        "UNREVIEWED",
        "CONFIRMED_KNOWN_ATTACK",
        "CONFIRMED_ZERO_DAY",
        "BENIGN_FALSE_POSITIVE",
        "INCONCLUSIVE",
    }
)
CONFIRMED_ATTACK_VERDICTS: frozenset[str] = frozenset(
    {"CONFIRMED_KNOWN_ATTACK", "CONFIRMED_ZERO_DAY"}
)

ALLOWED_STATUS_TRANSITIONS: dict[str, frozenset[str]] = {
    "NEW": frozenset({"NEW", "ACKNOWLEDGED", "INVESTIGATING", "RESOLVED", "FALSE_POSITIVE"}),
    "ACKNOWLEDGED": frozenset({"ACKNOWLEDGED", "INVESTIGATING", "RESOLVED", "FALSE_POSITIVE"}),
    "INVESTIGATING": frozenset({"ACKNOWLEDGED", "INVESTIGATING", "RESOLVED", "FALSE_POSITIVE"}),
    "RESOLVED": frozenset({"INVESTIGATING", "RESOLVED"}),
    "FALSE_POSITIVE": frozenset({"INVESTIGATING", "FALSE_POSITIVE"}),
}

ALLOWED_VERDICTS_BY_STATUS: dict[str, frozenset[str]] = {
    "NEW": frozenset({"UNREVIEWED"}),
    "ACKNOWLEDGED": frozenset(
        {"UNREVIEWED", "CONFIRMED_KNOWN_ATTACK", "CONFIRMED_ZERO_DAY", "INCONCLUSIVE"}
    ),
    "INVESTIGATING": frozenset(
        {"UNREVIEWED", "CONFIRMED_KNOWN_ATTACK", "CONFIRMED_ZERO_DAY", "INCONCLUSIVE"}
    ),
    "RESOLVED": frozenset({"CONFIRMED_KNOWN_ATTACK", "CONFIRMED_ZERO_DAY", "INCONCLUSIVE"}),
    "FALSE_POSITIVE": frozenset({"BENIGN_FALSE_POSITIVE"}),
}

PREDICTIONS_ARROW_SCHEMA = pa.schema(
    [
        ("flow_id", pa.int64()),
        ("edge_id", pa.int64()),
        ("src_ip", pa.string()),
        ("dst_ip", pa.string()),
        ("src_port", pa.int64()),
        ("dst_port", pa.int64()),
        ("protocol", pa.string()),
        ("flow_start_ts", pa.float64()),
        ("flow_end_ts", pa.float64()),
        ("category", pa.string()),
        ("predicted_class", pa.string()),
        ("max_similarity", pa.float32()),
        ("threshold", pa.float32()),
    ]
)

AlertType = Literal["KNOWN_ATTACK", "NOVEL_ATTACK", "ZERO_DAY_CANDIDATE"]
TriagePriority = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
AlertStatus = Literal["NEW", "ACKNOWLEDGED", "INVESTIGATING", "RESOLVED", "FALSE_POSITIVE"]
AnalystVerdict = Literal[
    "UNREVIEWED",
    "CONFIRMED_KNOWN_ATTACK",
    "CONFIRMED_ZERO_DAY",
    "BENIGN_FALSE_POSITIVE",
    "INCONCLUSIVE",
]

@dataclass(frozen=True)
class ValidatedPredictionRow:

    flow_id: int
    edge_id: int
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: str
    flow_start_ts: float | None
    flow_end_ts: float | None
    category: str
    predicted_class: str | None
    max_similarity: float
    threshold: float

@dataclass(frozen=True)
class ValidatedDetectionArtifacts:

    rows: tuple[ValidatedPredictionRow, ...]
    summary_payload: dict[str, Any]
    predictions_sha256: str
    summary_sha256: str
    bundle_provenance_sha256: str | None
    checkpoint_filename: str | None
    artifact_file_hashes_json: str | None
    runtime_state_hashes_json: str | None

@dataclass(frozen=True)
class AlertCandidateSpec:

    flow_id: int
    edge_id: int
    dedup_fingerprint: str
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: str
    flow_start_ts: float | None
    flow_end_ts: float | None
    alert_type: str
    predicted_category: str
    predicted_class: str | None
    is_model_confirmed_attack: bool
    max_similarity: float
    threshold: float
    score_margin: float
    triage_priority: str
    priority_basis: str
    priority_rationale: str
    priority_tier: int

@dataclass(frozen=True)
class AlertReconciliationResult:

    run_id: int
    provenance_created: bool
    created_count: int
    existing_count: int
    suppressed_count: int
    total_alerts_for_run: int

@dataclass(frozen=True)
class ResolvedTriageTransition:

    next_status: str
    next_verdict: str
    next_confirmed_attack_label: str | None
    acknowledged_at: datetime | None
    resolved_at: datetime | None

def compute_file_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()

def _resolve_safe_artifact_dir(processed_data_dir: str | Path, relative_path: str | None) -> Path:
    if not relative_path or not isinstance(relative_path, str):
        raise AppException(
            message="Missing persisted detection artifact path.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="DETECTION_ARTIFACT_MISSING",
        )
    root = Path(processed_data_dir).resolve()
    rel = Path(relative_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise AppException(
            message="Invalid relative detection artifact path.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_ARTIFACT_PATH",
        )
    target = root / rel
    if target.is_symlink():
        raise AppException(
            message="Detection artifact directory cannot be a symbolic link.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_ARTIFACT_PATH",
        )
    resolved = target.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise AppException(
            message="Detection artifact path escapes processed_data_dir.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_ARTIFACT_PATH",
        )
    return resolved

def _require_non_bool_int(raw: object, *, field_name: str, row_idx: int, min_val: int, max_val: int | None = None) -> int:
    if raw is None or isinstance(raw, bool):
        raise AppException(
            message=f"Detection prediction row {row_idx} has missing/invalid '{field_name}'.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )
    if isinstance(raw, (float, np.floating)):
        fval = float(raw)
        if not math.isfinite(fval) or not fval.is_integer():
            raise AppException(
                message=f"Detection prediction row {row_idx} has non-integer '{field_name}': {raw!r}.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="DETECTION_ARTIFACT_CORRUPT",
            )
        val = int(fval)
    elif isinstance(raw, (int, np.integer)):
        val = int(raw)
    else:
        raise AppException(
            message=f"Detection prediction row {row_idx} has non-numeric '{field_name}': {raw!r}.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )
    if val < min_val or (max_val is not None and val > max_val):
        raise AppException(
            message=f"Detection prediction row {row_idx} has out-of-range '{field_name}': {val}.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )
    return val

def _require_non_empty_str(raw: object, *, field_name: str, row_idx: int, max_len: int) -> str:
    if not isinstance(raw, str):
        raise AppException(
            message=f"Detection prediction row {row_idx} is missing valid string '{field_name}'.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > max_len:
        raise AppException(
            message=f"Detection prediction row {row_idx} has empty or oversized '{field_name}'.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )
    return cleaned

def _require_finite_float(raw: object, *, field_name: str, row_idx: int) -> float:
    if raw is None or isinstance(raw, bool):
        raise AppException(
            message=f"Detection prediction row {row_idx} is missing '{field_name}'.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise AppException(
            message=f"Detection prediction row {row_idx} has invalid float '{field_name}': {raw!r}.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        ) from exc
    if not math.isfinite(val):
        raise AppException(
            message=f"Detection prediction row {row_idx} has non-finite '{field_name}': {val!r}.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )
    return val

def _optional_finite_float(raw: object, *, field_name: str, row_idx: int) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise AppException(
            message=f"Detection prediction row {row_idx} has invalid boolean '{field_name}'.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )
    try:
        if pd.isna(raw):
            return None
    except (TypeError, ValueError):
        pass
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise AppException(
            message=f"Detection prediction row {row_idx} has invalid timestamp '{field_name}': {raw!r}.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        ) from exc
    if not math.isfinite(val):
        raise AppException(
            message=f"Detection prediction row {row_idx} has non-finite timestamp '{field_name}': {val!r}.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )
    return val

def _is_missing_scalar(raw: object) -> bool:
    if raw is None:
        return True
    try:
        return bool(pd.isna(raw))
    except (TypeError, ValueError):
        return False

def validate_detection_artifacts_contract(
    *,
    run: DetectionRun,
    predictions_table: pa.Table,
    summary_payload: dict[str, Any],
    predictions_sha256: str,
    summary_sha256: str,
    existing_provenance: DetectionRunProvenance | None = None,
) -> ValidatedDetectionArtifacts:
    if not predictions_table.schema.equals(PREDICTIONS_ARROW_SCHEMA, check_metadata=False):
        raise AppException(
            message="predictions.parquet schema does not match PREDICTIONS_ARROW_SCHEMA.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )

    if existing_provenance is not None and (
        existing_provenance.predictions_sha256 != predictions_sha256
        or existing_provenance.summary_sha256 != summary_sha256
    ):
        raise AppException(
                message=(
                    f"Detection artifacts for run {run.id} failed SHA-256 verification against "
                    "persisted DetectionRunProvenance."
                ),
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="DETECTION_ARTIFACT_CORRUPT",
            )

    if not isinstance(summary_payload, dict):
        raise AppException(
            message="detection_summary.json must be a JSON object.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )

    if (
        summary_payload.get("run_id") != int(run.id)
        or summary_payload.get("dataset_id") != int(run.dataset_id)
        or summary_payload.get("graph_id") != int(run.graph_id)
        or summary_payload.get("preprocessing_run_id") != int(run.preprocessing_run_id)
    ):
        raise AppException(
            message=f"detection_summary.json identifiers do not match DetectionRun {run.id}.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )

    model_meta = summary_payload.get("model")
    summary_counts = summary_payload.get("summary")
    if not isinstance(model_meta, dict) or not isinstance(summary_counts, dict):
        raise AppException(
            message=f"detection_summary.json is missing required 'model' or 'summary' section for run {run.id}.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )

    if (
        model_meta.get("experiment_id") != run.experiment_id
        or model_meta.get("experiment_name") != run.experiment_name
        or (model_meta.get("lineage_id") or None) != (run.lineage_id or None)
        or (model_meta.get("model_version_id") or None) != (run.model_version_id or None)
        or model_meta.get("inference_mode") != run.inference_mode
        or model_meta.get("zero_day_protocol") != run.zero_day_protocol
    ):
        raise AppException(
            message=f"detection_summary.json model metadata disagrees with DetectionRun {run.id}.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )

    raw_prov = summary_payload.get("provenance")
    bundle_prov_sha: str | None = None
    checkpoint_filename: str | None = None
    artifact_file_hashes_json: str | None = None
    runtime_state_hashes_json: str | None = None
    if raw_prov is not None:
        if not isinstance(raw_prov, dict):
            raise AppException(
                message="detection_summary.json provenance must be an object.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="DETECTION_ARTIFACT_CORRUPT",
            )
        if (
            raw_prov.get("experiment_id") != run.experiment_id
            or raw_prov.get("experiment_name") != run.experiment_name
            or (raw_prov.get("lineage_id") or None) != (run.lineage_id or None)
            or (raw_prov.get("model_version_id") or None) != (run.model_version_id or None)
            or raw_prov.get("inference_mode") != run.inference_mode
            or raw_prov.get("zero_day_protocol") != run.zero_day_protocol
        ):
            raise AppException(
                message=f"detection_summary.json provenance disagrees with DetectionRun {run.id}.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="DETECTION_ARTIFACT_CORRUPT",
            )
        raw_sha = raw_prov.get("bundle_provenance_sha256")
        if not isinstance(raw_sha, str) or len(raw_sha) != 64:
            raise AppException(
                message="detection_summary.json contains malformed bundle_provenance_sha256.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="DETECTION_ARTIFACT_CORRUPT",
            )
        bundle_prov_sha = raw_sha
        raw_ckpt = raw_prov.get("checkpoint_filename")
        checkpoint_filename = str(raw_ckpt) if isinstance(raw_ckpt, str) and raw_ckpt else None
        if raw_prov.get("artifact_file_hashes") is not None:
            artifact_file_hashes_json = json.dumps(raw_prov["artifact_file_hashes"], sort_keys=True)
        if raw_prov.get("runtime_state_hashes") is not None:
            runtime_state_hashes_json = json.dumps(raw_prov["runtime_state_hashes"], sort_keys=True)

        if (
            existing_provenance is not None
            and existing_provenance.bundle_provenance_sha256 is not None
            and existing_provenance.bundle_provenance_sha256 != bundle_prov_sha
        ):
            raise AppException(
                message=f"bundle_provenance_sha256 mismatch against persisted DetectionRunProvenance for run {run.id}.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="DETECTION_ARTIFACT_CORRUPT",
            )

    py_cols = predictions_table.to_pydict()
    num_rows = predictions_table.num_rows
    if num_rows <= 0 or num_rows != int(run.total_flows):
        raise AppException(
            message=(
                f"predictions.parquet row count ({num_rows}) does not match DetectionRun.total_flows "
                f"({run.total_flows})."
            ),
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )

    expected_thresh_f32 = float(np.float32(run.threshold))
    seen_flow_ids: set[int] = set()
    seen_edge_ids: set[int] = set()
    validated_rows: list[ValidatedPredictionRow] = []
    counts = {"NORMAL": 0, "KNOWN_ATTACK": 0, "UNKNOWN": 0, "NOVEL_ATTACK": 0}
    class_counts: dict[str, int] = {}

    flow_ids_col = py_cols["flow_id"]
    edge_ids_col = py_cols["edge_id"]
    src_ips_col = py_cols["src_ip"]
    dst_ips_col = py_cols["dst_ip"]
    src_ports_col = py_cols["src_port"]
    dst_ports_col = py_cols["dst_port"]
    protocols_col = py_cols["protocol"]
    start_ts_col = py_cols["flow_start_ts"]
    end_ts_col = py_cols["flow_end_ts"]
    cats_col = py_cols["category"]
    classes_col = py_cols["predicted_class"]
    sims_col = py_cols["max_similarity"]
    thresh_col = py_cols["threshold"]

    for row_idx in range(num_rows):
        flow_id = _require_non_bool_int(flow_ids_col[row_idx], field_name="flow_id", row_idx=row_idx, min_val=0)
        edge_id = _require_non_bool_int(edge_ids_col[row_idx], field_name="edge_id", row_idx=row_idx, min_val=1)
        if flow_id in seen_flow_ids:
            raise AppException(
                message=f"Duplicate flow_id {flow_id} detected in predictions.parquet for run {run.id}.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="DETECTION_ARTIFACT_CORRUPT",
            )
        if edge_id in seen_edge_ids:
            raise AppException(
                message=f"Duplicate edge_id {edge_id} detected in predictions.parquet for run {run.id}.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="DETECTION_ARTIFACT_CORRUPT",
            )
        seen_flow_ids.add(flow_id)
        seen_edge_ids.add(edge_id)

        src_ip = _require_non_empty_str(src_ips_col[row_idx], field_name="src_ip", row_idx=row_idx, max_len=64)
        dst_ip = _require_non_empty_str(dst_ips_col[row_idx], field_name="dst_ip", row_idx=row_idx, max_len=64)
        src_port = _require_non_bool_int(
            src_ports_col[row_idx], field_name="src_port", row_idx=row_idx, min_val=0, max_val=65535
        )
        dst_port = _require_non_bool_int(
            dst_ports_col[row_idx], field_name="dst_port", row_idx=row_idx, min_val=0, max_val=65535
        )
        protocol = _require_non_empty_str(protocols_col[row_idx], field_name="protocol", row_idx=row_idx, max_len=16)
        flow_start_ts = _optional_finite_float(start_ts_col[row_idx], field_name="flow_start_ts", row_idx=row_idx)
        flow_end_ts = _optional_finite_float(end_ts_col[row_idx], field_name="flow_end_ts", row_idx=row_idx)

        category = _require_non_empty_str(cats_col[row_idx], field_name="category", row_idx=row_idx, max_len=32)
        if category not in ALLOWED_PREDICTION_CATEGORIES:
            raise AppException(
                message=f"Invalid prediction category '{category}' at row {row_idx}.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="DETECTION_ARTIFACT_CORRUPT",
            )
        if category == "NOVEL_ATTACK" and run.inference_mode == "stage_a":
            raise AppException(
                message=f"Stage A detection run {run.id} cannot contain NOVEL_ATTACK prediction at row {row_idx}.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="DETECTION_ARTIFACT_CORRUPT",
            )

        raw_cls = classes_col[row_idx]
        if category == "UNKNOWN":
            if not _is_missing_scalar(raw_cls):
                raise AppException(
                    message=f"UNKNOWN prediction row {row_idx} must have null predicted_class (got {raw_cls!r}).",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    error_code="DETECTION_ARTIFACT_CORRUPT",
                )
            predicted_class: str | None = None
        else:
            predicted_class = _require_non_empty_str(
                raw_cls, field_name="predicted_class", row_idx=row_idx, max_len=128
            )
            class_counts[predicted_class] = class_counts.get(predicted_class, 0) + 1

        max_similarity = _require_finite_float(sims_col[row_idx], field_name="max_similarity", row_idx=row_idx)
        threshold = _require_finite_float(thresh_col[row_idx], field_name="threshold", row_idx=row_idx)

        if abs(threshold - expected_thresh_f32) > 1e-5:
            raise AppException(
                message=(
                    f"Prediction row {row_idx} threshold {threshold} disagrees with DetectionRun threshold "
                    f"{expected_thresh_f32}."
                ),
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="DETECTION_ARTIFACT_CORRUPT",
            )

        if category == "UNKNOWN" and max_similarity > threshold + 1e-6:
            raise AppException(
                message=(
                    f"Corrupt UNKNOWN prediction at row {row_idx}: max_similarity ({max_similarity}) exceeds "
                    f"threshold ({threshold})."
                ),
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="DETECTION_ARTIFACT_CORRUPT",
            )
        if category != "UNKNOWN" and max_similarity < threshold - 1e-6:
            raise AppException(
                message=(
                    f"Corrupt '{category}' prediction at row {row_idx}: max_similarity ({max_similarity}) is "
                    f"below threshold ({threshold}) without UNKNOWN rejection."
                ),
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="DETECTION_ARTIFACT_CORRUPT",
            )

        counts[category] += 1
        validated_rows.append(
            ValidatedPredictionRow(
                flow_id=flow_id,
                edge_id=edge_id,
                src_ip=src_ip,
                dst_ip=dst_ip,
                src_port=src_port,
                dst_port=dst_port,
                protocol=protocol,
                flow_start_ts=flow_start_ts,
                flow_end_ts=flow_end_ts,
                category=category,
                predicted_class=predicted_class,
                max_similarity=max_similarity,
                threshold=threshold,
            )
        )

    if (
        counts["NORMAL"] != int(run.normal_count)
        or counts["KNOWN_ATTACK"] != int(run.known_attack_count)
        or counts["UNKNOWN"] != int(run.unknown_count)
        or counts["NOVEL_ATTACK"] != int(run.novel_attack_count)
    ):
        raise AppException(
            message=f"predictions.parquet category counts {counts} disagree with DetectionRun {run.id} metadata.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )

    if (
        summary_counts.get("total_flows") != int(run.total_flows)
        or summary_counts.get("normal_count") != counts["NORMAL"]
        or summary_counts.get("known_attack_count") != counts["KNOWN_ATTACK"]
        or summary_counts.get("unknown_count") != counts["UNKNOWN"]
        or summary_counts.get("novel_attack_count") != counts["NOVEL_ATTACK"]
    ):
        raise AppException(
            message=f"detection_summary.json summary counts disagree with predictions.parquet for run {run.id}.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )

    summary_cls_counts = summary_counts.get("class_counts")
    if summary_cls_counts is not None and summary_cls_counts != class_counts:
        raise AppException(
            message=f"detection_summary.json class_counts disagree with predictions.parquet for run {run.id}.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )
    if run.class_counts_json:
        try:
            db_cls_counts = json.loads(run.class_counts_json)
        except (TypeError, ValueError) as exc:
            raise AppException(
                message=f"DetectionRun {run.id} class_counts_json is malformed.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="DETECTION_ARTIFACT_CORRUPT",
            ) from exc
        if db_cls_counts != class_counts:
            raise AppException(
                message=f"predictions.parquet class_counts disagree with DetectionRun {run.id} metadata.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="DETECTION_ARTIFACT_CORRUPT",
            )

    return ValidatedDetectionArtifacts(
        rows=tuple(validated_rows),
        summary_payload=summary_payload,
        predictions_sha256=predictions_sha256,
        summary_sha256=summary_sha256,
        bundle_provenance_sha256=bundle_prov_sha,
        checkpoint_filename=checkpoint_filename,
        artifact_file_hashes_json=artifact_file_hashes_json,
        runtime_state_hashes_json=runtime_state_hashes_json,
    )

def load_and_validate_detection_run_artifacts(
    *,
    run: DetectionRun,
    settings: Settings,
    existing_provenance: DetectionRunProvenance | None = None,
) -> ValidatedDetectionArtifacts:
    if run.status != "completed":
        raise AppException(
            message=f"Detection run {run.id} is not completed (status='{run.status}').",
            status_code=status.HTTP_409_CONFLICT,
            error_code="DETECTION_RUN_NOT_COMPLETED",
        )

    artifact_dir = _resolve_safe_artifact_dir(settings.processed_data_dir, run.artifact_dir)
    if not artifact_dir.exists() or not artifact_dir.is_dir():
        raise AppException(
            message=f"Detection artifacts directory missing for run {run.id}.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="DETECTION_ARTIFACT_MISSING",
        )

    parquet_path = artifact_dir / PREDICTIONS_FILENAME
    summary_path = artifact_dir / SUMMARY_FILENAME
    for req_file in (parquet_path, summary_path):
        if req_file.is_symlink():
            raise AppException(
                message=f"Detection artifact '{req_file.name}' cannot be a symbolic link.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_ARTIFACT_PATH",
            )
        if not req_file.exists() or not req_file.is_file():
            raise AppException(
                message=f"Required detection artifact '{req_file.name}' is missing for run {run.id}.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="DETECTION_ARTIFACT_MISSING",
            )

    try:
        predictions_sha256 = compute_file_sha256(parquet_path)
        summary_sha256 = compute_file_sha256(summary_path)
        predictions_table = pq.read_table(parquet_path)
        summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except AppException:
        raise
    except (OSError, UnicodeDecodeError, ValueError, pa.ArrowInvalid) as exc:
        raise AppException(
            message=f"Corrupt or unreadable detection artifacts for run {run.id}: {exc}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        ) from exc

    return validate_detection_artifacts_contract(
        run=run,
        predictions_table=predictions_table,
        summary_payload=summary_payload,
        predictions_sha256=predictions_sha256,
        summary_sha256=summary_sha256,
        existing_provenance=existing_provenance,
    )

def _compute_dedup_fingerprint(
    *,
    run: DetectionRun,
    row: ValidatedPredictionRow,
) -> str:
    canonical = "|".join(
        [
            str(int(run.dataset_id)),
            str(int(run.graph_id)),
            str(run.experiment_id),
            str(run.lineage_id or ""),
            str(run.model_version_id or ""),
            str(int(row.flow_id)),
            row.category,
            row.predicted_class or "",
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

def _evaluate_prediction_row_for_alert(
    *,
    row: ValidatedPredictionRow,
    run: DetectionRun,
    settings: Settings,
) -> AlertCandidateSpec | None:
    if row.category == "NORMAL":
        return None

    score_margin = float(row.max_similarity - row.threshold)
    dedup_fp = _compute_dedup_fingerprint(run=run, row=row)

    if row.category == "NOVEL_ATTACK":
        priority = (
            "CRITICAL"
            if score_margin >= float(settings.alert_high_margin_threshold)
            else "HIGH"
        )
        rationale = (
            f"Stage B novel-class heuristic priority derived from model similarity margin "
            f"(+{score_margin:.4f} above threshold {row.threshold:.4f}); represents prototype proximity, "
            "not real-world attack impact."
        )
        return AlertCandidateSpec(
            flow_id=row.flow_id,
            edge_id=row.edge_id,
            dedup_fingerprint=dedup_fp,
            src_ip=row.src_ip,
            dst_ip=row.dst_ip,
            src_port=row.src_port,
            dst_port=row.dst_port,
            protocol=row.protocol,
            flow_start_ts=row.flow_start_ts,
            flow_end_ts=row.flow_end_ts,
            alert_type="NOVEL_ATTACK",
            predicted_category="NOVEL_ATTACK",
            predicted_class=row.predicted_class,
            is_model_confirmed_attack=True,
            max_similarity=row.max_similarity,
            threshold=row.threshold,
            score_margin=score_margin,
            triage_priority=priority,
            priority_basis=PRIORITY_BASIS,
            priority_rationale=rationale,
            priority_tier=0,
        )

    if row.category == "KNOWN_ATTACK":
        if score_margin >= float(settings.alert_high_margin_threshold):
            priority = "CRITICAL"
        elif score_margin >= float(settings.alert_medium_margin_threshold):
            priority = "HIGH"
        else:
            priority = "MEDIUM"
        rationale = (
            f"Known-attack heuristic priority derived from model similarity margin "
            f"(+{score_margin:.4f} above threshold {row.threshold:.4f}); represents prototype proximity, "
            "not real-world attack impact."
        )
        return AlertCandidateSpec(
            flow_id=row.flow_id,
            edge_id=row.edge_id,
            dedup_fingerprint=dedup_fp,
            src_ip=row.src_ip,
            dst_ip=row.dst_ip,
            src_port=row.src_port,
            dst_port=row.dst_port,
            protocol=row.protocol,
            flow_start_ts=row.flow_start_ts,
            flow_end_ts=row.flow_end_ts,
            alert_type="KNOWN_ATTACK",
            predicted_category="KNOWN_ATTACK",
            predicted_class=row.predicted_class,
            is_model_confirmed_attack=True,
            max_similarity=row.max_similarity,
            threshold=row.threshold,
            score_margin=score_margin,
            triage_priority=priority,
            priority_basis=PRIORITY_BASIS,
            priority_rationale=rationale,
            priority_tier=1,
        )

    deficit = max(0.0, float(row.threshold - row.max_similarity))
    if deficit < float(settings.unknown_alert_min_deficit):
        return None
    if deficit >= float(settings.alert_unknown_high_deficit):
        priority = "HIGH"
    elif deficit >= float(settings.alert_unknown_medium_deficit):
        priority = "MEDIUM"
    else:
        priority = "LOW"
    rationale = (
        f"Unconfirmed zero-day candidate heuristic priority derived from rejection deficit "
        f"(-{deficit:.4f} below threshold {row.threshold:.4f}); requires analyst verification and is "
        "not automatically treated as a confirmed attack."
    )
    return AlertCandidateSpec(
        flow_id=row.flow_id,
        edge_id=row.edge_id,
        dedup_fingerprint=dedup_fp,
        src_ip=row.src_ip,
        dst_ip=row.dst_ip,
        src_port=row.src_port,
        dst_port=row.dst_port,
        protocol=row.protocol,
        flow_start_ts=row.flow_start_ts,
        flow_end_ts=row.flow_end_ts,
        alert_type="ZERO_DAY_CANDIDATE",
        predicted_category="UNKNOWN",
        predicted_class=None,
        is_model_confirmed_attack=False,
        max_similarity=row.max_similarity,
        threshold=row.threshold,
        score_margin=score_margin,
        triage_priority=priority,
        priority_basis=PRIORITY_BASIS,
        priority_rationale=rationale,
        priority_tier=2,
    )

def select_alert_candidates(
    *,
    validated: ValidatedDetectionArtifacts,
    run: DetectionRun,
    settings: Settings,
) -> tuple[list[AlertCandidateSpec], int]:
    qualified: list[AlertCandidateSpec] = []
    below_deficit_count = 0

    for row in validated.rows:
        if row.category == "NORMAL":
            continue
        spec = _evaluate_prediction_row_for_alert(row=row, run=run, settings=settings)
        if spec is None:
            below_deficit_count += 1
            continue
        qualified.append(spec)

    qualified.sort(key=lambda item: (item.priority_tier, -abs(item.score_margin), item.flow_id))
    cap = int(settings.max_alerts_per_detection_run)
    selected = qualified[:cap]
    cap_suppressed = len(qualified) - len(selected)
    return selected, below_deficit_count + cap_suppressed

def validate_triage_state_transition(
    *,
    current_status: str,
    current_verdict: str,
    current_confirmed_attack_label: str | None,
    requested_status: str | None = None,
    requested_verdict: str | None = None,
    confirmed_attack_label_provided: bool = False,
    requested_confirmed_attack_label: str | None = None,
    current_acknowledged_at: datetime | None = None,
    current_resolved_at: datetime | None = None,
    now: datetime | None = None,
) -> ResolvedTriageTransition:
    event_time = now or datetime.now(UTC)

    next_status = requested_status if requested_status is not None else current_status
    next_verdict = requested_verdict if requested_verdict is not None else current_verdict
    if confirmed_attack_label_provided:
        next_label = requested_confirmed_attack_label
    else:
        next_label = current_confirmed_attack_label

    if next_label is not None:
        if not isinstance(next_label, str):
            raise AppException(
                message="confirmed_attack_label must be a string or null.",
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                error_code="INVALID_ALERT_STATE_COMBINATION",
            )
        cleaned_label = next_label.strip()
        if (
            not cleaned_label
            or len(cleaned_label) > 128
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned_label)
        ):
            raise AppException(
                message="confirmed_attack_label must be non-empty printable text (1..128 chars).",
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                error_code="INVALID_ALERT_STATE_COMBINATION",
            )
        next_label = cleaned_label

    if next_status not in ALERT_STATUSES:
        raise AppException(
            message=f"Unsupported alert status '{next_status}'.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INVALID_ALERT_STATE_COMBINATION",
        )
    if next_verdict not in ANALYST_VERDICTS:
        raise AppException(
            message=f"Unsupported analyst verdict '{next_verdict}'.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INVALID_ALERT_STATE_COMBINATION",
        )

    allowed_next = ALLOWED_STATUS_TRANSITIONS.get(current_status, frozenset())
    if next_status not in allowed_next:
        raise AppException(
            message=f"Alert status transition '{current_status}' -> '{next_status}' is not allowed.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="INVALID_ALERT_STATUS_TRANSITION",
        )

    allowed_verdicts = ALLOWED_VERDICTS_BY_STATUS[next_status]
    if next_verdict not in allowed_verdicts:
        raise AppException(
            message=(
                f"Resulting alert state (status='{next_status}', analyst_verdict='{next_verdict}') is "
                f"invalid. Allowed verdicts for '{next_status}': {sorted(allowed_verdicts)}."
            ),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INVALID_ALERT_STATE_COMBINATION",
        )

    if next_label is not None and next_verdict not in CONFIRMED_ATTACK_VERDICTS:
        raise AppException(
            message=(
                f"confirmed_attack_label='{next_label}' requires analyst_verdict to be one of "
                f"{sorted(CONFIRMED_ATTACK_VERDICTS)} (got '{next_verdict}')."
            ),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INVALID_ALERT_STATE_COMBINATION",
        )

    acknowledged_at = current_acknowledged_at
    resolved_at = current_resolved_at

    if next_status != "NEW" and acknowledged_at is None:
        acknowledged_at = event_time

    if next_status in {"RESOLVED", "FALSE_POSITIVE"}:
        if resolved_at is None or current_status not in {"RESOLVED", "FALSE_POSITIVE"}:
            resolved_at = event_time
    elif next_status == "INVESTIGATING" and current_status in {"RESOLVED", "FALSE_POSITIVE"}:
        resolved_at = None

    return ResolvedTriageTransition(
        next_status=next_status,
        next_verdict=next_verdict,
        next_confirmed_attack_label=next_label,
        acknowledged_at=acknowledged_at,
        resolved_at=resolved_at,
    )

def stage_provenance_and_alerts_in_session(
    *,
    db: Session,
    run: DetectionRun,
    validated: ValidatedDetectionArtifacts,
    settings: Settings,
    existing_provenance: DetectionRunProvenance | None = None,
    existing_flow_ids: set[int] | None = None,
) -> tuple[bool, int, int, int]:
    now = datetime.now(UTC)
    selected, suppressed_count = select_alert_candidates(
        validated=validated,
        run=run,
        settings=settings,
    )

    known_existing = existing_flow_ids if existing_flow_ids is not None else set()
    to_create = [spec for spec in selected if spec.flow_id not in known_existing]
    existing_count = len(known_existing)

    provenance_created = False
    if existing_provenance is None:
        prov_row = DetectionRunProvenance(
            detection_run_id=int(run.id),
            dataset_id=int(run.dataset_id),
            graph_id=int(run.graph_id),
            preprocessing_run_id=int(run.preprocessing_run_id),
            experiment_id=run.experiment_id,
            experiment_name=run.experiment_name,
            lineage_id=run.lineage_id,
            model_version_id=run.model_version_id,
            inference_mode=run.inference_mode,
            zero_day_protocol=run.zero_day_protocol,
            threshold=float(run.threshold),
            bundle_provenance_sha256=validated.bundle_provenance_sha256,
            checkpoint_filename=validated.checkpoint_filename,
            artifact_file_hashes_json=validated.artifact_file_hashes_json,
            runtime_state_hashes_json=validated.runtime_state_hashes_json,
            predictions_sha256=validated.predictions_sha256,
            summary_sha256=validated.summary_sha256,
            alerts_generated_count=len(selected),
            alerts_suppressed_count=suppressed_count,
            alert_policy_version=ALERT_POLICY_VERSION,
            created_at=now,
        )
        db.add(prov_row)
        provenance_created = True

    new_alerts: list[Alert] = []
    for spec in to_create:
        new_alerts.append(
            Alert(
                alert_uid=str(uuid.uuid4()),
                detection_run_id=int(run.id),
                dataset_id=int(run.dataset_id),
                graph_id=int(run.graph_id),
                preprocessing_run_id=int(run.preprocessing_run_id),
                flow_id=spec.flow_id,
                edge_id=spec.edge_id,
                dedup_fingerprint=spec.dedup_fingerprint,
                src_ip=spec.src_ip,
                dst_ip=spec.dst_ip,
                src_port=spec.src_port,
                dst_port=spec.dst_port,
                protocol=spec.protocol,
                flow_start_ts=spec.flow_start_ts,
                flow_end_ts=spec.flow_end_ts,
                alert_type=spec.alert_type,
                predicted_category=spec.predicted_category,
                predicted_class=spec.predicted_class,
                is_model_confirmed_attack=spec.is_model_confirmed_attack,
                max_similarity=spec.max_similarity,
                threshold=spec.threshold,
                score_margin=spec.score_margin,
                triage_priority=spec.triage_priority,
                priority_basis=spec.priority_basis,
                priority_rationale=spec.priority_rationale,
                experiment_id=run.experiment_id,
                lineage_id=run.lineage_id,
                model_version_id=run.model_version_id,
                inference_mode=run.inference_mode,
                bundle_provenance_sha256=validated.bundle_provenance_sha256,
                status="NEW",
                analyst_verdict="UNREVIEWED",
                confirmed_attack_label=None,
                analyst_notes=None,
                assigned_to=None,
                last_updated_by=None,
                created_at=now,
                updated_at=now,
                acknowledged_at=None,
                resolved_at=None,
            )
        )

    if new_alerts:
        db.add_all(new_alerts)
        db.flush()
        audit_events = [
            AlertAuditEvent(
                alert_id=int(alert_row.id),
                event_type="CREATED",
                old_status=None,
                new_status="NEW",
                old_verdict=None,
                new_verdict="UNREVIEWED",
                old_confirmed_label=None,
                new_confirmed_label=None,
                note=alert_row.priority_rationale,
                actor_id=SYSTEM_ACTOR_ID,
                created_at=now,
            )
            for alert_row in new_alerts
        ]
        db.add_all(audit_events)
    elif provenance_created:
        db.flush()

    return provenance_created, len(new_alerts), existing_count, suppressed_count

class AlertService:

    def reconcile_detection_run_alerts(
        self,
        *,
        run_id: int,
        db: Session,
        settings: Settings,
        commit: bool = True,
    ) -> AlertReconciliationResult:
        run = db.query(DetectionRun).filter(DetectionRun.id == run_id).first()
        if run is None:
            raise AppException(
                message=f"Detection run {run_id} not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="DETECTION_RUN_NOT_FOUND",
            )
        if run.status != "completed":
            raise AppException(
                message=f"Detection run {run_id} is not completed (status='{run.status}').",
                status_code=status.HTTP_409_CONFLICT,
                error_code="DETECTION_RUN_NOT_COMPLETED",
            )

        existing_prov = (
            db.query(DetectionRunProvenance)
            .filter(DetectionRunProvenance.detection_run_id == run_id)
            .first()
        )
        validated = load_and_validate_detection_run_artifacts(
            run=run,
            settings=settings,
            existing_provenance=existing_prov,
        )
        existing_flow_ids = {
            int(fid)
            for (fid,) in db.query(Alert.flow_id).filter(Alert.detection_run_id == run_id).all()
        }

        try:
            prov_created, created_count, existing_count, suppressed_count = (
                stage_provenance_and_alerts_in_session(
                    db=db,
                    run=run,
                    validated=validated,
                    settings=settings,
                    existing_provenance=existing_prov,
                    existing_flow_ids=existing_flow_ids,
                )
            )
            if commit and (prov_created or created_count > 0):
                db.commit()
        except IntegrityError as exc:
            db.rollback()
            db.expire_all()
            current_prov = (
                db.query(DetectionRunProvenance)
                .filter(DetectionRunProvenance.detection_run_id == run_id)
                .first()
            )
            if current_prov is None:
                raise AppException(
                    message=f"Concurrent alert reconciliation conflict for run {run_id}: {exc}",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="DETECTION_CONFLICT",
                ) from exc
            if (
                current_prov.predictions_sha256 != validated.predictions_sha256
                or current_prov.summary_sha256 != validated.summary_sha256
            ):
                raise AppException(
                    message=f"Conflicting artifact digests detected during reconciliation for run {run_id}.",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    error_code="DETECTION_ARTIFACT_CORRUPT",
                ) from exc
            total_now = int(db.query(Alert).filter(Alert.detection_run_id == run_id).count())
            _, suppressed_now = select_alert_candidates(
                validated=validated,
                run=run,
                settings=settings,
            )
            return AlertReconciliationResult(
                run_id=int(run.id),
                provenance_created=False,
                created_count=0,
                existing_count=total_now,
                suppressed_count=suppressed_now,
                total_alerts_for_run=total_now,
            )

        total_alerts = int(db.query(Alert).filter(Alert.detection_run_id == run_id).count())
        return AlertReconciliationResult(
            run_id=int(run.id),
            provenance_created=prov_created,
            created_count=created_count,
            existing_count=existing_count,
            suppressed_count=suppressed_count,
            total_alerts_for_run=total_alerts,
        )

    def list_alerts(
        self,
        *,
        db: Session,
        status_filter: str | None = None,
        triage_priority: str | None = None,
        alert_type: str | None = None,
        predicted_category: str | None = None,
        is_model_confirmed_attack: bool | None = None,
        analyst_verdict: str | None = None,
        detection_run_id: int | None = None,
        dataset_id: int | None = None,
        experiment_id: str | None = None,
        model_version_id: str | None = None,
        predicted_class: str | None = None,
        ip_query: str | None = None,
        sort_by: AlertSortField = "created_at",
        sort_order: SortOrder = "desc",
        offset: int = 0,
        limit: int = 50,
    ) -> AlertListResponse:
        query = db.query(Alert)
        if status_filter is not None:
            query = query.filter(Alert.status == status_filter)
        if triage_priority is not None:
            query = query.filter(Alert.triage_priority == triage_priority)
        if alert_type is not None:
            query = query.filter(Alert.alert_type == alert_type)
        if predicted_category is not None:
            query = query.filter(Alert.predicted_category == predicted_category)
        if is_model_confirmed_attack is not None:
            query = query.filter(Alert.is_model_confirmed_attack.is_(is_model_confirmed_attack))
        if analyst_verdict is not None:
            query = query.filter(Alert.analyst_verdict == analyst_verdict)
        if detection_run_id is not None:
            query = query.filter(Alert.detection_run_id == detection_run_id)
        if dataset_id is not None:
            query = query.filter(Alert.dataset_id == dataset_id)
        if experiment_id is not None:
            query = query.filter(Alert.experiment_id == experiment_id)
        if model_version_id is not None:
            query = query.filter(Alert.model_version_id == model_version_id)
        if predicted_class is not None:
            query = query.filter(Alert.predicted_class == predicted_class)
        if ip_query is not None:
            cleaned_ip = ip_query.strip()
            if cleaned_ip:
                escaped = cleaned_ip.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                like_pat = f"%{escaped}%"
                query = query.filter(
                    or_(
                        Alert.src_ip.ilike(like_pat, escape="\\"),
                        Alert.dst_ip.ilike(like_pat, escape="\\"),
                    )
                )

        total = int(query.count())

        priority_rank_expr = case(
            (Alert.triage_priority == "CRITICAL", 4),
            (Alert.triage_priority == "HIGH", 3),
            (Alert.triage_priority == "MEDIUM", 2),
            (Alert.triage_priority == "LOW", 1),
            else_=0,
        )
        sort_column_map = {
            "created_at": Alert.created_at,
            "updated_at": Alert.updated_at,
            "score_margin": Alert.score_margin,
            "triage_priority": priority_rank_expr,
        }
        primary_col = sort_column_map[sort_by]
        order_fn = desc if sort_order == "desc" else asc
        rows = (
            query.order_by(order_fn(primary_col), order_fn(Alert.id))
            .offset(offset)
            .limit(limit)
            .all()
        )
        return AlertListResponse(
            total=total,
            offset=offset,
            limit=limit,
            has_more=(offset + len(rows)) < total,
            alerts=[_alert_to_summary_schema(row) for row in rows],
        )

    def get_alert_summary(
        self,
        *,
        db: Session,
        detection_run_id: int | None = None,
        dataset_id: int | None = None,
    ) -> AlertSummaryStatsResponse:
        base_filter: list[Any] = []
        if detection_run_id is not None:
            base_filter.append(Alert.detection_run_id == detection_run_id)
        if dataset_id is not None:
            base_filter.append(Alert.dataset_id == dataset_id)

        def _grouped_counts(col: Any, keys: tuple[str, ...]) -> dict[str, int]:
            counts: dict[str, int] = {k: 0 for k in keys}
            q = db.query(col, func.count(Alert.id))
            if base_filter:
                q = q.filter(*base_filter)
            for key_val, cnt in q.group_by(col).all():
                key_str = str(key_val)
                counts[key_str] = int(cnt)
            return counts

        by_status = _grouped_counts(
            Alert.status,
            ("NEW", "ACKNOWLEDGED", "INVESTIGATING", "RESOLVED", "FALSE_POSITIVE"),
        )
        by_priority = _grouped_counts(Alert.triage_priority, _PRIORITY_ORDER)
        by_type = _grouped_counts(
            Alert.alert_type,
            ("KNOWN_ATTACK", "NOVEL_ATTACK", "ZERO_DAY_CANDIDATE"),
        )
        by_category = _grouped_counts(
            Alert.predicted_category,
            ("KNOWN_ATTACK", "NOVEL_ATTACK", "UNKNOWN"),
        )
        by_verdict = _grouped_counts(
            Alert.analyst_verdict,
            (
                "UNREVIEWED",
                "CONFIRMED_KNOWN_ATTACK",
                "CONFIRMED_ZERO_DAY",
                "BENIGN_FALSE_POSITIVE",
                "INCONCLUSIVE",
            ),
        )

        total_alerts = sum(by_status.values())
        confirmed_q = db.query(func.count(Alert.id)).filter(Alert.is_model_confirmed_attack.is_(True))
        candidate_q = db.query(func.count(Alert.id)).filter(Alert.is_model_confirmed_attack.is_(False))
        if base_filter:
            confirmed_q = confirmed_q.filter(*base_filter)
            candidate_q = candidate_q.filter(*base_filter)

        return AlertSummaryStatsResponse(
            detection_run_id=detection_run_id,
            dataset_id=dataset_id,
            total_alerts=total_alerts,
            by_status=by_status,
            by_triage_priority=by_priority,
            by_alert_type=by_type,
            by_predicted_category=by_category,
            by_analyst_verdict=by_verdict,
            model_confirmed_attack_count=int(confirmed_q.scalar() or 0),
            zero_day_candidate_count=int(candidate_q.scalar() or 0),
            priority_basis=PRIORITY_BASIS,
        )

    def get_alert_detail(
        self,
        *,
        alert_id: int,
        db: Session,
    ) -> AlertDetailResponse:
        alert = db.query(Alert).filter(Alert.id == alert_id).first()
        if alert is None:
            raise AppException(
                message=f"Alert {alert_id} not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="ALERT_NOT_FOUND",
            )
        return _build_alert_detail_response(alert=alert, db=db)

    def update_alert_triage(
        self,
        *,
        alert_id: int,
        request: AlertTriageUpdateRequest,
        operator_id: str | None,
        operator_token: str | None,
        settings: Settings,
        db: Session,
    ) -> AlertDetailResponse:
        actor_id = authenticate_operator(
            operator_id=operator_id,
            operator_token=operator_token,
            settings=settings,
        )

        editable_fields = request.model_fields_set - {"expected_updated_at"}
        if not editable_fields:
            raise AppException(
                message="At least one triage field (status, analyst_verdict, confirmed_attack_label, analyst_notes, assigned_to) must be provided.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_ALERT_UPDATE",
            )

        alert = db.query(Alert).filter(Alert.id == alert_id).first()
        if alert is None:
            raise AppException(
                message=f"Alert {alert_id} not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="ALERT_NOT_FOUND",
            )

        cur_status = str(alert.status)
        cur_verdict = str(alert.analyst_verdict)
        cur_label = alert.confirmed_attack_label
        cur_notes = alert.analyst_notes
        cur_assigned = alert.assigned_to
        raw_updated_at = alert.updated_at

        if request.expected_updated_at is not None and (
            _as_utc(request.expected_updated_at) != _as_utc(raw_updated_at)
        ):
            raise AppException(
                message=f"Alert {alert_id} was modified concurrently; refresh alert details before retrying.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="CONCURRENT_ALERT_MODIFICATION",
            )

        if "analyst_notes" in request.model_fields_set:
            next_notes = _validate_optional_notes(request.analyst_notes)
        else:
            next_notes = cur_notes

        if "assigned_to" in request.model_fields_set:
            next_assigned = _validate_optional_assignee(request.assigned_to)
        else:
            next_assigned = cur_assigned

        now = datetime.now(UTC)
        cur_updated_utc = _as_utc(raw_updated_at)
        next_updated_at = now if now > cur_updated_utc else (cur_updated_utc + timedelta(microseconds=1))

        transition = validate_triage_state_transition(
            current_status=cur_status,
            current_verdict=cur_verdict,
            current_confirmed_attack_label=cur_label,
            requested_status=request.status,
            requested_verdict=request.analyst_verdict,
            confirmed_attack_label_provided=("confirmed_attack_label" in request.model_fields_set),
            requested_confirmed_attack_label=request.confirmed_attack_label,
            current_acknowledged_at=alert.acknowledged_at,
            current_resolved_at=alert.resolved_at,
            now=next_updated_at,
        )

        label_pred = (
            Alert.confirmed_attack_label.is_(None)
            if cur_label is None
            else (Alert.confirmed_attack_label == cur_label)
        )
        upd_stmt = (
            update(Alert)
            .where(
                Alert.id == int(alert.id),
                Alert.status == cur_status,
                Alert.analyst_verdict == cur_verdict,
                label_pred,
                Alert.updated_at == raw_updated_at,
            )
            .values(
                status=transition.next_status,
                analyst_verdict=transition.next_verdict,
                confirmed_attack_label=transition.next_confirmed_attack_label,
                analyst_notes=next_notes,
                assigned_to=next_assigned,
                last_updated_by=actor_id,
                acknowledged_at=transition.acknowledged_at,
                resolved_at=transition.resolved_at,
                updated_at=next_updated_at,
            )
        )
        cas_res = db.execute(upd_stmt)
        if int(cas_res.rowcount or 0) != 1:
            db.rollback()
            raise AppException(
                message=f"Alert {alert_id} was modified concurrently; refresh alert details before retrying.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="CONCURRENT_ALERT_MODIFICATION",
            )

        if transition.next_status != cur_status:
            event_type = "STATUS_CHANGED"
        elif (
            transition.next_verdict != cur_verdict
            or transition.next_confirmed_attack_label != cur_label
        ):
            event_type = "VERDICT_UPDATED"
        elif next_assigned != cur_assigned and next_notes == cur_notes:
            event_type = "ASSIGNED"
        else:
            event_type = "NOTE_UPDATED"

        if "analyst_notes" in request.model_fields_set:
            audit_note = next_notes if next_notes is not None else "Cleared analyst notes"
        elif next_assigned != cur_assigned:
            audit_note = f"Assigned to '{next_assigned}'" if next_assigned else "Cleared assignee"
        else:
            audit_note = None

        db.add(
            AlertAuditEvent(
                alert_id=int(alert.id),
                event_type=event_type,
                old_status=cur_status,
                new_status=transition.next_status,
                old_verdict=cur_verdict,
                new_verdict=transition.next_verdict,
                old_confirmed_label=cur_label,
                new_confirmed_label=transition.next_confirmed_attack_label,
                note=audit_note,
                actor_id=actor_id,
                created_at=next_updated_at,
            )
        )
        db.commit()

        db.expire_all()
        updated = db.query(Alert).filter(Alert.id == alert_id).one()
        return _build_alert_detail_response(alert=updated, db=db)

def _as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)

def _validate_optional_notes(raw_notes: str | None) -> str | None:
    if raw_notes is None:
        return None
    if not isinstance(raw_notes, str):
        raise AppException(
            message="analyst_notes must be a string or null.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INVALID_ALERT_STATE_COMBINATION",
        )
    if any((ord(ch) < 32 and ch not in ("\t", "\n", "\r")) or ord(ch) == 127 for ch in raw_notes):
        raise AppException(
            message="analyst_notes contains invalid control characters.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INVALID_ALERT_STATE_COMBINATION",
        )
    cleaned = raw_notes.strip()
    if len(cleaned) > 2000:
        raise AppException(
            message="analyst_notes exceeds 2000 character limit.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INVALID_ALERT_STATE_COMBINATION",
        )
    return cleaned or None

def _validate_optional_assignee(raw_assignee: str | None) -> str | None:
    if raw_assignee is None:
        return None
    if not isinstance(raw_assignee, str):
        raise AppException(
            message="assigned_to must be a string or null.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INVALID_ALERT_STATE_COMBINATION",
        )
    cleaned = raw_assignee.strip()
    if cleaned != raw_assignee or not cleaned or "@" in cleaned or _SAFE_ACTOR_RE.fullmatch(cleaned) is None:
        raise AppException(
            message="assigned_to must be a safe alphanumeric/._- identifier without '@' or whitespace.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INVALID_ALERT_STATE_COMBINATION",
        )
    return cleaned

def _alert_to_summary_schema(alert: Alert) -> AlertSummarySchema:
    alert_type_val: Any = alert.alert_type
    category_val: Any = alert.predicted_category
    priority_val: Any = alert.triage_priority
    mode_val: Any = alert.inference_mode if alert.inference_mode in ("stage_a", "stage_b") else "stage_a"
    status_val: Any = alert.status
    verdict_val: Any = alert.analyst_verdict

    return AlertSummarySchema(
        id=int(alert.id),
        alert_uid=str(alert.alert_uid),
        detection_run_id=int(alert.detection_run_id),
        dataset_id=int(alert.dataset_id),
        graph_id=int(alert.graph_id),
        preprocessing_run_id=int(alert.preprocessing_run_id),
        alert_type=alert_type_val,
        dedup_fingerprint=str(alert.dedup_fingerprint),
        flow=AlertFlowSnapshotSchema(
            flow_id=int(alert.flow_id),
            edge_id=int(alert.edge_id),
            src_ip=str(alert.src_ip),
            dst_ip=str(alert.dst_ip),
            src_port=int(alert.src_port),
            dst_port=int(alert.dst_port),
            protocol=str(alert.protocol),
            flow_start_ts=float(alert.flow_start_ts) if alert.flow_start_ts is not None else None,
            flow_end_ts=float(alert.flow_end_ts) if alert.flow_end_ts is not None else None,
        ),
        model_evidence=AlertModelEvidenceSchema(
            predicted_category=category_val,
            predicted_class=alert.predicted_class,
            is_model_confirmed_attack=bool(alert.is_model_confirmed_attack),
            max_similarity=float(alert.max_similarity),
            threshold=float(alert.threshold),
            score_margin=float(alert.score_margin),
            triage_priority=priority_val,
            priority_basis=str(alert.priority_basis),
            priority_rationale=str(alert.priority_rationale),
            experiment_id=str(alert.experiment_id),
            lineage_id=alert.lineage_id,
            model_version_id=alert.model_version_id,
            inference_mode=mode_val,
            bundle_provenance_sha256=alert.bundle_provenance_sha256,
        ),
        status=status_val,
        analyst_verdict=verdict_val,
        confirmed_attack_label=alert.confirmed_attack_label,
        analyst_notes=alert.analyst_notes,
        assigned_to=alert.assigned_to,
        last_updated_by=alert.last_updated_by,
        created_at=alert.created_at,
        updated_at=alert.updated_at,
        acknowledged_at=alert.acknowledged_at,
        resolved_at=alert.resolved_at,
    )

def _provenance_to_schema(
    prov: DetectionRunProvenance,
    *,
    dataset_filename: str | None = None,
) -> AlertRunProvenanceSchema:
    art_hashes: dict[str, Any] | None = None
    if prov.artifact_file_hashes_json:
        try:
            loaded = json.loads(prov.artifact_file_hashes_json)
            if isinstance(loaded, dict):
                art_hashes = loaded
        except (TypeError, ValueError):
            art_hashes = None

    rt_hashes: dict[str, Any] | None = None
    if prov.runtime_state_hashes_json:
        try:
            loaded_rt = json.loads(prov.runtime_state_hashes_json)
            if isinstance(loaded_rt, dict):
                rt_hashes = loaded_rt
        except (TypeError, ValueError):
            rt_hashes = None

    mode_val: Any = prov.inference_mode if prov.inference_mode in ("stage_a", "stage_b") else "stage_a"
    return AlertRunProvenanceSchema(
        detection_run_id=int(prov.detection_run_id),
        dataset_id=int(prov.dataset_id),
        dataset_filename=dataset_filename,
        graph_id=int(prov.graph_id),
        preprocessing_run_id=int(prov.preprocessing_run_id),
        experiment_id=str(prov.experiment_id),
        experiment_name=str(prov.experiment_name),
        lineage_id=prov.lineage_id,
        model_version_id=prov.model_version_id,
        inference_mode=mode_val,
        zero_day_protocol=str(prov.zero_day_protocol),
        threshold=float(prov.threshold),
        bundle_provenance_sha256=prov.bundle_provenance_sha256,
        checkpoint_filename=prov.checkpoint_filename,
        artifact_file_hashes=art_hashes,
        runtime_state_hashes=rt_hashes,
        predictions_sha256=str(prov.predictions_sha256),
        summary_sha256=str(prov.summary_sha256),
        alerts_generated_count=int(prov.alerts_generated_count),
        alerts_suppressed_count=int(prov.alerts_suppressed_count),
        alert_policy_version=str(prov.alert_policy_version),
        created_at=prov.created_at,
    )

def _audit_event_to_schema(evt: AlertAuditEvent) -> AlertAuditEventSchema:
    old_s: Any = evt.old_status
    new_s: Any = evt.new_status
    old_v: Any = evt.old_verdict
    new_v: Any = evt.new_verdict
    return AlertAuditEventSchema(
        id=int(evt.id),
        alert_id=int(evt.alert_id),
        event_type=str(evt.event_type),
        old_status=old_s,
        new_status=new_s,
        old_verdict=old_v,
        new_verdict=new_v,
        old_confirmed_label=evt.old_confirmed_label,
        new_confirmed_label=evt.new_confirmed_label,
        note=evt.note,
        actor_id=str(evt.actor_id),
        created_at=evt.created_at,
    )

def _build_alert_detail_response(*, alert: Alert, db: Session) -> AlertDetailResponse:
    summary = _alert_to_summary_schema(alert)
    prov = (
        db.query(DetectionRunProvenance)
        .filter(DetectionRunProvenance.detection_run_id == int(alert.detection_run_id))
        .first()
    )
    ds_row = (
        db.query(TrafficDataset.filename, TrafficDataset.deleted_at)
        .filter(TrafficDataset.id == int(alert.dataset_id))
        .first()
    )
    ds_filename = (
        f"{ds_row[0]} (Deleted)" if ds_row is not None and ds_row[1] is not None else (str(ds_row[0]) if ds_row is not None else None)
    )
    audit_rows = (
        db.query(AlertAuditEvent)
        .filter(AlertAuditEvent.alert_id == int(alert.id))
        .order_by(asc(AlertAuditEvent.id))
        .all()
    )
    return AlertDetailResponse(
        **summary.model_dump(),
        run_provenance=(
            _provenance_to_schema(prov, dataset_filename=str(ds_filename) if ds_filename else None)
            if prov is not None
            else None
        ),
        audit_history=[_audit_event_to_schema(evt) for evt in audit_rows],
    )
