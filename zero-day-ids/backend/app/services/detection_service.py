
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import status
from sqlalchemy import desc, func
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.ml.embedding_extractor import extract_partition_embeddings
from app.ml.graph_dataset import load_graph_artifacts
from app.ml.zero_day_detector import (
    DetectorPredictionBatch,
    predict_stage_a,
    predict_stage_b,
)
from app.models.alert import Alert, DetectionRunProvenance
from app.models.detection import DetectionRun
from app.models.traffic import PreprocessingRun, TrafficDataset, TrafficGraph
from app.schemas.detection import (
    DetectionModelProvenance,
    DetectionRunDetailResponse,
    DetectionRunListResponse,
    DetectionRunSummary,
    DetectionSummaryCounts,
    FlowPredictionItem,
    FlowPredictionPage,
    PredictionCategoryType,
    PredictionSortField,
    RunDetectionRequest,
    SortOrder,
)
from app.services.alert_service import (
    AlertService,
    load_and_validate_detection_run_artifacts,
    stage_provenance_and_alerts_in_session,
)
from app.services.artifact_store import cleanup_staging_dir
from app.services.graph_builder import (
    EDGES_ARROW_SCHEMA,
    NODES_ARROW_SCHEMA,
    build_dataset_graph,
)
from app.services.model_lifecycle_service import (
    ActiveRuntimeBundle,
    ModelLifecycleManager,
)

logger = get_logger(__name__)

PREDICTIONS_FILENAME = "predictions.parquet"
SUMMARY_FILENAME = "detection_summary.json"
_DETECTION_STAGING_PREFIX = ".staging_detection_"
_DETECTION_FINAL_PREFIX = "detection_"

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

_SORT_COLUMN_MAP: dict[PredictionSortField, str] = {
    "flow_id": "flow_id",
    "max_similarity": "max_similarity",
    "flow_start_ts": "flow_start_ts",
}

def _resolve_safe_processed_path(processed_data_dir: str | Path, relative_path: str | None) -> Path:
    if not relative_path or not isinstance(relative_path, str):
        raise AppException(
            message="Missing persisted artifact path.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="GRAPH_ARTIFACT_MISSING",
        )
    root = Path(processed_data_dir).resolve()
    rel = Path(relative_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise AppException(
            message="Invalid relative artifact path.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_ARTIFACT_PATH",
        )
    target = root / rel
    if target.is_symlink():
        raise AppException(
            message="Artifact directory cannot be a symbolic link.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_ARTIFACT_PATH",
        )
    resolved = target.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise AppException(
            message="Artifact path escapes processed_data_dir.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_ARTIFACT_PATH",
        )
    return resolved

resolve_safe_processed_path = _resolve_safe_processed_path

def _safe_remove_detection_dir(target_dir: Path, detections_root: Path) -> None:
    resolved_root = detections_root.resolve()
    if not target_dir.exists() or target_dir.is_symlink():
        return
    resolved_target = target_dir.resolve()
    if resolved_target == resolved_root or not resolved_target.is_relative_to(resolved_root):
        logger.warning("Refused cleanup outside detections root: %s", target_dir)
        return
    if resolved_target.parent != resolved_root:
        logger.warning("Refused cleanup of nested directory outside detections root: %s", target_dir)
        return
    shutil.rmtree(resolved_target, ignore_errors=False)

def _validate_graph_resources_preflight(
    *,
    graph_rec: TrafficGraph,
    graph_dir: Path,
    settings: Settings,
) -> None:
    if not graph_dir.exists() or not graph_dir.is_dir():
        raise AppException(
            message=f"Graph artifacts directory missing for graph {graph_rec.id}.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="GRAPH_ARTIFACT_MISSING",
        )

    nodes_path = graph_dir / "nodes.parquet"
    edges_path = graph_dir / "edges.parquet"
    meta_path = graph_dir / "graph_metadata.json"
    for req_file in (nodes_path, edges_path, meta_path):
        if req_file.is_symlink() or not req_file.exists() or not req_file.is_file():
            raise AppException(
                message=f"Required graph artifact '{req_file.name}' is missing or invalid.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="GRAPH_ARTIFACT_MISSING",
            )

    if graph_rec.edge_count <= 0:
        raise AppException(
            message=f"Graph {graph_rec.id} contains no flow edges for detection.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="EMPTY_GRAPH_NOT_DETECTABLE",
        )

    try:
        nodes_meta = pq.read_metadata(nodes_path)
        edges_meta = pq.read_metadata(edges_path)
        nodes_schema = pq.read_schema(nodes_path)
        edges_schema = pq.read_schema(edges_path)
        combined_bytes = int(nodes_path.stat().st_size + edges_path.stat().st_size)
    except (OSError, pa.ArrowInvalid) as exc:
        raise AppException(
            message=f"Unreadable graph Parquet metadata: {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_GRAPH_ARTIFACT",
        ) from exc

    if not nodes_schema.equals(NODES_ARROW_SCHEMA, check_metadata=False):
        raise AppException(
            message="nodes.parquet schema does not match NODES_ARROW_SCHEMA.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="SCHEMA_FEATURE_MISMATCH",
        )
    if not edges_schema.equals(EDGES_ARROW_SCHEMA, check_metadata=False):
        raise AppException(
            message="edges.parquet schema does not match EDGES_ARROW_SCHEMA.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="SCHEMA_FEATURE_MISMATCH",
        )

    actual_nodes = int(nodes_meta.num_rows)
    actual_edges = int(edges_meta.num_rows)
    if actual_nodes != int(graph_rec.node_count) or actual_edges != int(graph_rec.edge_count):
        raise AppException(
            message=(
                f"Graph artifact counts (nodes={actual_nodes}, edges={actual_edges}) do not match "
                f"database metadata (nodes={graph_rec.node_count}, edges={graph_rec.edge_count})."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_GRAPH_ARTIFACT",
        )

    if actual_edges <= 0:
        raise AppException(
            message=f"Graph {graph_rec.id} contains no flow edges for detection.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="EMPTY_GRAPH_NOT_DETECTABLE",
        )

    max_parquet_bytes = int(settings.max_inference_parquet_mb) * 1024 * 1024
    if (
        actual_edges > int(settings.max_inference_edges)
        or actual_nodes > int(settings.max_inference_nodes)
        or combined_bytes > max_parquet_bytes
    ):
        actual_mb = round(combined_bytes / (1024 * 1024), 3)
        raise AppException(
            message=(
                f"Graph {graph_rec.id} exceeds synchronous CPU inference resource limits "
                f"(edges={actual_edges}/{settings.max_inference_edges}, "
                f"nodes={actual_nodes}/{settings.max_inference_nodes}, "
                f"parquet_mb={actual_mb}/{settings.max_inference_parquet_mb}). "
                "Segment traffic into smaller bounded windows rather than full captures."
            ),
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            error_code="GRAPH_TOO_LARGE",
            details={
                "actual_edges": actual_edges,
                "max_inference_edges": int(settings.max_inference_edges),
                "actual_nodes": actual_nodes,
                "max_inference_nodes": int(settings.max_inference_nodes),
                "actual_parquet_mb": actual_mb,
                "max_inference_parquet_mb": int(settings.max_inference_parquet_mb),
            },
        )

validate_graph_resources_preflight = _validate_graph_resources_preflight

def _compute_request_fingerprint(
    *,
    dataset_id: int,
    graph_id: int,
    snapshot: ActiveRuntimeBundle,
) -> str:
    canonical = "|".join(
        [
            str(dataset_id),
            str(graph_id),
            snapshot.experiment_id,
            snapshot.lineage_id or "",
            snapshot.active_version_id or "",
            snapshot.inference_mode,
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

def _resolve_target_graph(
    *,
    dataset: TrafficDataset,
    request: RunDetectionRequest,
    settings: Settings,
    db: Session,
) -> TrafficGraph:
    if dataset.status in {"uploaded", "failed"}:
        raise AppException(
            message=(
                f"Dataset {dataset.id} (status='{dataset.status}') has not been preprocessed yet. "
                "Run M2.2 preprocessing before intrusion detection."
            ),
            status_code=status.HTTP_409_CONFLICT,
            error_code="DATASET_NOT_PREPROCESSED",
        )
    if dataset.status == "processing":
        raise AppException(
            message=f"Dataset {dataset.id} is currently preprocessing; retry once complete.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="PREPROCESSING_IN_PROGRESS",
        )
    if dataset.status not in {"preprocessed", "graph_ready"}:
        raise AppException(
            message=f"Dataset {dataset.id} state '{dataset.status}' is not eligible for detection.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="DATASET_NOT_PREPROCESSED",
        )

    if request.graph_id is not None:
        graph_rec = (
            db.query(TrafficGraph)
            .filter(
                TrafficGraph.id == request.graph_id,
                TrafficGraph.dataset_id == dataset.id,
            )
            .first()
        )
        if graph_rec is None:
            raise AppException(
                message=f"Graph {request.graph_id} not found for dataset {dataset.id}.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="GRAPH_NOT_FOUND",
            )
        if graph_rec.status != "completed":
            raise AppException(
                message=f"Graph {graph_rec.id} is not completed (status='{graph_rec.status}').",
                status_code=status.HTTP_409_CONFLICT,
                error_code="GRAPH_NOT_READY",
            )
        return graph_rec

    graph_query = db.query(TrafficGraph).filter(
        TrafficGraph.dataset_id == dataset.id,
        TrafficGraph.status == "completed",
    )
    if request.preprocessing_run_id is not None:
        run_rec = (
            db.query(PreprocessingRun)
            .filter(
                PreprocessingRun.id == request.preprocessing_run_id,
                PreprocessingRun.dataset_id == dataset.id,
            )
            .first()
        )
        if run_rec is None:
            raise AppException(
                message=(
                    f"PreprocessingRun {request.preprocessing_run_id} not found for dataset {dataset.id}."
                ),
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="RUN_NOT_FOUND",
            )
        if run_rec.status in {"pending", "running"}:
            raise AppException(
                message=f"PreprocessingRun {run_rec.id} is still in progress.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="PREPROCESSING_IN_PROGRESS",
            )
        if run_rec.status != "completed":
            raise AppException(
                message=f"PreprocessingRun {run_rec.id} did not complete (status='{run_rec.status}').",
                status_code=status.HTTP_409_CONFLICT,
                error_code="DATASET_NOT_PREPROCESSED",
            )
        graph_query = graph_query.filter(TrafficGraph.preprocessing_run_id == run_rec.id)

    latest_graph = graph_query.order_by(desc(TrafficGraph.graph_number), desc(TrafficGraph.id)).first()
    if latest_graph is not None:
        return latest_graph

    if not request.auto_build_graph:
        raise AppException(
            message=(
                f"Dataset {dataset.id} has no completed graph artifact. Build a graph via M2.4 or "
                "enable auto_build_graph."
            ),
            status_code=status.HTTP_409_CONFLICT,
            error_code="GRAPH_NOT_BUILT",
        )

    return build_dataset_graph(
        dataset_id=dataset.id,
        settings=settings,
        db=db,
        run_id=request.preprocessing_run_id,
    )

def _validate_model_graph_compatibility(
    *,
    artifacts: Any,
    baseline: Any,
) -> None:
    preprocessor = baseline.preprocessor
    model_cfg = baseline.model_config

    node_cols = set(artifacts.nodes_df.columns)
    missing_node = [c for c in preprocessor.node_feature_names if c not in node_cols]
    if missing_node:
        raise AppException(
            message=f"Graph is missing required node feature columns: {missing_node}",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INCOMPATIBLE_MODEL_GRAPH",
            details={"missing_node_columns": missing_node},
        )

    edge_cols = set(artifacts.edges_df.columns)
    missing_edge = [
        c for c in ("protocol", *preprocessor.edge_numeric_columns) if c not in edge_cols
    ]
    if missing_edge:
        raise AppException(
            message=f"Graph is missing required edge feature columns: {missing_edge}",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INCOMPATIBLE_MODEL_GRAPH",
            details={"missing_edge_columns": missing_edge},
        )

    expected_node_dim = len(preprocessor.node_feature_names)
    expected_edge_dim = len(preprocessor.protocol_categories) + len(
        preprocessor.edge_numeric_columns
    )
    if (
        expected_node_dim != int(model_cfg.node_dim)
        or expected_edge_dim != int(model_cfg.edge_dim)
    ):
        raise AppException(
            message=(
                "Active model feature dimensions do not match the preprocessor/graph schema "
                f"(expected node_dim={expected_node_dim}, edge_dim={expected_edge_dim}; "
                f"model node_dim={model_cfg.node_dim}, edge_dim={model_cfg.edge_dim})."
            ),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INCOMPATIBLE_MODEL_GRAPH",
            details={
                "preprocessor_node_dim": expected_node_dim,
                "model_node_dim": int(model_cfg.node_dim),
                "preprocessor_edge_dim": expected_edge_dim,
                "model_edge_dim": int(model_cfg.edge_dim),
            },
        )

def _join_predictions_with_traceability(
    *,
    batch: DetectorPredictionBatch,
    edges_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not batch.predictions:
        raise AppException(
            message="Detector returned empty prediction batch.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="EMPTY_GRAPH_NOT_DETECTABLE",
        )

    trace_by_fid: dict[int, dict[str, Any]] = {}
    for row in edges_df[
        [
            "flow_id",
            "edge_id",
            "src_ip",
            "dst_ip",
            "src_port",
            "dst_port",
            "protocol",
            "flow_start_ts",
            "flow_end_ts",
        ]
    ].to_dict(orient="records"):
        fid = int(row["flow_id"])
        trace_by_fid[fid] = row

    records: list[dict[str, Any]] = []
    normal_count = 0
    known_attack_count = 0
    unknown_count = 0
    novel_attack_count = 0
    class_counts: dict[str, int] = {}

    for pred in batch.predictions:
        if pred.flow_id is None:
            raise AppException(
                message="Detector prediction is missing flow_id traceability.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="TRACEABILITY_COUNT_MISMATCH",
            )
        fid = int(pred.flow_id)
        trace = trace_by_fid.get(fid)
        if trace is None:
            raise AppException(
                message=f"Flow traceability missing for predicted flow_id {fid}.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="TRACEABILITY_COUNT_MISMATCH",
            )

        category = pred.category
        predicted_class = pred.predicted_class
        if category == "UNKNOWN":
            predicted_class = None
            unknown_count += 1
        elif category == "NORMAL":
            normal_count += 1
        elif category == "KNOWN_ATTACK":
            known_attack_count += 1
        elif category == "NOVEL_ATTACK":
            novel_attack_count += 1

        if predicted_class is not None:
            class_counts[predicted_class] = class_counts.get(predicted_class, 0) + 1

        raw_start = trace.get("flow_start_ts")
        raw_end = trace.get("flow_end_ts")
        start_ts = (
            float(raw_start)
            if raw_start is not None and not pd.isna(raw_start) and math.isfinite(float(raw_start))
            else None
        )
        end_ts = (
            float(raw_end)
            if raw_end is not None and not pd.isna(raw_end) and math.isfinite(float(raw_end))
            else None
        )

        records.append(
            {
                "flow_id": fid,
                "edge_id": int(trace["edge_id"]),
                "src_ip": str(trace["src_ip"]),
                "dst_ip": str(trace["dst_ip"]),
                "src_port": int(trace["src_port"]),
                "dst_port": int(trace["dst_port"]),
                "protocol": str(trace["protocol"]),
                "flow_start_ts": start_ts,
                "flow_end_ts": end_ts,
                "category": str(category),
                "predicted_class": str(predicted_class) if predicted_class is not None else None,
                "max_similarity": float(np.float32(pred.max_similarity)),
                "threshold": float(np.float32(pred.threshold)),
            }
        )

    predictions_df = pd.DataFrame.from_records(records)
    summary = {
        "total_flows": len(records),
        "normal_count": normal_count,
        "known_attack_count": known_attack_count,
        "unknown_count": unknown_count,
        "novel_attack_count": novel_attack_count,
        "class_counts": class_counts,
    }
    return predictions_df, summary

def _stage_detection_artifacts(
    *,
    detections_root: Path,
    run_id: int,
    predictions_df: pd.DataFrame,
    summary_payload: dict[str, Any],
) -> Path:
    detections_root.mkdir(parents=True, exist_ok=True)
    staging_dir = (
        detections_root / f"{_DETECTION_STAGING_PREFIX}{run_id}_{uuid.uuid4().hex[:12]}"
    ).resolve()
    staging_dir.mkdir(parents=True, exist_ok=False)

    try:
        table = pa.Table.from_pandas(
            predictions_df,
            schema=PREDICTIONS_ARROW_SCHEMA,
            preserve_index=False,
        )
        parquet_path = staging_dir / PREDICTIONS_FILENAME
        pq.write_table(table, parquet_path, compression="snappy")

        summary_path = staging_dir / SUMMARY_FILENAME
        summary_path.write_text(
            json.dumps(summary_payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        verified_meta = pq.read_metadata(parquet_path)
        if int(verified_meta.num_rows) != len(predictions_df):
            raise RuntimeError(
                f"Staged predictions row count mismatch ({verified_meta.num_rows} != {len(predictions_df)})."
            )
    except Exception:
        cleanup_staging_dir(staging_dir)
        raise

    return staging_dir

def _row_to_provenance(run: DetectionRun) -> DetectionModelProvenance:
    mode_val: Any = run.inference_mode if run.inference_mode in ("stage_a", "stage_b") else "stage_a"
    return DetectionModelProvenance(
        experiment_id=run.experiment_id,
        experiment_name=run.experiment_name,
        lineage_id=run.lineage_id,
        model_version_id=run.model_version_id,
        inference_mode=mode_val,
        zero_day_protocol=run.zero_day_protocol,
        threshold=float(run.threshold),
    )

def _row_to_summary_counts(run: DetectionRun) -> DetectionSummaryCounts | None:
    if run.status != "completed":
        return None
    total = int(run.total_flows)
    known_atk = int(run.known_attack_count)
    novel_atk = int(run.novel_attack_count)
    unknown = int(run.unknown_count)
    class_counts: dict[str, int] = {}
    if run.class_counts_json:
        try:
            loaded = json.loads(run.class_counts_json)
            if isinstance(loaded, dict):
                class_counts = {str(k): int(v) for k, v in loaded.items()}
        except (ValueError, TypeError):
            class_counts = {}
    return DetectionSummaryCounts(
        total_flows=total,
        normal_count=int(run.normal_count),
        known_attack_count=known_atk,
        unknown_count=unknown,
        novel_attack_count=novel_atk,
        class_counts=class_counts,
        unknown_rate=(unknown / total) if total > 0 else 0.0,
        attack_rate=((known_atk + novel_atk) / total) if total > 0 else 0.0,
    )

def _row_to_summary_schema(
    run: DetectionRun,
    *,
    dataset_filename: str | None = None,
    provenance: DetectionRunProvenance | None = None,
) -> DetectionRunSummary:
    status_val: Any = run.status
    return DetectionRunSummary(
        run_id=int(run.id),
        dataset_id=int(run.dataset_id),
        dataset_filename=dataset_filename,
        graph_id=int(run.graph_id),
        preprocessing_run_id=int(run.preprocessing_run_id),
        run_number=int(run.run_number),
        status=status_val,
        model=_row_to_provenance(run),
        summary=_row_to_summary_counts(run),
        duration_ms=float(run.duration_ms) if run.duration_ms is not None else None,
        bundle_provenance_sha256=(
            provenance.bundle_provenance_sha256 if provenance is not None else None
        ),
        predictions_sha256=provenance.predictions_sha256 if provenance is not None else None,
        alerts_generated_count=(
            int(provenance.alerts_generated_count) if provenance is not None else None
        ),
        alerts_suppressed_count=(
            int(provenance.alerts_suppressed_count) if provenance is not None else None
        ),
        error_code=run.error_code,
        error_message=run.error_message,
        created_at=run.created_at,
        completed_at=run.completed_at,
    )

def _read_paginated_predictions(
    *,
    run: DetectionRun,
    settings: Settings,
    offset: int,
    limit: int,
    category: PredictionCategoryType | None = None,
    predicted_class: str | None = None,
    sort_by: PredictionSortField = "flow_id",
    sort_order: SortOrder = "asc",
) -> FlowPredictionPage:
    if run.status != "completed":
        raise AppException(
            message=f"Detection run {run.id} is not completed (status='{run.status}').",
            status_code=status.HTTP_409_CONFLICT,
            error_code="DETECTION_RUN_NOT_COMPLETED",
        )

    artifact_dir = _resolve_safe_processed_path(settings.processed_data_dir, run.artifact_dir)
    parquet_path = artifact_dir / PREDICTIONS_FILENAME
    if parquet_path.is_symlink() or not parquet_path.exists() or not parquet_path.is_file():
        raise AppException(
            message=f"Predictions artifact is missing for detection run {run.id}.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="DETECTION_ARTIFACT_MISSING",
        )

    try:
        df = pq.read_table(parquet_path).to_pandas()
    except (OSError, pa.ArrowInvalid) as exc:
        raise AppException(
            message=f"Corrupt predictions artifact for detection run {run.id}: {exc}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        ) from exc

    if category is not None:
        df = df[df["category"] == category]
    if predicted_class is not None:
        df = df[df["predicted_class"] == predicted_class]

    sort_col = _SORT_COLUMN_MAP[sort_by]
    ascending = sort_order == "asc"
    df = df.sort_values(by=[sort_col, "flow_id"], ascending=[ascending, True], kind="mergesort")

    total = len(df)
    effective_limit = min(int(limit), int(settings.max_prediction_page_size))
    page_df = df.iloc[offset : offset + effective_limit]

    items: list[FlowPredictionItem] = []
    for rec in page_df.to_dict(orient="records"):
        raw_start = rec.get("flow_start_ts")
        raw_end = rec.get("flow_end_ts")
        raw_cls = rec.get("predicted_class")
        start_val = float(raw_start) if raw_start is not None and not pd.isna(raw_start) else None
        end_val = float(raw_end) if raw_end is not None and not pd.isna(raw_end) else None
        cls_val = str(raw_cls) if raw_cls is not None and not pd.isna(raw_cls) else None
        cat_val: Any = str(rec["category"])
        items.append(
            FlowPredictionItem(
                flow_id=int(rec["flow_id"]),
                edge_id=int(rec["edge_id"]),
                src_ip=str(rec["src_ip"]),
                dst_ip=str(rec["dst_ip"]),
                src_port=int(rec["src_port"]),
                dst_port=int(rec["dst_port"]),
                protocol=str(rec["protocol"]),
                flow_start_ts=start_val,
                flow_end_ts=end_val,
                category=cat_val,
                predicted_class=cls_val,
                max_similarity=float(rec["max_similarity"]),
                threshold=float(rec["threshold"]),
            )
        )

    return FlowPredictionPage(
        run_id=int(run.id),
        total=total,
        offset=offset,
        limit=effective_limit,
        has_more=(offset + len(items)) < total,
        items=items,
    )

def _mark_run_failed_in_fresh_session(
    *,
    recon_factory: sessionmaker[Session],
    run_id: int,
    error_code: str,
    error_message: str,
) -> None:
    try:
        with recon_factory() as err_db:
            rec = err_db.query(DetectionRun).filter(DetectionRun.id == run_id).first()
            if rec is not None and rec.status == "running":
                rec.status = "failed"
                rec.artifact_dir = None
                rec.error_code = error_code[:64]
                rec.error_message = error_message[:2000]
                rec.completed_at = datetime.now(UTC)
                err_db.commit()
    except (SQLAlchemyError, OSError) as rec_exc:
        logger.error("Failed to record failed state for detection run %s: %s", run_id, rec_exc)

def _reconcile_ambiguous_commit(
    *,
    recon_factory: sessionmaker[Session],
    run_id: int,
    rel_artifact_dir: str,
    final_dir: Path,
    detections_root: Path,
    settings: Settings,
    commit_exc: Exception,
) -> DetectionRun | None:
    try:
        with recon_factory() as recon_db:
            persisted = recon_db.query(DetectionRun).filter(DetectionRun.id == run_id).first()
            if persisted is not None and persisted.status == "completed":
                parquet_file = final_dir / PREDICTIONS_FILENAME
                if persisted.artifact_dir == rel_artifact_dir and parquet_file.exists():
                    logger.warning(
                        "DetectionRun %s commit raised (%s) after SQLite already finalized; "
                        "preserving completed predictions and verifying alert/provenance reconciliation.",
                        run_id,
                        commit_exc,
                    )
                    AlertService().reconcile_detection_run_alerts(
                        run_id=run_id,
                        db=recon_db,
                        settings=settings,
                        commit=True,
                    )
                    recon_db.refresh(persisted)
                    recon_db.expunge(persisted)
                    return persisted
                raise AppException(
                    message=(
                        f"Detection run {run_id} committed with mismatched artifact reference; "
                        "preserving artifacts for operator inspection."
                    ),
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    error_code="DETECTION_FINALIZATION_UNCERTAIN",
                )

            if persisted is not None:
                persisted.status = "failed"
                persisted.artifact_dir = None
                persisted.error_code = "DETECTION_FINALIZATION_FAILED"
                persisted.error_message = (
                    f"Database finalization failed after artifact promotion: {commit_exc}"
                )[:2000]
                persisted.completed_at = datetime.now(UTC)
                recon_db.commit()

            completed_owner = (
                recon_db.query(DetectionRun)
                .filter(
                    DetectionRun.status == "completed",
                    DetectionRun.artifact_dir == rel_artifact_dir,
                )
                .first()
            )
            if completed_owner is None:
                _safe_remove_detection_dir(final_dir, detections_root)
    except AppException:
        raise
    except Exception as recon_exc:
        logger.error(
            "DetectionRun %s DB reconciliation uncertain (%s) after commit error (%s); "
            "preserving '%s' for startup recovery.",
            run_id,
            recon_exc,
            commit_exc,
            rel_artifact_dir,
        )
        raise AppException(
            message="Detection database outcome is uncertain; promoted artifacts preserved for recovery.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_FINALIZATION_UNCERTAIN",
        ) from recon_exc

    raise AppException(
        message=f"Failed to finalize detection run metadata cleanly: {commit_exc}",
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code="DETECTION_FINALIZATION_FAILED",
    ) from commit_exc

class DetectionService:

    def __init__(self, session_factory: sessionmaker[Session] | None = None) -> None:
        self._session_factory = session_factory

    def _get_recon_factory(self, db: Session) -> sessionmaker[Session]:
        if self._session_factory is not None:
            return self._session_factory
        return sessionmaker(autocommit=False, autoflush=False, bind=db.get_bind())

    def run_detection(
        self,
        *,
        request: RunDetectionRequest,
        settings: Settings,
        db: Session,
        lifecycle_manager: ModelLifecycleManager,
    ) -> DetectionRunDetailResponse:
        with lifecycle_manager.acquire_inference_slot(settings.max_concurrent_detections):
            snapshot = lifecycle_manager.require_active_snapshot()

            dataset = db.query(TrafficDataset).filter(TrafficDataset.id == request.dataset_id).first()
            if dataset is None or dataset.deleted_at is not None:
                raise AppException(
                    message=f"Dataset {request.dataset_id} not found.",
                    status_code=status.HTTP_404_NOT_FOUND,
                    error_code="DATASET_NOT_FOUND",
                )

            graph_rec = _resolve_target_graph(
                dataset=dataset,
                request=request,
                settings=settings,
                db=db,
            )

            norm_idem_key: str | None = None
            if request.idempotency_key is not None:
                norm_idem_key = request.idempotency_key.strip()
                if not norm_idem_key or any(ord(ch) < 32 for ch in norm_idem_key):
                    raise AppException(
                        message="idempotency_key must be non-empty printable text.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="INVALID_IDEMPOTENCY_KEY",
                    )

            fingerprint = _compute_request_fingerprint(
                dataset_id=dataset.id,
                graph_id=graph_rec.id,
                snapshot=snapshot,
            )
            if norm_idem_key is not None:
                existing = (
                    db.query(DetectionRun)
                    .filter(DetectionRun.idempotency_key == norm_idem_key)
                    .first()
                )
                if existing is not None:
                    return self._handle_idempotency_hit(
                        existing=existing,
                        expected_fingerprint=fingerprint,
                        request=request,
                        settings=settings,
                        db=db,
                    )

            graph_dir = _resolve_safe_processed_path(settings.processed_data_dir, graph_rec.artifact_dir)
            _validate_graph_resources_preflight(
                graph_rec=graph_rec,
                graph_dir=graph_dir,
                settings=settings,
            )

            max_run_num = (
                db.query(func.max(DetectionRun.run_number))
                .filter(DetectionRun.dataset_id == dataset.id)
                .scalar()
            )
            next_run_num = int(max_run_num or 0) + 1

            run = DetectionRun(
                dataset_id=dataset.id,
                graph_id=graph_rec.id,
                preprocessing_run_id=graph_rec.preprocessing_run_id,
                run_number=next_run_num,
                idempotency_key=norm_idem_key,
                request_fingerprint=fingerprint,
                experiment_id=snapshot.experiment_id,
                experiment_name=snapshot.experiment_name,
                lineage_id=snapshot.lineage_id,
                model_version_id=snapshot.active_version_id,
                inference_mode=snapshot.inference_mode,
                zero_day_protocol=str(
                    snapshot.baseline.manifest.split_provenance.get("zero_day_protocol", "")
                ),
                threshold=float(snapshot.baseline.threshold_calibration.threshold),
                status="running",
            )
            db.add(run)
            try:
                db.commit()
                db.refresh(run)
            except IntegrityError as int_exc:
                db.rollback()
                if norm_idem_key is not None:
                    concurrent = (
                        db.query(DetectionRun)
                        .filter(DetectionRun.idempotency_key == norm_idem_key)
                        .first()
                    )
                    if concurrent is not None:
                        return self._handle_idempotency_hit(
                            existing=concurrent,
                            expected_fingerprint=fingerprint,
                            request=request,
                            settings=settings,
                            db=db,
                        )
                raise AppException(
                    message=f"Could not register detection run cleanly: {int_exc}",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="DETECTION_CONFLICT",
                ) from int_exc

            run_id = int(run.id)
            recon_factory = self._get_recon_factory(db)
            processed_root = Path(settings.processed_data_dir).resolve()
            detections_root = (processed_root / f"dataset_{dataset.id}" / "detections").resolve()
            rel_artifact_dir = f"dataset_{dataset.id}/detections/{_DETECTION_FINAL_PREFIX}{run_id}"
            final_dir = (detections_root / f"{_DETECTION_FINAL_PREFIX}{run_id}").resolve()
            staging_dir: Path | None = None

            start_perf = time.perf_counter()
            try:
                artifacts = load_graph_artifacts(graph_dir)
                if len(artifacts.edges_df) != int(graph_rec.edge_count):
                    raise AppException(
                        message="Loaded graph edge count disagrees with persisted graph metadata.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="INVALID_GRAPH_ARTIFACT",
                    )

                _validate_model_graph_compatibility(
                    artifacts=artifacts,
                    baseline=snapshot.baseline,
                )

                extracted = extract_partition_embeddings(
                    partition_view=artifacts,
                    preprocessor=snapshot.baseline.preprocessor,
                    encoder=snapshot.baseline.encoder,
                    device="cpu",
                    checkpoint_metadata=snapshot.baseline.checkpoint_payload,
                )
                if snapshot.active_bank.novel_classes:
                    batch = predict_stage_b(
                        snapshot.active_bank,
                        extracted,
                        threshold=float(snapshot.baseline.threshold_calibration.threshold),
                        normal_label_config=snapshot.normal_label_config,
                    )
                else:
                    batch = predict_stage_a(
                        snapshot.active_bank,
                        extracted,
                        threshold=float(snapshot.baseline.threshold_calibration.threshold),
                        normal_label_config=snapshot.normal_label_config,
                    )

                predictions_df, summary = _join_predictions_with_traceability(
                    batch=batch,
                    edges_df=artifacts.edges_df,
                )
                duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)

                summary_payload: dict[str, Any] = {
                    "run_id": run_id,
                    "dataset_id": int(dataset.id),
                    "graph_id": int(graph_rec.id),
                    "preprocessing_run_id": int(graph_rec.preprocessing_run_id),
                    "model": {
                        "experiment_id": snapshot.experiment_id,
                        "experiment_name": snapshot.experiment_name,
                        "lineage_id": snapshot.lineage_id,
                        "model_version_id": snapshot.active_version_id,
                        "inference_mode": snapshot.inference_mode,
                        "zero_day_protocol": run.zero_day_protocol,
                        "threshold": float(run.threshold),
                    },
                    "summary": summary,
                    "duration_ms": duration_ms,
                    "created_at": run.created_at.isoformat(),
                }
                if snapshot.bundle_provenance is not None:
                    summary_payload["provenance"] = snapshot.bundle_provenance.to_dict()

                staging_dir = _stage_detection_artifacts(
                    detections_root=detections_root,
                    run_id=run_id,
                    predictions_df=predictions_df,
                    summary_payload=summary_payload,
                )

                if final_dir.exists():
                    cleanup_staging_dir(staging_dir)
                    staging_dir = None
                    raise AppException(
                        message=f"Detection output directory already exists for run {run_id}.",
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        error_code="DETECTION_ARTIFACT_CONFLICT",
                    )

                staging_dir.rename(final_dir)
                staging_dir = None
            except Exception as exc:
                if staging_dir is not None:
                    cleanup_staging_dir(staging_dir)
                try:
                    db.rollback()
                except SQLAlchemyError as rb_exc:
                    logger.debug("Detection rollback skipped/failed: %s", rb_exc)
                err_code = exc.error_code if isinstance(exc, AppException) else "DETECTION_FAILED"
                err_msg = exc.message if isinstance(exc, AppException) else str(exc)
                _mark_run_failed_in_fresh_session(
                    recon_factory=recon_factory,
                    run_id=run_id,
                    error_code=err_code,
                    error_message=err_msg,
                )
                if isinstance(exc, AppException):
                    raise
                raise AppException(
                    message=f"Intrusion detection execution failed: {exc}",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    error_code="DETECTION_FAILED",
                ) from exc

            run.status = "completed"
            run.total_flows = int(summary["total_flows"])
            run.normal_count = int(summary["normal_count"])
            run.known_attack_count = int(summary["known_attack_count"])
            run.unknown_count = int(summary["unknown_count"])
            run.novel_attack_count = int(summary["novel_attack_count"])
            run.class_counts_json = json.dumps(summary["class_counts"], sort_keys=True)
            run.duration_ms = duration_ms
            run.artifact_dir = rel_artifact_dir
            run.completed_at = datetime.now(UTC)

            try:
                validated_artifacts = load_and_validate_detection_run_artifacts(
                    run=run,
                    settings=settings,
                )
                stage_provenance_and_alerts_in_session(
                    db=db,
                    run=run,
                    validated=validated_artifacts,
                    settings=settings,
                )
            except Exception as prep_exc:
                try:
                    db.rollback()
                except SQLAlchemyError as rb_exc:
                    logger.debug("Post-promotion preparation rollback skipped/failed: %s", rb_exc)
                _safe_remove_detection_dir(final_dir, detections_root)
                err_code = prep_exc.error_code if isinstance(prep_exc, AppException) else "DETECTION_FINALIZATION_FAILED"
                err_msg = prep_exc.message if isinstance(prep_exc, AppException) else str(prep_exc)
                _mark_run_failed_in_fresh_session(
                    recon_factory=recon_factory,
                    run_id=run_id,
                    error_code=err_code,
                    error_message=err_msg,
                )
                if isinstance(prep_exc, AppException):
                    raise
                raise AppException(
                    message=f"Failed to validate detection provenance and alerts cleanly: {prep_exc}",
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    error_code="DETECTION_FINALIZATION_FAILED",
                ) from prep_exc

            try:
                db.commit()
                db.refresh(run)
            except (SQLAlchemyError, OSError, RuntimeError) as commit_exc:
                try:
                    db.rollback()
                except SQLAlchemyError as rb_exc:
                    logger.debug("Post-commit failure rollback skipped/failed: %s", rb_exc)
                run = _reconcile_ambiguous_commit(
                    recon_factory=recon_factory,
                    run_id=run_id,
                    rel_artifact_dir=rel_artifact_dir,
                    final_dir=final_dir,
                    detections_root=detections_root,
                    settings=settings,
                    commit_exc=commit_exc,
                )

            return self._build_detail_response(
                run=run,
                settings=settings,
                include_predictions=request.include_predictions,
                prediction_limit=request.prediction_limit,
                db=db,
            )

    def _handle_idempotency_hit(
        self,
        *,
        existing: DetectionRun,
        expected_fingerprint: str,
        request: RunDetectionRequest,
        settings: Settings,
        db: Session | None = None,
    ) -> DetectionRunDetailResponse:
        if existing.request_fingerprint != expected_fingerprint:
            raise AppException(
                message=(
                    f"Idempotency key '{request.idempotency_key}' was already used for a different "
                    "dataset, graph, or active model version."
                ),
                status_code=status.HTTP_409_CONFLICT,
                error_code="IDEMPOTENCY_KEY_CONFLICT",
            )
        if existing.status == "running":
            raise AppException(
                message=f"Detection run {existing.id} for this idempotency key is currently running.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="DETECTION_IN_PROGRESS",
            )
        if existing.status != "completed":
            raise AppException(
                message=(
                    f"Prior detection run {existing.id} for this idempotency key failed "
                    f"(error_code='{existing.error_code}'). Retry with a new idempotency_key."
                ),
                status_code=status.HTTP_409_CONFLICT,
                error_code="IDEMPOTENCY_KEY_FAILED",
            )
        return self._build_detail_response(
            run=existing,
            settings=settings,
            include_predictions=request.include_predictions,
            prediction_limit=request.prediction_limit,
            db=db,
        )

    def _build_detail_response(
        self,
        *,
        run: DetectionRun,
        settings: Settings,
        include_predictions: bool,
        prediction_limit: int,
        db: Session | None = None,
    ) -> DetectionRunDetailResponse:
        predictions_page: FlowPredictionPage | None = None
        if include_predictions and run.status == "completed":
            predictions_page = _read_paginated_predictions(
                run=run,
                settings=settings,
                offset=0,
                limit=prediction_limit,
            )

        ds_filename: str | None = None
        provenance: DetectionRunProvenance | None = None
        if db is not None:
            ds_row = (
                db.query(TrafficDataset.filename, TrafficDataset.deleted_at)
                .filter(TrafficDataset.id == int(run.dataset_id))
                .first()
            )
            if ds_row is not None:
                ds_filename = f"{ds_row[0]} (Deleted)" if ds_row[1] is not None else str(ds_row[0])
            provenance = (
                db.query(DetectionRunProvenance)
                .filter(DetectionRunProvenance.detection_run_id == int(run.id))
                .first()
            )
        summary_row = _row_to_summary_schema(
            run,
            dataset_filename=str(ds_filename) if ds_filename else None,
            provenance=provenance,
        )
        return DetectionRunDetailResponse(
            run_id=summary_row.run_id,
            dataset_id=summary_row.dataset_id,
            dataset_filename=summary_row.dataset_filename,
            graph_id=summary_row.graph_id,
            preprocessing_run_id=summary_row.preprocessing_run_id,
            run_number=summary_row.run_number,
            status=summary_row.status,
            model=summary_row.model,
            summary=summary_row.summary,
            duration_ms=summary_row.duration_ms,
            bundle_provenance_sha256=summary_row.bundle_provenance_sha256,
            predictions_sha256=summary_row.predictions_sha256,
            alerts_generated_count=summary_row.alerts_generated_count,
            alerts_suppressed_count=summary_row.alerts_suppressed_count,
            error_code=summary_row.error_code,
            error_message=summary_row.error_message,
            created_at=summary_row.created_at,
            completed_at=summary_row.completed_at,
            predictions=predictions_page,
        )

    def list_detection_runs(
        self,
        *,
        db: Session,
        dataset_id: int | None = None,
        graph_id: int | None = None,
        status_filter: str | None = None,
        inference_mode: str | None = None,
        experiment_id: str | None = None,
        lineage_id: str | None = None,
        model_version_id: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> DetectionRunListResponse:
        query = db.query(DetectionRun)
        if dataset_id is not None:
            query = query.filter(DetectionRun.dataset_id == dataset_id)
        if graph_id is not None:
            query = query.filter(DetectionRun.graph_id == graph_id)
        if status_filter is not None:
            query = query.filter(DetectionRun.status == status_filter)
        if inference_mode is not None:
            query = query.filter(DetectionRun.inference_mode == inference_mode)
        if experiment_id is not None:
            query = query.filter(DetectionRun.experiment_id == experiment_id)
        if lineage_id is not None:
            query = query.filter(DetectionRun.lineage_id == lineage_id)
        if model_version_id is not None:
            query = query.filter(DetectionRun.model_version_id == model_version_id)

        total = int(query.count())
        rows = (
            query.order_by(desc(DetectionRun.created_at), desc(DetectionRun.id))
            .offset(offset)
            .limit(limit)
            .all()
        )
        run_ids = [int(r.id) for r in rows]
        dataset_ids = sorted({int(r.dataset_id) for r in rows})
        ds_names: dict[int, str] = {}
        prov_by_run: dict[int, DetectionRunProvenance] = {}
        if dataset_ids:
            for ds_id_val, fname, deleted_at in (
                db.query(TrafficDataset.id, TrafficDataset.filename, TrafficDataset.deleted_at)
                .filter(TrafficDataset.id.in_(dataset_ids))
                .all()
            ):
                ds_names[int(ds_id_val)] = f"{fname} (Deleted)" if deleted_at is not None else str(fname)
        if run_ids:
            for prov in (
                db.query(DetectionRunProvenance)
                .filter(DetectionRunProvenance.detection_run_id.in_(run_ids))
                .all()
            ):
                prov_by_run[int(prov.detection_run_id)] = prov

        return DetectionRunListResponse(
            total=total,
            offset=offset,
            limit=limit,
            runs=[
                _row_to_summary_schema(
                    r,
                    dataset_filename=ds_names.get(int(r.dataset_id)),
                    provenance=prov_by_run.get(int(r.id)),
                )
                for r in rows
            ],
        )

    def get_detection_run(
        self,
        *,
        run_id: int,
        db: Session,
    ) -> DetectionRunDetailResponse:
        run = db.query(DetectionRun).filter(DetectionRun.id == run_id).first()
        if run is None:
            raise AppException(
                message=f"Detection run {run_id} not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="DETECTION_RUN_NOT_FOUND",
            )
        ds_row = (
            db.query(TrafficDataset.filename, TrafficDataset.deleted_at)
            .filter(TrafficDataset.id == int(run.dataset_id))
            .first()
        )
        ds_filename = (
            f"{ds_row[0]} (Deleted)" if ds_row is not None and ds_row[1] is not None else (str(ds_row[0]) if ds_row is not None else None)
        )
        provenance = (
            db.query(DetectionRunProvenance)
            .filter(DetectionRunProvenance.detection_run_id == int(run.id))
            .first()
        )
        summary_row = _row_to_summary_schema(
            run,
            dataset_filename=str(ds_filename) if ds_filename else None,
            provenance=provenance,
        )
        return DetectionRunDetailResponse(
            run_id=summary_row.run_id,
            dataset_id=summary_row.dataset_id,
            dataset_filename=summary_row.dataset_filename,
            graph_id=summary_row.graph_id,
            preprocessing_run_id=summary_row.preprocessing_run_id,
            run_number=summary_row.run_number,
            status=summary_row.status,
            model=summary_row.model,
            summary=summary_row.summary,
            duration_ms=summary_row.duration_ms,
            bundle_provenance_sha256=summary_row.bundle_provenance_sha256,
            predictions_sha256=summary_row.predictions_sha256,
            alerts_generated_count=summary_row.alerts_generated_count,
            alerts_suppressed_count=summary_row.alerts_suppressed_count,
            error_code=summary_row.error_code,
            error_message=summary_row.error_message,
            created_at=summary_row.created_at,
            completed_at=summary_row.completed_at,
            predictions=None,
        )

    def get_run_predictions(
        self,
        *,
        run_id: int,
        db: Session,
        settings: Settings,
        offset: int = 0,
        limit: int = 100,
        category: PredictionCategoryType | None = None,
        predicted_class: str | None = None,
        sort_by: PredictionSortField = "flow_id",
        sort_order: SortOrder = "asc",
    ) -> FlowPredictionPage:
        run = db.query(DetectionRun).filter(DetectionRun.id == run_id).first()
        if run is None:
            raise AppException(
                message=f"Detection run {run_id} not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="DETECTION_RUN_NOT_FOUND",
            )
        return _read_paginated_predictions(
            run=run,
            settings=settings,
            offset=offset,
            limit=limit,
            category=category,
            predicted_class=predicted_class,
            sort_by=sort_by,
            sort_order=sort_order,
        )

def recover_interrupted_detections(db: Session, settings: Settings) -> dict[str, int]:
    now = datetime.now(UTC)
    interrupted_msg = "Detection execution was interrupted before database completion."

    running_rows = db.query(DetectionRun).filter(DetectionRun.status == "running").all()
    for row in running_rows:
        row.status = "failed"
        row.artifact_dir = None
        row.error_code = "INTERRUPTED_BY_RESTART"
        row.error_message = interrupted_msg
        row.completed_at = now

    if running_rows:
        db.commit()

    completed_rows = db.query(DetectionRun).filter(DetectionRun.status == "completed").all()
    completed_by_id: dict[int, DetectionRun] = {int(r.id): r for r in completed_rows}
    protected_resolved_dirs: set[Path] = set()
    processed_root = Path(settings.processed_data_dir).resolve()
    for row in completed_rows:
        if row.artifact_dir:
            try:
                protected_resolved_dirs.add((processed_root / row.artifact_dir).resolve())
            except OSError:
                continue

    staging_removed = 0
    orphans_removed = 0
    if processed_root.exists() and processed_root.is_dir():
        for dataset_dir in processed_root.glob("dataset_*"):
            if dataset_dir.is_symlink() or not dataset_dir.is_dir():
                continue
            detections_root = dataset_dir / "detections"
            if detections_root.is_symlink() or not detections_root.exists() or not detections_root.is_dir():
                continue

            for entry in list(detections_root.iterdir()):
                if entry.is_symlink() or not entry.is_dir():
                    continue
                name = entry.name
                if name.startswith(_DETECTION_STAGING_PREFIX):
                    cleanup_staging_dir(entry)
                    staging_removed += 1
                    continue

                if name.startswith(_DETECTION_FINAL_PREFIX):
                    if entry.resolve() in protected_resolved_dirs:
                        continue
                    suffix = name[len(_DETECTION_FINAL_PREFIX) :]
                    try:
                        dir_run_id = int(suffix)
                    except ValueError:
                        continue

                    owner = completed_by_id.get(dir_run_id)
                    if owner is not None and owner.artifact_dir:
                        expected_dir = (processed_root / owner.artifact_dir).resolve()
                        if entry.resolve() == expected_dir:
                            continue

                    _safe_remove_detection_dir(entry, detections_root)
                    orphans_removed += 1

    non_completed_run_alerts = int(
        db.query(Alert)
        .join(DetectionRun, Alert.detection_run_id == DetectionRun.id)
        .filter(DetectionRun.status != "completed")
        .count()
    )
    non_completed_run_provs = int(
        db.query(DetectionRunProvenance)
        .join(DetectionRun, DetectionRunProvenance.detection_run_id == DetectionRun.id)
        .filter(DetectionRun.status != "completed")
        .count()
    )
    if non_completed_run_alerts or non_completed_run_provs:
        logger.error(
            "Startup integrity audit detected %s alerts and %s provenance records attached to non-completed DetectionRuns; "
            "preserving records for operator inspection.",
            non_completed_run_alerts,
            non_completed_run_provs,
        )

    if running_rows or staging_removed or orphans_removed:
        logger.warning(
            "Detection startup recovery marked %s interrupted runs failed and cleaned %s staging / %s orphan dirs",
            len(running_rows),
            staging_removed,
            orphans_removed,
        )

    return {
        "runs_recovered": len(running_rows),
        "staging_dirs_removed": staging_removed,
        "orphan_dirs_removed": orphans_removed,
        "non_completed_run_alerts": non_completed_run_alerts,
        "non_completed_run_provenances": non_completed_run_provs,
    }
