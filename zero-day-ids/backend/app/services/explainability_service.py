
from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shap
import torch
from fastapi import status
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.ml.embedding_extractor import extract_edge_embeddings
from app.ml.graph_dataset import load_graph_artifacts, transform_graph_features
from app.ml.pyg_adapter import prepare_pyg_bundle
from app.ml.shap_explainer import (
    EXPLANATION_IMPL_VERSION,
    EXPLANATION_SCHEMA_VERSION,
    BackgroundMode,
    ExplainTargetMode,
    LocalFlowShapResult,
    LocalShapConfig,
    ResolvedExplainTarget,
    explain_flow_prediction,
)
from app.ml.zero_day_detector import predict_stage_a, predict_stage_b
from app.models.detection import DetectionRun
from app.models.traffic import TrafficDataset, TrafficGraph
from app.schemas.detection import PredictionCategoryType
from app.schemas.explainability import (
    ExplainFlowRequest,
    ExplanationCacheMetadataSchema,
    ExplanationModelProvenanceSchema,
    FeatureAttributionSchema,
    FlowExplanationResponse,
    PersistedRunProvenanceSchema,
    SubgraphParitySchema,
)
from app.services.detection_service import (
    PREDICTIONS_ARROW_SCHEMA,
    PREDICTIONS_FILENAME,
    SUMMARY_FILENAME,
    resolve_safe_processed_path,
    validate_graph_resources_preflight,
)
from app.services.model_lifecycle_service import (
    ActiveRuntimeBundle,
    ArtifactFileHashes,
    ModelLifecycleManager,
    RuntimeBundleProvenance,
    RuntimeStateHashes,
    canonical_sha256_json,
    canonicalize_for_provenance,
    compute_bundle_provenance_digest,
    compute_file_sha256,
)

logger = get_logger(__name__)

EXPLANATIONS_SUBDIR = "explanations"
GLOBAL_EXPLANATIONS_SUBDIR = "global"
DATASET_GLOBAL_EXPLANATIONS_SUBDIR = "global_explanations"
CORPUS_GLOBAL_EXPLANATIONS_SUBDIR = "corpus"
_CACHE_TMP_PREFIX = ".tmp_"
_CACHE_IO_STRIPES = tuple(threading.RLock() for _ in range(256))

def _cache_io_lock(cache_key: str) -> threading.RLock:
    idx = hashlib.sha256(cache_key.encode("utf-8")).digest()[0]
    return _CACHE_IO_STRIPES[idx]

def _validate_no_symlinks_under_root(root: Path, target: Path) -> Path:
    resolved_root = root.resolve()
    try:
        rel = target.relative_to(root)
    except ValueError:
        try:
            rel = target.resolve().relative_to(resolved_root)
        except ValueError as exc:
            raise AppException(
                message="Resolved artifact path escapes approved storage root.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_ARTIFACT_PATH",
            ) from exc

    cur = resolved_root
    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise AppException(
                message="Symbolic links are forbidden in artifact and explanation cache paths.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_ARTIFACT_PATH",
            )
    resolved_target = target.resolve()
    if not resolved_target.is_relative_to(resolved_root):
        raise AppException(
            message="Resolved path escapes approved processed_data_dir boundary.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_ARTIFACT_PATH",
        )
    return resolved_target

def _load_and_verify_run_provenance(
    *,
    run: DetectionRun,
    detection_dir: Path,
    processed_root: Path,
) -> PersistedRunProvenanceSchema:
    summary_path = detection_dir / SUMMARY_FILENAME
    resolved_summary = _validate_no_symlinks_under_root(processed_root, summary_path)
    if resolved_summary.parent != detection_dir.resolve() or not resolved_summary.is_file():
        raise AppException(
            message=f"Detection summary artifact missing for run {run.id}.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="DETECTION_ARTIFACT_MISSING",
        )

    try:
        raw_payload = json.loads(resolved_summary.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise AppException(
            message=f"Corrupt detection summary artifact for run {run.id}: {exc}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        ) from exc

    if not isinstance(raw_payload, dict):
        raise AppException(
            message=f"Detection summary JSON for run {run.id} must be a JSON object.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )

    for id_field, expected_id in (
        ("run_id", int(run.id)),
        ("dataset_id", int(run.dataset_id)),
        ("graph_id", int(run.graph_id)),
        ("preprocessing_run_id", int(run.preprocessing_run_id)),
    ):
        raw_val = raw_payload.get(id_field)
        if type(raw_val) is not int or raw_val != expected_id:
            raise AppException(
                message=(
                    f"Detection summary top-level '{id_field}' ({raw_val!r}) disagrees with "
                    f"SQLite DetectionRun {run.id} ({expected_id})."
                ),
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="DETECTION_ARTIFACT_CORRUPT",
            )

    raw_model = raw_payload.get("model")
    if not isinstance(raw_model, dict) or (
        raw_model.get("experiment_id") != run.experiment_id
        or raw_model.get("experiment_name") != run.experiment_name
        or (raw_model.get("lineage_id") or None) != (run.lineage_id or None)
        or (raw_model.get("model_version_id") or None) != (run.model_version_id or None)
        or raw_model.get("inference_mode") != run.inference_mode
        or raw_model.get("zero_day_protocol") != run.zero_day_protocol
        or not isinstance(raw_model.get("threshold"), (int, float))
        or isinstance(raw_model.get("threshold"), bool)
        or not math.isclose(
            float(raw_model["threshold"]),
            float(run.threshold),
            rel_tol=0.0,
            abs_tol=1e-7,
        )
    ):
        raise AppException(
            message=f"Detection summary 'model' metadata disagrees with SQLite DetectionRun {run.id}.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )

    raw_prov = raw_payload.get("provenance")
    if raw_prov is None:
        raise AppException(
            message=(
                f"Detection run {run.id} lacks immutable inference-time model provenance "
                "(legacy pre-M4.3.2 run). Re-run detection to enable explainability."
            ),
            status_code=status.HTTP_409_CONFLICT,
            error_code="EXPLANATION_PROVENANCE_UNAVAILABLE",
        )
    if not isinstance(raw_prov, dict):
        raise AppException(
            message=f"Detection summary provenance for run {run.id} has invalid structure.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )

    required_top = {
        "provenance_version",
        "experiment_id",
        "experiment_name",
        "inference_mode",
        "zero_day_protocol",
        "threshold",
        "checkpoint_filename",
        "artifact_file_hashes",
        "runtime_state_hashes",
        "bundle_provenance_sha256",
    }
    if not required_top.issubset(raw_prov.keys()):
        raise AppException(
            message=(
                f"Detection run {run.id} has incomplete inference-time provenance fields "
                "and cannot be verified safely."
            ),
            status_code=status.HTTP_409_CONFLICT,
            error_code="EXPLANATION_PROVENANCE_UNAVAILABLE",
        )

    try:
        prov = PersistedRunProvenanceSchema.model_validate(raw_prov)
    except ValidationError as exc:
        raise AppException(
            message=f"Corrupt inference provenance in detection_summary.json for run {run.id}: {exc}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        ) from exc

    expected_digest = compute_bundle_provenance_digest(
        provenance_version=prov.provenance_version,
        experiment_id=prov.experiment_id,
        experiment_name=prov.experiment_name,
        lineage_id=prov.lineage_id,
        model_version_id=prov.model_version_id,
        inference_mode=prov.inference_mode,
        zero_day_protocol=prov.zero_day_protocol,
        threshold=float(prov.threshold),
        checkpoint_filename=prov.checkpoint_filename,
        artifact_file_hashes=ArtifactFileHashes(**prov.artifact_file_hashes.model_dump()),
        runtime_state_hashes=RuntimeStateHashes(**prov.runtime_state_hashes.model_dump()),
    )
    if expected_digest != prov.bundle_provenance_sha256:
        raise AppException(
            message=f"Provenance digest mismatch inside detection_summary.json for run {run.id}.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )

    if (
        prov.experiment_id != run.experiment_id
        or prov.experiment_name != run.experiment_name
        or (prov.lineage_id or None) != (run.lineage_id or None)
        or (prov.model_version_id or None) != (run.model_version_id or None)
        or prov.inference_mode != run.inference_mode
        or prov.zero_day_protocol != run.zero_day_protocol
        or not math.isclose(float(prov.threshold), float(run.threshold), rel_tol=0.0, abs_tol=1e-7)
    ):
        raise AppException(
            message=f"Detection summary provenance disagrees with SQLite DetectionRun {run.id} metadata.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )

    return prov

def _verify_snapshot_matches_run_provenance(
    *,
    snapshot: ActiveRuntimeBundle,
    run_prov: PersistedRunProvenanceSchema,
) -> RuntimeBundleProvenance:
    snap_prov = snapshot.bundle_provenance
    if snap_prov is None:
        raise AppException(
            message="Loaded runtime bundle lacks immutable provenance digests.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="EXPLANATION_PROVENANCE_UNAVAILABLE",
        )

    mismatches: list[str] = []
    if snap_prov.experiment_id != run_prov.experiment_id:
        mismatches.append(
            f"experiment_id (active={snap_prov.experiment_id}, run={run_prov.experiment_id})"
        )
    if snap_prov.experiment_name != run_prov.experiment_name:
        mismatches.append("experiment_name")
    if (snap_prov.lineage_id or None) != (run_prov.lineage_id or None):
        mismatches.append(f"lineage_id (active={snap_prov.lineage_id}, run={run_prov.lineage_id})")
    if (snap_prov.model_version_id or None) != (run_prov.model_version_id or None):
        mismatches.append(
            f"model_version_id (active={snap_prov.model_version_id}, run={run_prov.model_version_id})"
        )
    if snap_prov.inference_mode != run_prov.inference_mode:
        mismatches.append(
            f"inference_mode (active={snap_prov.inference_mode}, run={run_prov.inference_mode})"
        )
    if snap_prov.zero_day_protocol != run_prov.zero_day_protocol:
        mismatches.append("zero_day_protocol")
    if not math.isclose(float(snap_prov.threshold), float(run_prov.threshold), rel_tol=0.0, abs_tol=1e-7):
        mismatches.append("threshold")
    if snap_prov.artifact_file_hashes.to_dict() != run_prov.artifact_file_hashes.model_dump():
        mismatches.append("artifact_file_hashes")
    if snap_prov.runtime_state_hashes.to_dict() != run_prov.runtime_state_hashes.model_dump():
        mismatches.append("runtime_state_hashes")
    if snap_prov.bundle_provenance_sha256 != run_prov.bundle_provenance_sha256:
        mismatches.append("bundle_provenance_sha256")

    if mismatches:
        raise AppException(
            message=(
                "Active runtime model does not match the model that generated this detection run "
                f"({', '.join(mismatches)}). Load the matching baseline or lineage version before computing "
                "new explanations, or use GET to retrieve an existing cached historical explanation."
            ),
            status_code=status.HTTP_409_CONFLICT,
            error_code="EXPLANATION_MODEL_MISMATCH",
            details={"mismatched_fields": mismatches},
        )
    return snap_prov

def _resolve_effective_option_values(
    *,
    nsamples: int | None,
    seed: int | None,
    settings: Settings,
) -> tuple[int, int]:
    eff_nsamples = int(nsamples) if nsamples is not None else int(settings.default_explanation_nsamples)
    eff_seed = int(seed) if seed is not None else int(settings.default_explanation_seed)
    return eff_nsamples, eff_seed

def _validate_request_option_values(
    *,
    background_mode: BackgroundMode,
    reference_dataset_id: int | None,
    reference_graph_id: int | None,
    nsamples: int | None,
    seed: int | None,
    settings: Settings,
) -> tuple[int, int]:
    eff_nsamples, eff_seed = _resolve_effective_option_values(
        nsamples=nsamples,
        seed=seed,
        settings=settings,
    )
    if eff_nsamples > int(settings.max_explanation_nsamples):
        raise AppException(
            message=(
                f"Requested nsamples={eff_nsamples} exceeds configured limit "
                f"max_explanation_nsamples={settings.max_explanation_nsamples}."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_EXPLANATION_REQUEST",
        )
    if background_mode == "reference_dataset":
        if reference_dataset_id is None and reference_graph_id is None:
            raise AppException(
                message=(
                    "reference_dataset_id or reference_graph_id is required when "
                    "background_mode='reference_dataset'."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="MISSING_BACKGROUND_REFERENCE",
            )
    else:
        if reference_dataset_id is not None or reference_graph_id is not None:
            raise AppException(
                message=(
                    "reference_dataset_id and reference_graph_id are only valid when "
                    "background_mode='reference_dataset'."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_EXPLANATION_REQUEST",
            )
    return eff_nsamples, eff_seed

def _resolve_effective_params(
    *,
    request: ExplainFlowRequest,
    settings: Settings,
) -> tuple[int, int]:
    return _resolve_effective_option_values(
        nsamples=request.nsamples,
        seed=request.seed,
        settings=settings,
    )

def _validate_request_options(
    *,
    request: ExplainFlowRequest,
    settings: Settings,
) -> tuple[int, int]:
    return _validate_request_option_values(
        background_mode=request.background_mode,
        reference_dataset_id=request.reference_dataset_id,
        reference_graph_id=request.reference_graph_id,
        nsamples=request.nsamples,
        seed=request.seed,
        settings=settings,
    )

def _lookup_prediction_row(
    *,
    detection_dir: Path,
    processed_root: Path,
    run_id: int,
    flow_id: int,
) -> tuple[dict[str, Any], str]:
    pred_path = _validate_no_symlinks_under_root(
        processed_root,
        detection_dir / PREDICTIONS_FILENAME,
    )
    if pred_path.parent != detection_dir.resolve() or not pred_path.is_file():
        raise AppException(
            message=f"Predictions artifact is missing for detection run {run_id}.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="DETECTION_ARTIFACT_MISSING",
        )

    try:
        schema = pq.read_schema(pred_path)
    except (OSError, pa.ArrowInvalid) as exc:
        raise AppException(
            message=f"Corrupt predictions artifact for detection run {run_id}: {exc}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        ) from exc

    if not schema.equals(PREDICTIONS_ARROW_SCHEMA, check_metadata=False):
        raise AppException(
            message=f"Predictions Parquet schema mismatch for detection run {run_id}.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )

    predictions_sha256, _ = compute_file_sha256(pred_path)

    try:
        filtered = pq.read_table(pred_path, filters=[("flow_id", "=", int(flow_id))])
    except (OSError, pa.ArrowInvalid) as exc:
        raise AppException(
            message=f"Failed reading predictions for detection run {run_id}: {exc}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        ) from exc

    if filtered.num_rows == 0:
        raise AppException(
            message=f"Target flow_id {flow_id} was not found in detection run {run_id}.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="FLOW_NOT_FOUND",
        )
    if filtered.num_rows > 1:
        raise AppException(
            message=f"Duplicate flow_id {flow_id} records detected in predictions for run {run_id}.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )

    records = filtered.to_pylist()
    row = records[0]
    cat = row.get("category")
    if cat not in {"NORMAL", "KNOWN_ATTACK", "UNKNOWN", "NOVEL_ATTACK"}:
        raise AppException(
            message=f"Invalid category '{cat}' recorded for flow_id={flow_id} in run {run_id}.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        )
    return row, predictions_sha256

def _resolve_target_mode_for_category(
    *,
    requested_mode: ExplainTargetMode,
    category: PredictionCategoryType,
) -> ResolvedExplainTarget:
    if requested_mode == "auto":
        return "unknown_rejection_deficit" if category == "UNKNOWN" else "predicted_similarity"
    if category == "UNKNOWN" and requested_mode != "unknown_rejection_deficit":
        raise AppException(
            message=(
                f"target_mode='{requested_mode}' requires a predicted class, but flow was rejected "
                "as UNKNOWN. Use 'auto' or 'unknown_rejection_deficit'."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_EXPLANATION_TARGET",
        )
    if requested_mode == "attack_vs_normal_margin" and category not in {
        "KNOWN_ATTACK",
        "NOVEL_ATTACK",
    }:
        raise AppException(
            message="target_mode='attack_vs_normal_margin' applies only to attack predictions.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_EXPLANATION_TARGET",
        )
    return requested_mode

def _resolve_reference_graph_options(
    *,
    background_mode: BackgroundMode,
    reference_dataset_id: int | None,
    reference_graph_id: int | None,
    run: DetectionRun,
    primary_graph: TrafficGraph,
    settings: Settings,
    db: Session,
    processed_root: Path,
) -> tuple[TrafficGraph | None, Path | None, str | None, bool]:
    if background_mode != "reference_dataset":
        return None, None, None, False

    if reference_graph_id is not None:
        query = db.query(TrafficGraph).filter(TrafficGraph.id == int(reference_graph_id))
        if reference_dataset_id is not None:
            query = query.filter(TrafficGraph.dataset_id == int(reference_dataset_id))
        ref_graph = query.first()
        if ref_graph is None:
            raise AppException(
                message=(
                    f"Reference graph {reference_graph_id} not found"
                    + (
                        f" for dataset {reference_dataset_id}."
                        if reference_dataset_id is not None
                        else "."
                    )
                ),
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="GRAPH_NOT_FOUND",
            )
    else:
        assert reference_dataset_id is not None
        dataset = (
            db.query(TrafficDataset)
            .filter(TrafficDataset.id == int(reference_dataset_id))
            .first()
        )
        if dataset is None:
            raise AppException(
                message=f"Reference dataset {reference_dataset_id} not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="DATASET_NOT_FOUND",
            )
        ref_graph = (
            db.query(TrafficGraph)
            .filter(
                TrafficGraph.dataset_id == int(reference_dataset_id),
                TrafficGraph.status == "completed",
            )
            .order_by(TrafficGraph.graph_number.desc(), TrafficGraph.id.desc())
            .first()
        )
        if ref_graph is None:
            raise AppException(
                message=(
                    f"No completed graph is available for reference dataset "
                    f"{reference_dataset_id}."
                ),
                status_code=status.HTTP_409_CONFLICT,
                error_code="GRAPH_NOT_READY",
            )

    if ref_graph.status != "completed":
        raise AppException(
            message=f"Reference graph {ref_graph.id} is not completed (status='{ref_graph.status}').",
            status_code=status.HTTP_409_CONFLICT,
            error_code="GRAPH_NOT_READY",
        )

    ref_raw_rel = ref_graph.artifact_dir
    if ref_raw_rel and not Path(ref_raw_rel).is_absolute():
        _validate_no_symlinks_under_root(processed_root, processed_root / ref_raw_rel)
    ref_graph_dir = resolve_safe_processed_path(processed_root, ref_graph.artifact_dir)
    _validate_no_symlinks_under_root(processed_root, ref_graph_dir)
    validate_graph_resources_preflight(
        graph_rec=ref_graph,
        graph_dir=ref_graph_dir,
        settings=settings,
    )
    ref_nodes_sha, _ = compute_file_sha256(
        _validate_no_symlinks_under_root(processed_root, ref_graph_dir / "nodes.parquet")
    )
    ref_edges_sha, _ = compute_file_sha256(
        _validate_no_symlinks_under_root(processed_root, ref_graph_dir / "edges.parquet")
    )
    ref_sha = canonical_sha256_json({"nodes_sha256": ref_nodes_sha, "edges_sha256": ref_edges_sha})
    same_dataset = (
        int(ref_graph.id) == int(primary_graph.id)
        or int(ref_graph.dataset_id) == int(run.dataset_id)
    )
    return ref_graph, ref_graph_dir, ref_sha, same_dataset

def _resolve_reference_graph(
    *,
    request: ExplainFlowRequest,
    run: DetectionRun,
    primary_graph: TrafficGraph,
    settings: Settings,
    db: Session,
    processed_root: Path,
) -> tuple[TrafficGraph | None, Path | None, str | None, bool]:
    return _resolve_reference_graph_options(
        background_mode=request.background_mode,
        reference_dataset_id=request.reference_dataset_id,
        reference_graph_id=request.reference_graph_id,
        run=run,
        primary_graph=primary_graph,
        settings=settings,
        db=db,
        processed_root=processed_root,
    )

def _compute_cache_key_and_provenance_digest(
    *,
    run: DetectionRun,
    flow_id: int,
    run_prov: PersistedRunProvenanceSchema,
    graph_artifacts_sha256: str,
    predictions_sha256: str,
    resolved_target: ResolvedExplainTarget,
    requested_target_mode: ExplainTargetMode,
    background_mode: BackgroundMode,
    ref_dataset_id: int | None,
    ref_graph_id: int | None,
    ref_graph_sha256: str | None,
    max_background_samples: int,
    nsamples: int,
    seed: int,
    l1_reg_used: str,
    settings: Settings,
) -> tuple[str, str, str]:
    shap_engine_version = str(getattr(shap, "__version__", "unknown"))
    config_block = {
        "requested_target_mode": requested_target_mode,
        "explained_target": resolved_target,
        "background_mode": background_mode,
        "reference_dataset_id": ref_dataset_id,
        "reference_graph_id": ref_graph_id,
        "max_background_samples": int(max_background_samples),
        "nsamples": int(nsamples),
        "seed": int(seed),
        "l1_reg_used": str(l1_reg_used),
        "embedding_atol": float(settings.explanation_embedding_atol),
        "similarity_atol": float(settings.explanation_similarity_atol),
        "max_subgraph_nodes": int(settings.max_explanation_subgraph_nodes),
        "max_subgraph_edges": int(settings.max_explanation_subgraph_edges),
        "eval_batch_size": int(settings.explanation_eval_batch_size),
        "batch_edge_budget": int(settings.explanation_batch_edge_budget),
        "impl_version": EXPLANATION_IMPL_VERSION,
    }
    artifacts_block = {
        "graph_artifacts_sha256": graph_artifacts_sha256,
        "predictions_sha256": predictions_sha256,
        "reference_graph_artifacts_sha256": ref_graph_sha256,
    }
    key_payload = {
        "schema_version": EXPLANATION_SCHEMA_VERSION,
        "shap_engine_version": shap_engine_version,
        "run_id": int(run.id),
        "dataset_id": int(run.dataset_id),
        "graph_id": int(run.graph_id),
        "preprocessing_run_id": int(run.preprocessing_run_id),
        "flow_id": int(flow_id),
        "model_provenance": run_prov.model_dump(mode="json"),
        "artifacts": artifacts_block,
        "config": config_block,
    }
    cache_key = canonical_sha256_json(key_payload)
    provenance_digest = canonical_sha256_json(
        {
            "cache_key": cache_key,
            "schema_version": EXPLANATION_SCHEMA_VERSION,
            "shap_engine_version": shap_engine_version,
            "run_id": int(run.id),
            "flow_id": int(flow_id),
            "model_provenance": run_prov.model_dump(mode="json"),
            "artifacts": artifacts_block,
            "config": config_block,
        }
    )
    return cache_key, provenance_digest, shap_engine_version

def compute_canonical_payload_sha256(model_obj: Any, *, context: str = "explanation_payload") -> str:
    dumped = model_obj.model_dump(mode="python")
    cache_block = dumped.get("cache")
    if isinstance(cache_block, dict):
        cache_block.pop("payload_sha256", None)
    return canonical_sha256_json(canonicalize_for_provenance(dumped, context=context))

def compute_explanation_payload_sha256(response: FlowExplanationResponse) -> str:
    return compute_canonical_payload_sha256(response, context="explanation_payload")

def _validate_cached_response(
    *,
    payload_text: str,
    run: DetectionRun,
    flow_id: int,
    run_prov: PersistedRunProvenanceSchema,
    expected_cache_key: str,
    expected_provenance_digest: str,
    expected_shap_engine_version: str,
    expected_graph_sha256: str,
    expected_predictions_sha256: str,
    expected_ref_graph_sha256: str | None,
    expected_category: PredictionCategoryType,
    expected_predicted_class: str | None,
    requested_target_mode: ExplainTargetMode,
    resolved_target: ResolvedExplainTarget,
    background_mode: BackgroundMode,
    ref_dataset_id: int | None,
    ref_graph_id: int | None,
    max_background_samples: int,
    nsamples: int,
    seed: int,
    l1_reg_used: str,
) -> FlowExplanationResponse | None:
    try:
        cached = FlowExplanationResponse.model_validate_json(payload_text)
    except (ValidationError, ValueError):
        return None

    computed_payload_sha256 = compute_explanation_payload_sha256(cached)

    checks = (
        cached.run_id == int(run.id),
        cached.dataset_id == int(run.dataset_id),
        cached.graph_id == int(run.graph_id),
        cached.preprocessing_run_id == int(run.preprocessing_run_id),
        cached.flow_id == int(flow_id),
        cached.category == expected_category,
        cached.predicted_class == expected_predicted_class,
        cached.parity.passed is True,
        cached.cache.cache_hit is False,
        cached.cache.cache_key == expected_cache_key,
        cached.cache.provenance_digest == expected_provenance_digest,
        cached.cache.payload_sha256 == computed_payload_sha256,
        cached.cache.schema_version == EXPLANATION_SCHEMA_VERSION,
        cached.cache.shap_engine_version == expected_shap_engine_version,
        cached.cache.graph_artifacts_sha256 == expected_graph_sha256,
        cached.cache.predictions_sha256 == expected_predictions_sha256,
        cached.cache.reference_graph_artifacts_sha256 == expected_ref_graph_sha256,
        cached.model.experiment_id == run_prov.experiment_id,
        cached.model.experiment_name == run_prov.experiment_name,
        (cached.model.lineage_id or None) == (run_prov.lineage_id or None),
        (cached.model.model_version_id or None) == (run_prov.model_version_id or None),
        cached.model.inference_mode == run_prov.inference_mode,
        cached.model.zero_day_protocol == run_prov.zero_day_protocol,
        cached.model.checkpoint_filename == run_prov.checkpoint_filename,
        cached.model.artifact_file_hashes.model_dump() == run_prov.artifact_file_hashes.model_dump(),
        cached.model.runtime_state_hashes.model_dump() == run_prov.runtime_state_hashes.model_dump(),
        cached.model.bundle_provenance_sha256 == run_prov.bundle_provenance_sha256,
        cached.requested_target_mode == requested_target_mode,
        cached.explained_target == resolved_target,
        cached.background_mode == background_mode,
        cached.reference_dataset_id == ref_dataset_id,
        cached.reference_graph_id == ref_graph_id,
        cached.max_background_samples == int(max_background_samples),
        cached.nsamples == int(nsamples),
        cached.seed == int(seed),
        cached.l1_reg_used == str(l1_reg_used),
    )
    if not all(checks):
        return None

    return cached.model_copy(
        update={
            "cache": cached.cache.model_copy(update={"cache_hit": True}),
        }
    )

def _read_cache_entry_readonly(
    *,
    explanations_dir: Path,
    processed_root: Path,
    run: DetectionRun,
    flow_id: int,
    run_prov: PersistedRunProvenanceSchema,
    cache_key: str,
    provenance_digest: str,
    shap_engine_version: str,
    graph_artifacts_sha256: str,
    predictions_sha256: str,
    ref_graph_sha256: str | None,
    expected_category: PredictionCategoryType,
    expected_predicted_class: str | None,
    requested_target_mode: ExplainTargetMode,
    resolved_target: ResolvedExplainTarget,
    background_mode: BackgroundMode,
    ref_dataset_id: int | None,
    ref_graph_id: int | None,
    max_background_samples: int,
    nsamples: int,
    seed: int,
    l1_reg_used: str,
) -> tuple[FlowExplanationResponse | None, bool]:
    with _cache_io_lock(cache_key):
        if explanations_dir.exists() or explanations_dir.is_symlink():
            if explanations_dir.is_symlink() or not explanations_dir.is_dir():
                raise AppException(
                    message="Explanation cache directory path is invalid or a symbolic link.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="INVALID_ARTIFACT_PATH",
                )
            _validate_no_symlinks_under_root(processed_root, explanations_dir)
        else:
            return None, False

        cache_file = explanations_dir / f"{cache_key}.json"
        _validate_no_symlinks_under_root(processed_root, cache_file)
        if not cache_file.exists():
            return None, False
        if not cache_file.is_file():
            raise AppException(
                message="Explanation cache entry path is not a regular file.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_ARTIFACT_PATH",
            )

        try:
            raw_text = cache_file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning(
                "Unreadable explanation cache entry for run=%s flow=%s key=%s: %s",
                run.id,
                flow_id,
                cache_key,
                exc,
            )
            return None, True

    validated = _validate_cached_response(
        payload_text=raw_text,
        run=run,
        flow_id=flow_id,
        run_prov=run_prov,
        expected_cache_key=cache_key,
        expected_provenance_digest=provenance_digest,
        expected_shap_engine_version=shap_engine_version,
        expected_graph_sha256=graph_artifacts_sha256,
        expected_predictions_sha256=predictions_sha256,
        expected_ref_graph_sha256=ref_graph_sha256,
        expected_category=expected_category,
        expected_predicted_class=expected_predicted_class,
        requested_target_mode=requested_target_mode,
        resolved_target=resolved_target,
        background_mode=background_mode,
        ref_dataset_id=ref_dataset_id,
        ref_graph_id=ref_graph_id,
        max_background_samples=max_background_samples,
        nsamples=nsamples,
        seed=seed,
        l1_reg_used=l1_reg_used,
    )
    if validated is None:
        logger.warning(
            "Ignoring corrupt or provenance-mismatched cache file for run=%s flow=%s key=%s",
            run.id,
            flow_id,
            cache_key,
        )
        return None, True
    return validated, False

def _quarantine_corrupt_cache_file(
    *,
    explanations_dir: Path,
    processed_root: Path,
    cache_key: str,
) -> None:
    with _cache_io_lock(cache_key):
        cache_file = _validate_no_symlinks_under_root(
            processed_root,
            explanations_dir / f"{cache_key}.json",
        )
        resolved_exp_dir = _validate_no_symlinks_under_root(processed_root, explanations_dir)
        if cache_file.parent != resolved_exp_dir:
            raise AppException(
                message="Refused deleting cache entry outside explanation directory.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_ARTIFACT_PATH",
            )
        if cache_file.is_symlink():
            raise AppException(
                message="Refused deleting symbolic link cache entry.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_ARTIFACT_PATH",
            )
        if cache_file.exists() and cache_file.is_file():
            cache_file.unlink(missing_ok=True)

def _atomic_write_json_file(
    *,
    target_dir: Path,
    processed_root: Path,
    cache_key: str,
    serialized_json: str,
    tmp_prefix: str = _CACHE_TMP_PREFIX,
) -> None:
    with _cache_io_lock(cache_key):
        resolved_dir = _validate_no_symlinks_under_root(processed_root, target_dir)
        if resolved_dir.exists():
            if resolved_dir.is_symlink() or not resolved_dir.is_dir():
                raise AppException(
                    message="Explanation cache directory is invalid or a symbolic link.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="INVALID_ARTIFACT_PATH",
                )
        else:
            resolved_dir.mkdir(parents=True, exist_ok=True)
            resolved_dir = _validate_no_symlinks_under_root(processed_root, resolved_dir)

        final_path = _validate_no_symlinks_under_root(
            processed_root, resolved_dir / f"{cache_key}.json"
        )
        tmp_path = resolved_dir / f"{tmp_prefix}{cache_key}_{uuid.uuid4().hex[:8]}.json"
        if tmp_path.is_symlink():
            raise AppException(
                message="Temporary explanation cache path cannot be a symbolic link.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_ARTIFACT_PATH",
            )

        try:
            with tmp_path.open("w", encoding="utf-8") as fh:
                fh.write(serialized_json)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, final_path)
        finally:
            if tmp_path.exists() and tmp_path.is_file() and not tmp_path.is_symlink():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

def _atomic_write_cached_response(
    *,
    explanations_dir: Path,
    processed_root: Path,
    cache_key: str,
    response: FlowExplanationResponse,
) -> None:
    _atomic_write_json_file(
        target_dir=explanations_dir,
        processed_root=processed_root,
        cache_key=cache_key,
        serialized_json=response.model_dump_json(indent=2),
    )

def _finalize_response_payload_digest(draft: FlowExplanationResponse) -> FlowExplanationResponse:
    normalized = FlowExplanationResponse.model_validate_json(draft.model_dump_json())
    payload_sha256 = compute_explanation_payload_sha256(normalized)
    return normalized.model_copy(
        update={
            "cache": normalized.cache.model_copy(update={"payload_sha256": payload_sha256}),
        }
    )

def _build_flow_explanation_response(
    *,
    shap_res: LocalFlowShapResult,
    run: DetectionRun,
    run_prov: PersistedRunProvenanceSchema,
    requested_target_mode: ExplainTargetMode,
    ref_dataset_id: int | None,
    ref_graph_id: int | None,
    max_background_samples: int,
    cache_key: str,
    provenance_digest: str,
    shap_engine_version: str,
    graph_artifacts_sha256: str,
    predictions_sha256: str,
    ref_graph_sha256: str | None,
) -> FlowExplanationResponse:
    p = shap_res.parity_report
    draft = FlowExplanationResponse(
        run_id=int(run.id),
        dataset_id=int(run.dataset_id),
        graph_id=int(run.graph_id),
        preprocessing_run_id=int(run.preprocessing_run_id),
        flow_id=int(shap_res.flow_id),
        edge_id=int(shap_res.edge_id),
        src_ip=shap_res.src_ip,
        dst_ip=shap_res.dst_ip,
        src_port=int(shap_res.src_port),
        dst_port=int(shap_res.dst_port),
        protocol=shap_res.protocol,
        category=shap_res.category,
        predicted_class=shap_res.predicted_class,
        nearest_prototype_class=shap_res.nearest_prototype_class,
        nearest_rejected_prototype=shap_res.nearest_rejected_prototype,
        max_similarity=float(shap_res.max_similarity),
        threshold=float(shap_res.threshold),
        decision_margin=float(shap_res.decision_margin),
        class_similarities={str(k): float(v) for k, v in shap_res.class_similarities.items()},
        requested_target_mode=requested_target_mode,
        explained_target=shap_res.explained_target,
        target_class=shap_res.target_class,
        base_value=float(shap_res.base_value),
        explained_score=float(shap_res.explained_score),
        reconstruction_error=float(shap_res.reconstruction_error),
        background_mode=shap_res.background_mode,
        is_synthetic_baseline=bool(shap_res.is_synthetic_baseline),
        background_description=shap_res.background_description,
        background_sample_count=int(shap_res.background_sample_count),
        reference_dataset_id=ref_dataset_id,
        reference_graph_id=ref_graph_id,
        max_background_samples=int(max_background_samples),
        nsamples=int(shap_res.nsamples),
        seed=int(shap_res.seed),
        l1_reg_used=shap_res.l1_reg_used,
        subgraph_nodes=int(shap_res.subgraph_nodes),
        subgraph_edges=int(shap_res.subgraph_edges),
        subgraph_hops=int(shap_res.subgraph_hops),
        is_self_loop=bool(shap_res.is_self_loop),
        parity=SubgraphParitySchema(
            passed=bool(p.passed),
            embedding_max_abs_diff=float(p.embedding_max_abs_diff),
            similarity_max_abs_diff=float(p.similarity_max_abs_diff),
            full_category=p.full_category,
            sub_category=p.sub_category,
            full_predicted_class=p.full_predicted_class,
            sub_predicted_class=p.sub_predicted_class,
            full_max_similarity=float(p.full_max_similarity),
            sub_max_similarity=float(p.sub_max_similarity),
            full_class_similarities={
                str(k): float(v) for k, v in p.full_class_similarities.items()
            },
            sub_class_similarities={str(k): float(v) for k, v in p.sub_class_similarities.items()},
            threshold=float(p.threshold),
            rejected_as_unknown=bool(p.rejected_as_unknown),
        ),
        attributions=[
            FeatureAttributionSchema(
                feature_index=int(a.feature_index),
                feature_name=a.feature_name,
                display_name=a.display_name,
                group=a.group,
                raw_value=a.raw_value,
                scaled_value=float(a.scaled_value),
                baseline_scaled_value=float(a.baseline_scaled_value),
                shap_value=float(a.shap_value),
                abs_shap_value=float(a.abs_shap_value),
            )
            for a in shap_res.attributions
        ],
        group_totals={str(k): float(v) for k, v in shap_res.group_totals.items()},
        limitations=list(shap_res.limitations),
        duration_ms=float(shap_res.duration_ms),
        model=ExplanationModelProvenanceSchema(
            provenance_version=run_prov.provenance_version,
            experiment_id=run_prov.experiment_id,
            experiment_name=run_prov.experiment_name,
            lineage_id=run_prov.lineage_id,
            model_version_id=run_prov.model_version_id,
            inference_mode=run_prov.inference_mode,
            zero_day_protocol=run_prov.zero_day_protocol,
            checkpoint_filename=run_prov.checkpoint_filename,
            artifact_file_hashes=run_prov.artifact_file_hashes,
            runtime_state_hashes=run_prov.runtime_state_hashes,
            bundle_provenance_sha256=run_prov.bundle_provenance_sha256,
        ),
        cache=ExplanationCacheMetadataSchema(
            cache_hit=False,
            cache_key=cache_key,
            provenance_digest=provenance_digest,
            payload_sha256="0" * 64,
            schema_version=EXPLANATION_SCHEMA_VERSION,
            shap_engine_version=shap_engine_version,
            computed_at=datetime.now(UTC),
            graph_artifacts_sha256=graph_artifacts_sha256,
            predictions_sha256=predictions_sha256,
            reference_graph_artifacts_sha256=ref_graph_sha256,
        ),
    )
    return _finalize_response_payload_digest(draft)

class ExplainabilityService:

    def _prepare_context(
        self,
        *,
        run_id: int,
        flow_id: int,
        request: ExplainFlowRequest,
        settings: Settings,
        db: Session,
    ) -> dict[str, Any]:
        nsamples, seed = _validate_request_options(request=request, settings=settings)

        run = db.query(DetectionRun).filter(DetectionRun.id == int(run_id)).first()
        if run is None:
            raise AppException(
                message=f"Detection run {run_id} not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="DETECTION_RUN_NOT_FOUND",
            )
        if run.status != "completed":
            raise AppException(
                message=f"Detection run {run.id} is not completed (status='{run.status}').",
                status_code=status.HTTP_409_CONFLICT,
                error_code="DETECTION_RUN_NOT_COMPLETED",
            )

        graph_rec = (
            db.query(TrafficGraph)
            .filter(
                TrafficGraph.id == int(run.graph_id),
                TrafficGraph.dataset_id == int(run.dataset_id),
            )
            .first()
        )
        if graph_rec is None:
            raise AppException(
                message=f"Graph {run.graph_id} not found for detection run {run.id}.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="GRAPH_NOT_FOUND",
            )
        if graph_rec.status != "completed":
            raise AppException(
                message=f"Graph {graph_rec.id} is not completed (status='{graph_rec.status}').",
                status_code=status.HTTP_409_CONFLICT,
                error_code="GRAPH_NOT_READY",
            )

        processed_root = Path(settings.processed_data_dir).resolve()
        if run.artifact_dir and not Path(run.artifact_dir).is_absolute():
            _validate_no_symlinks_under_root(processed_root, processed_root / run.artifact_dir)
        detection_dir = resolve_safe_processed_path(processed_root, run.artifact_dir)
        _validate_no_symlinks_under_root(processed_root, detection_dir)

        if graph_rec.artifact_dir and not Path(graph_rec.artifact_dir).is_absolute():
            _validate_no_symlinks_under_root(
                processed_root, processed_root / graph_rec.artifact_dir
            )
        graph_dir = resolve_safe_processed_path(processed_root, graph_rec.artifact_dir)
        _validate_no_symlinks_under_root(processed_root, graph_dir)
        validate_graph_resources_preflight(
            graph_rec=graph_rec,
            graph_dir=graph_dir,
            settings=settings,
        )

        run_prov = _load_and_verify_run_provenance(
            run=run,
            detection_dir=detection_dir,
            processed_root=processed_root,
        )
        pred_row, predictions_sha256 = _lookup_prediction_row(
            detection_dir=detection_dir,
            processed_root=processed_root,
            run_id=int(run.id),
            flow_id=int(flow_id),
        )
        pred_cat: PredictionCategoryType = pred_row["category"]
        resolved_target = _resolve_target_mode_for_category(
            requested_mode=request.target_mode,
            category=pred_cat,
        )

        nodes_sha, _ = compute_file_sha256(
            _validate_no_symlinks_under_root(processed_root, graph_dir / "nodes.parquet")
        )
        edges_sha, _ = compute_file_sha256(
            _validate_no_symlinks_under_root(processed_root, graph_dir / "edges.parquet")
        )
        graph_artifacts_sha256 = canonical_sha256_json(
            {"nodes_sha256": nodes_sha, "edges_sha256": edges_sha}
        )

        ref_graph, ref_graph_dir, ref_graph_sha256, reference_same_dataset = _resolve_reference_graph(
            request=request,
            run=run,
            primary_graph=graph_rec,
            settings=settings,
            db=db,
            processed_root=processed_root,
        )
        ref_dataset_id = int(ref_graph.dataset_id) if ref_graph is not None else None
        ref_graph_id = int(ref_graph.id) if ref_graph is not None else None

        l1_reg_used = "False"
        cache_key, provenance_digest, shap_engine_version = (
            _compute_cache_key_and_provenance_digest(
                run=run,
                flow_id=int(flow_id),
                run_prov=run_prov,
                graph_artifacts_sha256=graph_artifacts_sha256,
                predictions_sha256=predictions_sha256,
                resolved_target=resolved_target,
                requested_target_mode=request.target_mode,
                background_mode=request.background_mode,
                ref_dataset_id=ref_dataset_id,
                ref_graph_id=ref_graph_id,
                ref_graph_sha256=ref_graph_sha256,
                max_background_samples=request.max_background_samples,
                nsamples=nsamples,
                seed=seed,
                l1_reg_used=l1_reg_used,
                settings=settings,
            )
        )

        return {
            "run": run,
            "graph_rec": graph_rec,
            "processed_root": processed_root,
            "detection_dir": detection_dir,
            "explanations_dir": detection_dir / EXPLANATIONS_SUBDIR,
            "graph_dir": graph_dir,
            "run_prov": run_prov,
            "pred_row": pred_row,
            "resolved_target": resolved_target,
            "graph_artifacts_sha256": graph_artifacts_sha256,
            "predictions_sha256": predictions_sha256,
            "ref_graph_dir": ref_graph_dir,
            "ref_dataset_id": ref_dataset_id,
            "ref_graph_id": ref_graph_id,
            "ref_graph_sha256": ref_graph_sha256,
            "reference_same_dataset": reference_same_dataset,
            "nsamples": nsamples,
            "seed": seed,
            "l1_reg_used": l1_reg_used,
            "cache_key": cache_key,
            "provenance_digest": provenance_digest,
            "shap_engine_version": shap_engine_version,
        }

    def _lookup_valid_cache(
        self,
        *,
        ctx: dict[str, Any],
        flow_id: int,
        request: ExplainFlowRequest,
    ) -> tuple[FlowExplanationResponse | None, bool]:
        pred_row = ctx["pred_row"]
        raw_pred_cls = pred_row.get("predicted_class")
        return _read_cache_entry_readonly(
            explanations_dir=ctx["explanations_dir"],
            processed_root=ctx["processed_root"],
            run=ctx["run"],
            flow_id=int(flow_id),
            run_prov=ctx["run_prov"],
            cache_key=ctx["cache_key"],
            provenance_digest=ctx["provenance_digest"],
            shap_engine_version=ctx["shap_engine_version"],
            graph_artifacts_sha256=ctx["graph_artifacts_sha256"],
            predictions_sha256=ctx["predictions_sha256"],
            ref_graph_sha256=ctx["ref_graph_sha256"],
            expected_category=str(pred_row["category"]),
            expected_predicted_class=(
                None if raw_pred_cls is None else str(raw_pred_cls)
            ),
            requested_target_mode=request.target_mode,
            resolved_target=ctx["resolved_target"],
            background_mode=request.background_mode,
            ref_dataset_id=ctx["ref_dataset_id"],
            ref_graph_id=ctx["ref_graph_id"],
            max_background_samples=request.max_background_samples,
            nsamples=ctx["nsamples"],
            seed=ctx["seed"],
            l1_reg_used=ctx["l1_reg_used"],
        )

    def get_cached_explanation(
        self,
        *,
        run_id: int,
        flow_id: int,
        request: ExplainFlowRequest,
        settings: Settings,
        db: Session,
    ) -> FlowExplanationResponse:
        ctx = self._prepare_context(
            run_id=run_id,
            flow_id=flow_id,
            request=request,
            settings=settings,
            db=db,
        )
        cached, _ = self._lookup_valid_cache(
            ctx=ctx,
            flow_id=int(flow_id),
            request=request,
        )
        if cached is None:
            raise AppException(
                message=(
                    f"No valid cached explanation exists for run {run_id}, flow {flow_id} under the "
                    "requested configuration."
                ),
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="EXPLANATION_NOT_FOUND",
            )
        return cached

    def explain_flow(
        self,
        *,
        run_id: int,
        flow_id: int,
        request: ExplainFlowRequest,
        settings: Settings,
        db: Session,
        lifecycle_manager: ModelLifecycleManager,
    ) -> FlowExplanationResponse:
        _validate_request_options(request=request, settings=settings)

        snapshot = lifecycle_manager.require_active_snapshot()

        ctx = self._prepare_context(
            run_id=run_id,
            flow_id=flow_id,
            request=request,
            settings=settings,
            db=db,
        )
        _verify_snapshot_matches_run_provenance(
            snapshot=snapshot,
            run_prov=ctx["run_prov"],
        )

        if request.use_cache and not request.force_recompute:
            cached, _ = self._lookup_valid_cache(
                ctx=ctx,
                flow_id=int(flow_id),
                request=request,
            )
            if cached is not None:
                return cached

        with lifecycle_manager.acquire_explanation_slot(settings.max_concurrent_explanations):
            if request.use_cache and not request.force_recompute:
                with _cache_io_lock(ctx["cache_key"]):
                    cached, had_corrupt = self._lookup_valid_cache(
                        ctx=ctx,
                        flow_id=int(flow_id),
                        request=request,
                    )
                    if cached is not None:
                        return cached
                    if had_corrupt:
                        _quarantine_corrupt_cache_file(
                            explanations_dir=ctx["explanations_dir"],
                            processed_root=ctx["processed_root"],
                            cache_key=ctx["cache_key"],
                        )

            artifacts = load_graph_artifacts(ctx["graph_dir"])
            reference_artifacts = (
                load_graph_artifacts(ctx["ref_graph_dir"])
                if ctx["ref_graph_dir"] is not None
                else None
            )

            prepared_full = transform_graph_features(artifacts, snapshot.baseline.preprocessor)
            bundle_full = prepare_pyg_bundle(prepared_full)
            extracted_full = extract_edge_embeddings(
                snapshot.baseline.encoder,
                bundle_full,
                device="cpu",
                checkpoint_metadata=snapshot.baseline.checkpoint_payload,
            )

            flow_series = artifacts.edge_traceability["flow_id"].astype(np.int64).to_numpy()
            matches = np.flatnonzero(flow_series == int(flow_id))
            if len(matches) == 0:
                raise AppException(
                    message=f"Target flow_id {flow_id} was not found in graph artifacts.",
                    status_code=status.HTTP_404_NOT_FOUND,
                    error_code="FLOW_NOT_FOUND",
                )
            target_edge_idx = int(matches[0])
            target_emb_full = extracted_full.embeddings[target_edge_idx].detach().cpu()

            threshold_val = float(snapshot.baseline.threshold_calibration.threshold)
            single_emb = target_emb_full.reshape(1, -1).to(dtype=torch.float32)
            if snapshot.active_bank.novel_classes:
                pred_batch = predict_stage_b(
                    snapshot.active_bank,
                    single_emb,
                    threshold=threshold_val,
                    normal_label_config=snapshot.normal_label_config,
                )
            else:
                pred_batch = predict_stage_a(
                    snapshot.active_bank,
                    single_emb,
                    threshold=threshold_val,
                    normal_label_config=snapshot.normal_label_config,
                )
            live_pred = pred_batch.predictions[0]
            persisted_row = ctx["pred_row"]
            persisted_cls_raw = persisted_row.get("predicted_class")
            persisted_cls = None if persisted_cls_raw is None else str(persisted_cls_raw)
            persisted_sim = float(persisted_row["max_similarity"])
            if (
                str(live_pred.category) != str(persisted_row["category"])
                or live_pred.predicted_class != persisted_cls
                or abs(float(live_pred.max_similarity) - persisted_sim)
                > float(settings.explanation_similarity_atol)
            ):
                raise AppException(
                    message=(
                        f"Live full-graph prediction for flow_id={flow_id} diverges from persisted "
                        f"detection run {run_id} prediction provenance."
                    ),
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="EXPLANATION_MODEL_MISMATCH",
                )

            cfg = LocalShapConfig(
                target_mode=request.target_mode,
                background_mode=request.background_mode,
                nsamples=ctx["nsamples"],
                seed=ctx["seed"],
                max_subgraph_edges=settings.max_explanation_subgraph_edges,
                max_subgraph_nodes=settings.max_explanation_subgraph_nodes,
                max_background_samples=request.max_background_samples,
                embedding_atol=settings.explanation_embedding_atol,
                similarity_atol=settings.explanation_similarity_atol,
                eval_batch_size=settings.explanation_eval_batch_size,
                batch_edge_budget=settings.explanation_batch_edge_budget,
                max_wall_time_sec=settings.explanation_max_wall_time_sec,
                l1_reg=False,
            )

            shap_res = explain_flow_prediction(
                artifacts=artifacts,
                target_flow_id=int(flow_id),
                preprocessor=snapshot.baseline.preprocessor,
                encoder=snapshot.baseline.encoder,
                prototype_bank=snapshot.active_bank,
                threshold=threshold_val,
                normal_label_config=snapshot.normal_label_config,
                config=cfg,
                reference_artifacts=reference_artifacts,
                reference_same_dataset=bool(ctx["reference_same_dataset"]),
                expected_category=persisted_row["category"],
                expected_predicted_class=persisted_cls,
                full_prepared=prepared_full,
                full_target_embedding=target_emb_full,
            )

            response = _build_flow_explanation_response(
                shap_res=shap_res,
                run=ctx["run"],
                run_prov=ctx["run_prov"],
                requested_target_mode=request.target_mode,
                ref_dataset_id=ctx["ref_dataset_id"],
                ref_graph_id=ctx["ref_graph_id"],
                max_background_samples=request.max_background_samples,
                cache_key=ctx["cache_key"],
                provenance_digest=ctx["provenance_digest"],
                shap_engine_version=ctx["shap_engine_version"],
                graph_artifacts_sha256=ctx["graph_artifacts_sha256"],
                predictions_sha256=ctx["predictions_sha256"],
                ref_graph_sha256=ctx["ref_graph_sha256"],
            )

            _atomic_write_cached_response(
                explanations_dir=ctx["explanations_dir"],
                processed_root=ctx["processed_root"],
                cache_key=ctx["cache_key"],
                response=response,
            )
            return response

def _sweep_abandoned_tmp_json_files(processed_root: Path, candidate_dir: Path) -> int:
    if not candidate_dir.exists() or candidate_dir.is_symlink() or not candidate_dir.is_dir():
        return 0
    try:
        resolved_dir = _validate_no_symlinks_under_root(processed_root, candidate_dir)
    except AppException:
        return 0
    if resolved_dir.is_symlink() or not resolved_dir.is_dir():
        return 0

    removed = 0
    for entry in list(resolved_dir.iterdir()):
        if entry.is_symlink() or not entry.is_file():
            continue
        if (
            entry.name.startswith(_CACHE_TMP_PREFIX)
            and entry.name.endswith(".json")
            and entry.resolve().parent == resolved_dir
        ):
            try:
                entry.unlink()
                removed += 1
            except OSError:
                continue
    return removed

def recover_interrupted_explanations(db: Session, settings: Settings) -> dict[str, int]:
    processed_root = Path(settings.processed_data_dir).resolve()
    if not processed_root.exists() or not processed_root.is_dir():
        return {"temp_files_removed": 0}

    completed_rows = db.query(DetectionRun).filter(DetectionRun.status == "completed").all()
    temp_removed = 0
    for row in completed_rows:
        if not row.artifact_dir:
            continue
        if not Path(row.artifact_dir).is_absolute():
            try:
                _validate_no_symlinks_under_root(processed_root, processed_root / row.artifact_dir)
            except AppException:
                continue
        try:
            det_dir = resolve_safe_processed_path(processed_root, row.artifact_dir)
            _validate_no_symlinks_under_root(processed_root, det_dir)
        except AppException:
            continue
        exp_dir = det_dir / EXPLANATIONS_SUBDIR
        temp_removed += _sweep_abandoned_tmp_json_files(processed_root, exp_dir)
        if exp_dir.exists() and not exp_dir.is_symlink() and exp_dir.is_dir():
            temp_removed += _sweep_abandoned_tmp_json_files(
                processed_root, exp_dir / GLOBAL_EXPLANATIONS_SUBDIR
            )

    for ds_row in db.query(TrafficDataset).all():
        temp_removed += _sweep_abandoned_tmp_json_files(
            processed_root,
            processed_root / f"dataset_{int(ds_row.id)}" / DATASET_GLOBAL_EXPLANATIONS_SUBDIR,
        )
    temp_removed += _sweep_abandoned_tmp_json_files(
        processed_root,
        processed_root / DATASET_GLOBAL_EXPLANATIONS_SUBDIR / CORPUS_GLOBAL_EXPLANATIONS_SUBDIR,
    )

    if temp_removed:
        logger.warning(
            "Cleaned %s abandoned temporary explanation cache staging files during startup",
            temp_removed,
        )
    return {"temp_files_removed": temp_removed}
