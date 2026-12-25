
from __future__ import annotations

import hashlib
import json
import math
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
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
from app.ml.global_shap_aggregator import (
    CANONICAL_GROUP_ORDER,
    GLOBAL_EXPLANATION_SCHEMA_VERSION,
    DistinctiveFeature,
    ExcludedStratumRecord,
    GlobalAggregationResult,
    GlobalCategorySummary,
    GlobalClassProfile,
    GlobalCoverageMetrics,
    GlobalFeatureImportance,
    GlobalGroupImportance,
    SamplingStrategy,
    StratumCoverageRecord,
    StratumSufficientStats,
    aggregate_local_shap_explanations,
    compare_global_shap_summaries,
    pool_run_sufficient_statistics,
    select_stratified_flow_candidates,
)
from app.ml.graph_dataset import load_graph_artifacts, transform_graph_features
from app.ml.pyg_adapter import prepare_pyg_bundle
from app.ml.shap_explainer import (
    EXPLANATION_SCHEMA_VERSION,
    NUM_EXPLAINED_GROUPS,
    BackgroundMode,
    ExplainTargetMode,
    FeatureAttribution,
    LocalFlowShapResult,
    LocalShapConfig,
    SubgraphParityReport,
    explain_flow_prediction,
)
from app.ml.zero_day_detector import (
    PredictionCategory,
    predict_stage_a,
    predict_stage_b,
)
from app.models.detection import DetectionRun
from app.models.traffic import PreprocessingRun, TrafficDataset, TrafficGraph
from app.schemas.explainability import (
    CategoryDistributionDeltaSchema,
    ClassProfilePairwiseSimilaritySchema,
    DatasetGlobalCacheMetadataSchema,
    DatasetGlobalExplainRequest,
    DatasetGlobalExplanationResponse,
    DistinctiveFeatureSchema,
    ExcludedStratumSchema,
    ExplainGlobalRequest,
    ExplanationModelProvenanceSchema,
    FeatureImportanceDeltaSchema,
    FlowExplanationResponse,
    GlobalCategorySummarySchema,
    GlobalClassProfileSchema,
    GlobalCoverageMetricsSchema,
    GlobalExplanationCacheMetadataSchema,
    GlobalExplanationComparisonResponse,
    GlobalExplanationJobState,
    GlobalExplanationJobStatusResponse,
    GlobalFeatureImportanceSchema,
    GlobalFlowExplanationResponse,
    GlobalGroupImportanceSchema,
    GlobalObjectiveSummarySchema,
    GroupImportanceDeltaSchema,
    MultiDatasetGlobalExplainRequest,
    PersistedRunProvenanceSchema,
    RunPopulationIdentitySchema,
    StratumCoverageSchema,
    StratumSufficientStatsSchema,
    UnknownToNovelTransitionSchema,
)
from app.services.detection_service import (
    PREDICTIONS_ARROW_SCHEMA,
    PREDICTIONS_FILENAME,
    resolve_safe_processed_path,
    validate_graph_resources_preflight,
)
from app.services.explainability_service import (
    CORPUS_GLOBAL_EXPLANATIONS_SUBDIR,
    DATASET_GLOBAL_EXPLANATIONS_SUBDIR,
    EXPLANATIONS_SUBDIR,
    GLOBAL_EXPLANATIONS_SUBDIR,
    _atomic_write_json_file,
    _cache_io_lock,
    _compute_cache_key_and_provenance_digest,
    _load_and_verify_run_provenance,
    _quarantine_corrupt_cache_file,
    _read_cache_entry_readonly,
    _resolve_reference_graph_options,
    _resolve_target_mode_for_category,
    _validate_no_symlinks_under_root,
    _validate_request_option_values,
    _verify_snapshot_matches_run_provenance,
    compute_canonical_payload_sha256,
)
from app.services.model_lifecycle_service import (
    ModelLifecycleManager,
    canonical_sha256_json,
    compute_file_sha256,
)

logger = get_logger(__name__)

def compute_global_explanation_payload_sha256(
    response: GlobalFlowExplanationResponse | DatasetGlobalExplanationResponse,
) -> str:
    return compute_canonical_payload_sha256(response, context="global_explanation_payload")

def _resolve_effective_global_params(
    *,
    max_samples: int | None,
    min_stratum_samples: int | None,
    nsamples: int | None,
    seed: int | None,
    background_mode: BackgroundMode,
    reference_dataset_id: int | None,
    reference_graph_id: int | None,
    settings: Settings,
) -> tuple[int, int, int, int]:
    eff_nsamples_raw = (
        nsamples if nsamples is not None else int(settings.default_global_explanation_nsamples)
    )
    eff_nsamples, eff_seed = _validate_request_option_values(
        background_mode=background_mode,
        reference_dataset_id=reference_dataset_id,
        reference_graph_id=reference_graph_id,
        nsamples=eff_nsamples_raw,
        seed=seed,
        settings=settings,
    )
    eff_max_samples = (
        int(max_samples)
        if max_samples is not None
        else int(settings.default_global_explanation_samples)
    )
    eff_min_stratum = (
        int(min_stratum_samples)
        if min_stratum_samples is not None
        else int(settings.min_global_stratum_samples)
    )
    if eff_max_samples > int(settings.max_global_explanation_samples):
        raise AppException(
            message=(
                f"Requested max_samples={eff_max_samples} exceeds configured limit "
                f"max_global_explanation_samples={settings.max_global_explanation_samples}."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_EXPLANATION_REQUEST",
        )
    return eff_max_samples, eff_min_stratum, eff_nsamples, eff_seed

def _extract_compat_profile(prep_run: PreprocessingRun | None) -> tuple[bool, str]:
    if prep_run is None or not prep_run.config_json or not prep_run.config_version:
        return False, canonical_sha256_json({"missing_preprocessing_config": True})
    try:
        cfg = json.loads(prep_run.config_json)
    except ValueError:
        return False, canonical_sha256_json({"invalid_preprocessing_config": True})
    if not isinstance(cfg, dict):
        return False, canonical_sha256_json({"invalid_preprocessing_config": True})
    required_keys = {"file_type", "dataset_profile", "deduplicate"}
    if not required_keys.issubset(cfg.keys()):
        return False, canonical_sha256_json({"incomplete_preprocessing_config": True})
    file_type = str(cfg["file_type"])
    if file_type == "csv":
        src_family = "csv"
    elif file_type in {"pcap", "pcapng"}:
        src_family = "pcap_capture"
    else:
        return False, canonical_sha256_json({"unsupported_file_type": file_type})
    compat_payload = {
        "config_version": str(prep_run.config_version),
        "source_family": src_family,
        "dataset_profile": str(cfg["dataset_profile"]),
        "deduplicate": bool(cfg["deduplicate"]),
        "column_mapping": cfg.get("column_mapping"),
        "flow_extraction_params": {
            k: cfg[k]
            for k in sorted(cfg.keys())
            if any(tok in k.lower() for tok in ("timeout", "window", "agg", "flow_", "extractor"))
        },
    }
    return True, canonical_sha256_json(compat_payload)

def _load_all_predictions_validated(
    *,
    detection_dir: Path,
    processed_root: Path,
    run_id: int,
) -> tuple[pd.DataFrame, dict[int, dict[str, Any]], str]:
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
        table = pq.read_table(pred_path)
    except (OSError, pa.ArrowInvalid) as exc:
        raise AppException(
            message=f"Failed reading predictions for detection run {run_id}: {exc}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        ) from exc

    records = table.to_pylist()
    rows_by_fid: dict[int, dict[str, Any]] = {}
    for row in records:
        raw_fid = row.get("flow_id")
        if raw_fid is None or isinstance(raw_fid, bool):
            raise AppException(
                message=f"Predictions artifact has null or invalid flow_id in run {run_id}.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="DETECTION_ARTIFACT_CORRUPT",
            )
        fid = int(raw_fid)
        if fid in rows_by_fid:
            raise AppException(
                message=f"Duplicate flow_id {fid} in predictions for detection run {run_id}.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="DETECTION_ARTIFACT_CORRUPT",
            )
        rows_by_fid[fid] = row

    df = pd.DataFrame(records, columns=PREDICTIONS_ARROW_SCHEMA.names)
    return df, rows_by_fid, predictions_sha256

def _validate_target_mode_compatibility(
    *,
    requested_target_mode: ExplainTargetMode,
    population_counts: dict[tuple[PredictionCategory, str | None], int],
) -> None:
    if requested_target_mode == "predicted_similarity" and any(
        cat == "UNKNOWN" for cat, _ in population_counts
    ):
        raise AppException(
            message=(
                "target_mode='predicted_similarity' cannot explain runs containing UNKNOWN flows; "
                "use 'auto' or 'unknown_rejection_deficit'."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_EXPLANATION_TARGET",
        )
    if requested_target_mode == "attack_vs_normal_margin" and any(
        cat not in {"KNOWN_ATTACK", "NOVEL_ATTACK"} for cat, _ in population_counts
    ):
        raise AppException(
            message="target_mode='attack_vs_normal_margin' applies only when all flows are attacks.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_EXPLANATION_TARGET",
        )

def _local_response_to_shap_result(cached: FlowExplanationResponse) -> LocalFlowShapResult:
    p = cached.parity
    parity_report = SubgraphParityReport(
        embedding_max_abs_diff=float(p.embedding_max_abs_diff),
        similarity_max_abs_diff=float(p.similarity_max_abs_diff),
        full_category=p.full_category,
        sub_category=p.sub_category,
        full_predicted_class=p.full_predicted_class,
        sub_predicted_class=p.sub_predicted_class,
        full_max_similarity=float(p.full_max_similarity),
        sub_max_similarity=float(p.sub_max_similarity),
        full_class_similarities=dict(p.full_class_similarities),
        sub_class_similarities=dict(p.sub_class_similarities),
        threshold=float(p.threshold),
        rejected_as_unknown=bool(p.rejected_as_unknown),
        passed=bool(p.passed),
    )
    attrs = tuple(
        FeatureAttribution(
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
        for a in cached.attributions
    )
    return LocalFlowShapResult(
        flow_id=int(cached.flow_id),
        edge_id=int(cached.edge_id),
        src_ip=cached.src_ip,
        dst_ip=cached.dst_ip,
        src_port=int(cached.src_port),
        dst_port=int(cached.dst_port),
        protocol=cached.protocol,
        category=cached.category,
        predicted_class=cached.predicted_class,
        nearest_prototype_class=cached.nearest_prototype_class,
        nearest_rejected_prototype=cached.nearest_rejected_prototype,
        max_similarity=float(cached.max_similarity),
        threshold=float(cached.threshold),
        decision_margin=float(cached.decision_margin),
        class_similarities=dict(cached.class_similarities),
        explained_target=cached.explained_target,
        target_class=cached.target_class,
        base_value=float(cached.base_value),
        explained_score=float(cached.explained_score),
        reconstruction_error=float(cached.reconstruction_error),
        background_mode=cached.background_mode,
        is_synthetic_baseline=bool(cached.is_synthetic_baseline),
        background_description=cached.background_description,
        background_sample_count=int(cached.background_sample_count),
        nsamples=int(cached.nsamples),
        seed=int(cached.seed),
        l1_reg_used=cached.l1_reg_used,
        subgraph_nodes=int(cached.subgraph_nodes),
        subgraph_edges=int(cached.subgraph_edges),
        subgraph_hops=int(cached.subgraph_hops),
        is_self_loop=bool(cached.is_self_loop),
        parity_report=parity_report,
        attributions=attrs,
        group_totals=dict(cached.group_totals),
        limitations=tuple(cached.limitations),
        duration_ms=float(cached.duration_ms),
    )

def _compute_run_global_cache_key_and_digest(
    *,
    run: DetectionRun,
    run_prov: PersistedRunProvenanceSchema,
    pop_identity: RunPopulationIdentitySchema,
    graph_artifacts_sha256: str,
    predictions_sha256: str,
    requested_target_mode: ExplainTargetMode,
    background_mode: BackgroundMode,
    ref_dataset_id: int | None,
    ref_graph_id: int | None,
    ref_graph_sha256: str | None,
    max_background_samples: int,
    max_samples: int,
    min_stratum_samples: int,
    sampling_strategy: SamplingStrategy,
    nsamples: int,
    seed: int,
    l1_reg_used: str,
    settings: Settings,
) -> tuple[str, str, str]:
    shap_ver = str(getattr(shap, "__version__", "unknown"))
    config_block = {
        "requested_target_mode": requested_target_mode,
        "background_mode": background_mode,
        "reference_dataset_id": ref_dataset_id,
        "reference_graph_id": ref_graph_id,
        "max_background_samples": int(max_background_samples),
        "max_samples": int(max_samples),
        "min_stratum_samples": int(min_stratum_samples),
        "sampling_strategy": sampling_strategy,
        "nsamples": int(nsamples),
        "seed": int(seed),
        "l1_reg_used": str(l1_reg_used),
        "embedding_atol": float(settings.explanation_embedding_atol),
        "similarity_atol": float(settings.explanation_similarity_atol),
        "max_subgraph_nodes": int(settings.max_explanation_subgraph_nodes),
        "max_subgraph_edges": int(settings.max_explanation_subgraph_edges),
        "eval_batch_size": int(settings.explanation_eval_batch_size),
        "max_candidate_attempt_factor": int(settings.max_global_candidate_attempt_factor),
        "low_coverage_threshold": float(settings.global_explanation_low_coverage_threshold),
        "max_subgraph_exclusion_rate": float(settings.max_global_subgraph_exclusion_rate),
    }
    artifacts_block = {
        "graph_artifacts_sha256": graph_artifacts_sha256,
        "predictions_sha256": predictions_sha256,
        "reference_graph_artifacts_sha256": ref_graph_sha256,
        "source_file_hash": pop_identity.source_file_hash,
        "extraction_config_compatibility_sha256": pop_identity.extraction_config_compatibility_sha256,
    }
    key_payload = {
        "global_schema_version": GLOBAL_EXPLANATION_SCHEMA_VERSION,
        "local_schema_version": EXPLANATION_SCHEMA_VERSION,
        "shap_engine_version": shap_ver,
        "run_id": int(run.id),
        "dataset_id": int(run.dataset_id),
        "graph_id": int(run.graph_id),
        "preprocessing_run_id": int(run.preprocessing_run_id),
        "model_provenance": run_prov.model_dump(mode="json"),
        "artifacts": artifacts_block,
        "config": config_block,
    }
    cache_key = canonical_sha256_json(key_payload)
    prov_digest = canonical_sha256_json(
        {
            "cache_key": cache_key,
            "model_provenance": run_prov.model_dump(mode="json"),
            "artifacts": artifacts_block,
            "config": config_block,
        }
    )
    return cache_key, prov_digest, shap_ver

def _aggregation_to_schemas(
    agg: GlobalAggregationResult,
) -> dict[str, Any]:
    features = [
        GlobalFeatureImportanceSchema(**f.__dict__) for f in agg.features
    ]
    groups = [
        GlobalGroupImportanceSchema(**g.__dict__) for g in agg.groups
    ]
    by_objective = [
        GlobalObjectiveSummarySchema(
            explained_target=o.explained_target,
            flow_count=o.flow_count,
            population_flows=o.population_flows,
            features=[GlobalFeatureImportanceSchema(**f.__dict__) for f in o.features],
            groups=[GlobalGroupImportanceSchema(**g.__dict__) for g in o.groups],
        )
        for o in agg.by_objective
    ]
    by_category = [
        GlobalCategorySummarySchema(
            category=c.category,
            predicted_class=c.predicted_class,
            is_confirmed_attack=c.is_confirmed_attack,
            interpretation_note=c.interpretation_note,
            explained_target=c.explained_target,
            population_count=c.population_count,
            explained_count=c.explained_count,
            raw_population_weight=c.raw_population_weight,
            covered_population_weight=c.covered_population_weight,
            features=[GlobalFeatureImportanceSchema(**f.__dict__) for f in c.features],
            groups=[GlobalGroupImportanceSchema(**g.__dict__) for g in c.groups],
        )
        for c in agg.by_category
    ]
    class_profiles = [
        GlobalClassProfileSchema(
            class_name=p.class_name,
            category=p.category,
            is_confirmed_attack=p.is_confirmed_attack,
            explained_target=p.explained_target,
            population_count=p.population_count,
            explained_count=p.explained_count,
            raw_population_weight=p.raw_population_weight,
            covered_population_weight=p.covered_population_weight,
            features=[GlobalFeatureImportanceSchema(**f.__dict__) for f in p.features],
            groups=[GlobalGroupImportanceSchema(**g.__dict__) for g in p.groups],
            distinctive_features=[DistinctiveFeatureSchema(**d.__dict__) for d in p.distinctive_features],
        )
        for p in agg.class_profiles
    ]
    pair_sims = [
        ClassProfilePairwiseSimilaritySchema(**ps.__dict__)
        for ps in agg.pairwise_class_similarities
    ]
    coverage = GlobalCoverageMetricsSchema(
        total_population_flows=agg.coverage.total_population_flows,
        explained_flows=agg.coverage.explained_flows,
        covered_population_flows=agg.coverage.covered_population_flows,
        attempted_candidates=agg.coverage.attempted_candidates,
        reused_local_cache_count=agg.coverage.reused_local_cache_count,
        newly_computed_count=agg.coverage.newly_computed_count,
        oversized_subgraph_excluded_count=agg.coverage.oversized_subgraph_excluded_count,
        represented_population_coverage=agg.coverage.represented_population_coverage,
        sampled_flow_fraction=agg.coverage.sampled_flow_fraction,
        attempted_flow_fraction=agg.coverage.attempted_flow_fraction,
        oversized_subgraph_excluded_rate=agg.coverage.oversized_subgraph_excluded_rate,
        coverage_status=agg.coverage.coverage_status,
        is_partial_coverage=agg.coverage.is_partial_coverage,
        excluded_strata=[ExcludedStratumSchema(**ex.__dict__) for ex in agg.coverage.excluded_strata],
        strata_coverage=[StratumCoverageSchema(**sc.__dict__) for sc in agg.coverage.strata_coverage],
    )
    sufficient_stats = [
        StratumSufficientStatsSchema(
            category=st.category,
            predicted_class=st.predicted_class,
            explained_target=st.explained_target,
            population_count=st.population_count,
            target_quota=st.target_quota,
            attempted_count=st.attempted_count,
            explained_count=st.explained_count,
            oversized_subgraph_excluded_count=st.oversized_subgraph_excluded_count,
            sum_abs_shap=list(st.sum_abs_shap),
            sum_sq_abs_shap=list(st.sum_sq_abs_shap),
            sum_signed_shap=list(st.sum_signed_shap),
            sum_sq_signed_shap=list(st.sum_sq_signed_shap),
            positive_count=list(st.positive_count),
            negative_count=list(st.negative_count),
            top5_hit_count=list(st.top5_hit_count),
            max_abs_shap=list(st.max_abs_shap),
            group_sum_abs_net=dict(st.group_sum_abs_net),
            group_sum_sq_abs_net=dict(st.group_sum_sq_abs_net),
            group_sum_signed=dict(st.group_sum_signed),
        )
        for st in agg.stratum_sufficient_statistics
    ]
    return {
        "features": features,
        "groups": groups,
        "by_objective": by_objective,
        "by_category": by_category,
        "class_profiles": class_profiles,
        "pairwise_class_similarities": pair_sims,
        "coverage": coverage,
        "sufficient_stats": sufficient_stats,
    }

def _schemas_to_domain_stats_and_coverage(
    resp: GlobalFlowExplanationResponse,
) -> tuple[GlobalCoverageMetrics, tuple[StratumSufficientStats, ...]]:
    cov_s = resp.coverage
    cov = GlobalCoverageMetrics(
        total_population_flows=cov_s.total_population_flows,
        explained_flows=cov_s.explained_flows,
        covered_population_flows=cov_s.covered_population_flows,
        attempted_candidates=cov_s.attempted_candidates,
        reused_local_cache_count=cov_s.reused_local_cache_count,
        newly_computed_count=cov_s.newly_computed_count,
        oversized_subgraph_excluded_count=cov_s.oversized_subgraph_excluded_count,
        represented_population_coverage=cov_s.represented_population_coverage,
        sampled_flow_fraction=cov_s.sampled_flow_fraction,
        attempted_flow_fraction=cov_s.attempted_flow_fraction,
        oversized_subgraph_excluded_rate=cov_s.oversized_subgraph_excluded_rate,
        coverage_status=cov_s.coverage_status,
        is_partial_coverage=cov_s.is_partial_coverage,
        excluded_strata=tuple(ExcludedStratumRecord(**e.model_dump()) for e in cov_s.excluded_strata),
        strata_coverage=tuple(StratumCoverageRecord(**sc.model_dump()) for sc in cov_s.strata_coverage),
    )
    stats = tuple(
        StratumSufficientStats(
            category=st.category,
            predicted_class=st.predicted_class,
            explained_target=st.explained_target,
            population_count=st.population_count,
            target_quota=st.target_quota,
            attempted_count=st.attempted_count,
            explained_count=st.explained_count,
            oversized_subgraph_excluded_count=st.oversized_subgraph_excluded_count,
            sum_abs_shap=tuple(st.sum_abs_shap),
            sum_sq_abs_shap=tuple(st.sum_sq_abs_shap),
            sum_signed_shap=tuple(st.sum_signed_shap),
            sum_sq_signed_shap=tuple(st.sum_sq_signed_shap),
            positive_count=tuple(st.positive_count),
            negative_count=tuple(st.negative_count),
            top5_hit_count=tuple(st.top5_hit_count),
            max_abs_shap=tuple(st.max_abs_shap),
            group_sum_abs_net=dict(st.group_sum_abs_net),
            group_sum_sq_abs_net=dict(st.group_sum_sq_abs_net),
            group_sum_signed=dict(st.group_sum_signed),
        )
        for st in resp.stratum_sufficient_statistics
    )
    return cov, stats

def _schemas_to_domain_features(
    items: Sequence[GlobalFeatureImportanceSchema],
) -> tuple[GlobalFeatureImportance, ...]:
    return tuple(GlobalFeatureImportance(**i.model_dump()) for i in items)

def _schemas_to_domain_groups(
    items: Sequence[GlobalGroupImportanceSchema],
) -> tuple[GlobalGroupImportance, ...]:
    return tuple(GlobalGroupImportance(**i.model_dump()) for i in items)

def _schemas_to_domain_categories(
    items: Sequence[GlobalCategorySummarySchema],
) -> tuple[GlobalCategorySummary, ...]:
    return tuple(
        GlobalCategorySummary(
            category=c.category,
            predicted_class=c.predicted_class,
            is_confirmed_attack=c.is_confirmed_attack,
            interpretation_note=c.interpretation_note,
            explained_target=c.explained_target,
            population_count=c.population_count,
            explained_count=c.explained_count,
            raw_population_weight=c.raw_population_weight,
            covered_population_weight=c.covered_population_weight,
            features=_schemas_to_domain_features(c.features),
            groups=_schemas_to_domain_groups(c.groups),
        )
        for c in items
    )

def _schemas_to_domain_class_profiles(
    items: Sequence[GlobalClassProfileSchema],
) -> tuple[GlobalClassProfile, ...]:
    return tuple(
        GlobalClassProfile(
            class_name=p.class_name,
            category=p.category,
            is_confirmed_attack=p.is_confirmed_attack,
            explained_target=p.explained_target,
            population_count=p.population_count,
            explained_count=p.explained_count,
            raw_population_weight=p.raw_population_weight,
            covered_population_weight=p.covered_population_weight,
            features=_schemas_to_domain_features(p.features),
            groups=_schemas_to_domain_groups(p.groups),
            distinctive_features=tuple(DistinctiveFeature(**d.model_dump()) for d in p.distinctive_features),
        )
        for p in items
    )

def _validate_cached_run_global_response(
    *,
    payload_text: str,
    run: DetectionRun,
    run_prov: PersistedRunProvenanceSchema,
    pop_identity: RunPopulationIdentitySchema,
    expected_cache_key: str,
    expected_provenance_digest: str,
    expected_shap_engine_version: str,
    expected_graph_sha256: str,
    expected_predictions_sha256: str,
    expected_ref_graph_sha256: str | None,
    requested_target_mode: ExplainTargetMode,
    background_mode: BackgroundMode,
    ref_dataset_id: int | None,
    ref_graph_id: int | None,
    max_background_samples: int,
    max_samples: int,
    min_stratum_samples: int,
    sampling_strategy: SamplingStrategy,
    nsamples: int,
    seed: int,
    l1_reg_used: str,
) -> GlobalFlowExplanationResponse | None:
    try:
        cached = GlobalFlowExplanationResponse.model_validate_json(payload_text)
    except (ValidationError, ValueError):
        return None

    computed_sha = compute_global_explanation_payload_sha256(cached)
    checks = (
        cached.run_id == int(run.id),
        cached.dataset_id == int(run.dataset_id),
        cached.graph_id == int(run.graph_id),
        cached.preprocessing_run_id == int(run.preprocessing_run_id),
        len(cached.features) == NUM_EXPLAINED_GROUPS,
        len(cached.groups) == len(CANONICAL_GROUP_ORDER),
        cached.population_identity.model_dump() == pop_identity.model_dump(),
        cached.cache.cache_hit is False,
        cached.cache.cache_key == expected_cache_key,
        cached.cache.provenance_digest == expected_provenance_digest,
        cached.cache.payload_sha256 == computed_sha,
        cached.cache.global_schema_version == GLOBAL_EXPLANATION_SCHEMA_VERSION,
        cached.cache.local_schema_version == EXPLANATION_SCHEMA_VERSION,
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
        cached.background_mode == background_mode,
        cached.reference_dataset_id == ref_dataset_id,
        cached.reference_graph_id == ref_graph_id,
        cached.max_background_samples == int(max_background_samples),
        cached.max_samples == int(max_samples),
        cached.min_stratum_samples == int(min_stratum_samples),
        cached.sampling_strategy == sampling_strategy,
        cached.nsamples == int(nsamples),
        cached.seed == int(seed),
        cached.l1_reg_used == str(l1_reg_used),
    )
    if not all(checks):
        return None
    return cached.model_copy(update={"cache": cached.cache.model_copy(update={"cache_hit": True})})

def _read_global_cache_entry_readonly(
    *,
    global_dir: Path,
    processed_root: Path,
    run: DetectionRun,
    run_prov: PersistedRunProvenanceSchema,
    pop_identity: RunPopulationIdentitySchema,
    cache_key: str,
    provenance_digest: str,
    shap_engine_version: str,
    graph_artifacts_sha256: str,
    predictions_sha256: str,
    ref_graph_sha256: str | None,
    requested_target_mode: ExplainTargetMode,
    background_mode: BackgroundMode,
    ref_dataset_id: int | None,
    ref_graph_id: int | None,
    max_background_samples: int,
    max_samples: int,
    min_stratum_samples: int,
    sampling_strategy: SamplingStrategy,
    nsamples: int,
    seed: int,
    l1_reg_used: str,
) -> tuple[GlobalFlowExplanationResponse | None, bool]:
    with _cache_io_lock(cache_key):
        if global_dir.exists() or global_dir.is_symlink():
            if global_dir.is_symlink() or not global_dir.is_dir():
                raise AppException(
                    message="Global explanation cache directory path is invalid or a symbolic link.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="INVALID_ARTIFACT_PATH",
                )
            _validate_no_symlinks_under_root(processed_root, global_dir)
        else:
            return None, False

        cache_file = global_dir / f"{cache_key}.json"
        _validate_no_symlinks_under_root(processed_root, cache_file)
        if not cache_file.exists():
            return None, False
        if not cache_file.is_file():
            raise AppException(
                message="Global explanation cache path is not a regular file.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_ARTIFACT_PATH",
            )
        try:
            raw_text = cache_file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return None, True

    validated = _validate_cached_run_global_response(
        payload_text=raw_text,
        run=run,
        run_prov=run_prov,
        pop_identity=pop_identity,
        expected_cache_key=cache_key,
        expected_provenance_digest=provenance_digest,
        expected_shap_engine_version=shap_engine_version,
        expected_graph_sha256=graph_artifacts_sha256,
        expected_predictions_sha256=predictions_sha256,
        expected_ref_graph_sha256=ref_graph_sha256,
        requested_target_mode=requested_target_mode,
        background_mode=background_mode,
        ref_dataset_id=ref_dataset_id,
        ref_graph_id=ref_graph_id,
        max_background_samples=max_background_samples,
        max_samples=max_samples,
        min_stratum_samples=min_stratum_samples,
        sampling_strategy=sampling_strategy,
        nsamples=nsamples,
        seed=seed,
        l1_reg_used=l1_reg_used,
    )
    if validated is None:
        logger.warning("Ignoring corrupt or provenance-mismatched global cache key=%s", cache_key)
        return None, True
    return validated, False

def _extract_canonical_flow_tuple_digests(
    *,
    graph_dir: Path,
    processed_root: Path,
    run_id: int,
) -> set[bytes]:
    edges_path = _validate_no_symlinks_under_root(processed_root, graph_dir / "edges.parquet")
    if not edges_path.is_file():
        raise AppException(
            message=f"Edges artifact is missing for detection run {run_id}.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="DETECTION_ARTIFACT_MISSING",
        )
    cols = [
        "src_ip",
        "dst_ip",
        "src_port",
        "dst_port",
        "protocol",
        "flow_start_ts",
        "flow_end_ts",
        "total_bytes",
        "total_packets",
    ]
    try:
        tbl = pq.read_table(edges_path, columns=cols)
    except (OSError, pa.ArrowInvalid) as exc:
        raise AppException(
            message=f"Failed reading edges.parquet for run {run_id}: {exc}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="DETECTION_ARTIFACT_CORRUPT",
        ) from exc

    digests: set[bytes] = set()
    for row in tbl.to_pylist():
        raw_start = row.get("flow_start_ts")
        if raw_start is None or pd.isna(raw_start):
            raise AppException(
                message=(
                    f"Run {run_id} contains flows without valid flow_start_ts; cannot conservatively "
                    "screen multi-dataset population non-overlap."
                ),
                status_code=status.HTTP_409_CONFLICT,
                error_code="OVERLAPPING_RUN_POPULATIONS",
            )
        start_val = float(raw_start)
        if not math.isfinite(start_val):
            raise AppException(
                message=f"Run {run_id} contains non-finite timestamps; failing closed on overlap check.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="OVERLAPPING_RUN_POPULATIONS",
            )
        raw_end = row.get("flow_end_ts")
        end_str = (
            ""
            if (raw_end is None or pd.isna(raw_end) or not math.isfinite(float(raw_end)))
            else f"{float(raw_end):.9f}"
        )
        key_str = (
            f"{row['src_ip']}|{row['dst_ip']}|{int(row['src_port'])}|{int(row['dst_port'])}|"
            f"{row['protocol']}|{start_val:.9f}|{end_str}|{int(row['total_bytes'])}|{int(row['total_packets'])}"
        )
        digests.add(hashlib.sha256(key_str.encode("utf-8")).digest()[:16])
    return digests

@dataclass
class _GlobalExplanationJobRecord:

    job_id: str
    run_id: int
    cache_key: str
    status: GlobalExplanationJobState
    completed_flows: int
    total_flows: int
    created_at: datetime
    reused_local_cache_count: int = 0
    newly_computed_count: int = 0
    error_code: str | None = None
    error_message: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    result: GlobalFlowExplanationResponse | None = None
    done_event: threading.Event = field(default_factory=threading.Event)

    def to_schema(self, *, deduplicated: bool = False) -> GlobalExplanationJobStatusResponse:
        return GlobalExplanationJobStatusResponse(
            job_id=self.job_id,
            run_id=self.run_id,
            cache_key=self.cache_key,
            status=self.status,
            completed_flows=self.completed_flows,
            total_flows=self.total_flows,
            reused_local_cache_count=self.reused_local_cache_count,
            newly_computed_count=self.newly_computed_count,
            deduplicated=deduplicated,
            error_code=self.error_code,
            error_message=self.error_message,
            created_at=self.created_at,
            started_at=self.started_at,
            completed_at=self.completed_at,
            result=self.result,
        )

class GlobalExplainabilityService:

    def __init__(self) -> None:
        self._jobs_lock = threading.Lock()
        self._jobs_by_id: dict[str, _GlobalExplanationJobRecord] = {}
        self._active_key_to_job_id: dict[tuple[int, str], str] = {}
        self._latest_job_by_run: dict[int, str] = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="global-shap")

    def _prepare_run_context(
        self,
        *,
        run_id: int,
        target_mode: ExplainTargetMode,
        background_mode: BackgroundMode,
        reference_dataset_id: int | None,
        reference_graph_id: int | None,
        max_background_samples: int,
        max_samples: int | None,
        min_stratum_samples: int | None,
        sampling_strategy: SamplingStrategy,
        nsamples: int | None,
        seed: int | None,
        settings: Settings,
        db: Session,
    ) -> dict[str, Any]:
        eff_max_samples, eff_min_stratum, eff_nsamples, eff_seed = _resolve_effective_global_params(
            max_samples=max_samples,
            min_stratum_samples=min_stratum_samples,
            nsamples=nsamples,
            seed=seed,
            background_mode=background_mode,
            reference_dataset_id=reference_dataset_id,
            reference_graph_id=reference_graph_id,
            settings=settings,
        )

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

        dataset = db.query(TrafficDataset).filter(TrafficDataset.id == int(run.dataset_id)).first()
        if dataset is None or not dataset.file_hash:
            raise AppException(
                message=f"TrafficDataset {run.dataset_id} or file_hash missing for run {run.id}.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="DATASET_NOT_FOUND",
            )

        prep_run = (
            db.query(PreprocessingRun)
            .filter(
                PreprocessingRun.id == int(run.preprocessing_run_id),
                PreprocessingRun.dataset_id == int(run.dataset_id),
            )
            .first()
        )
        compat_verified, compat_sha = _extract_compat_profile(prep_run)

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

        nodes_sha, _ = compute_file_sha256(
            _validate_no_symlinks_under_root(processed_root, graph_dir / "nodes.parquet")
        )
        edges_sha, _ = compute_file_sha256(
            _validate_no_symlinks_under_root(processed_root, graph_dir / "edges.parquet")
        )
        graph_artifacts_sha256 = canonical_sha256_json(
            {"nodes_sha256": nodes_sha, "edges_sha256": edges_sha}
        )

        pred_df, pred_rows_by_fid, predictions_sha256 = _load_all_predictions_validated(
            detection_dir=detection_dir,
            processed_root=processed_root,
            run_id=int(run.id),
        )

        ref_graph, ref_graph_dir, ref_graph_sha256, reference_same_dataset = (
            _resolve_reference_graph_options(
                background_mode=background_mode,
                reference_dataset_id=reference_dataset_id,
                reference_graph_id=reference_graph_id,
                run=run,
                primary_graph=graph_rec,
                settings=settings,
                db=db,
                processed_root=processed_root,
            )
        )
        ref_dataset_id = int(ref_graph.dataset_id) if ref_graph is not None else None
        ref_graph_id = int(ref_graph.id) if ref_graph is not None else None

        pop_identity = RunPopulationIdentitySchema(
            run_id=int(run.id),
            dataset_id=int(run.dataset_id),
            source_file_hash=str(dataset.file_hash),
            preprocessing_run_id=int(run.preprocessing_run_id),
            preprocessing_config_version=str(prep_run.config_version if prep_run else "unknown"),
            extraction_config_compatibility_sha256=compat_sha,
            graph_id=int(run.graph_id),
            graph_artifacts_sha256=graph_artifacts_sha256,
            predictions_sha256=predictions_sha256,
            has_timestamps=bool(graph_rec.has_timestamps),
            population_flows=len(pred_df),
        )

        l1_reg_used = "False"
        cache_key, prov_digest, shap_ver = _compute_run_global_cache_key_and_digest(
            run=run,
            run_prov=run_prov,
            pop_identity=pop_identity,
            graph_artifacts_sha256=graph_artifacts_sha256,
            predictions_sha256=predictions_sha256,
            requested_target_mode=target_mode,
            background_mode=background_mode,
            ref_dataset_id=ref_dataset_id,
            ref_graph_id=ref_graph_id,
            ref_graph_sha256=ref_graph_sha256,
            max_background_samples=max_background_samples,
            max_samples=eff_max_samples,
            min_stratum_samples=eff_min_stratum,
            sampling_strategy=sampling_strategy,
            nsamples=eff_nsamples,
            seed=eff_seed,
            l1_reg_used=l1_reg_used,
            settings=settings,
        )

        explanations_dir = detection_dir / EXPLANATIONS_SUBDIR
        return {
            "run": run,
            "dataset": dataset,
            "prep_run": prep_run,
            "compat_verified": compat_verified,
            "graph_rec": graph_rec,
            "processed_root": processed_root,
            "detection_dir": detection_dir,
            "explanations_dir": explanations_dir,
            "global_dir": explanations_dir / GLOBAL_EXPLANATIONS_SUBDIR,
            "graph_dir": graph_dir,
            "run_prov": run_prov,
            "pop_identity": pop_identity,
            "pred_df": pred_df,
            "pred_rows_by_fid": pred_rows_by_fid,
            "graph_artifacts_sha256": graph_artifacts_sha256,
            "predictions_sha256": predictions_sha256,
            "ref_graph_dir": ref_graph_dir,
            "ref_dataset_id": ref_dataset_id,
            "ref_graph_id": ref_graph_id,
            "ref_graph_sha256": ref_graph_sha256,
            "reference_same_dataset": reference_same_dataset,
            "max_samples": eff_max_samples,
            "min_stratum_samples": eff_min_stratum,
            "sampling_strategy": sampling_strategy,
            "nsamples": eff_nsamples,
            "seed": eff_seed,
            "max_background_samples": int(max_background_samples),
            "target_mode": target_mode,
            "background_mode": background_mode,
            "l1_reg_used": l1_reg_used,
            "cache_key": cache_key,
            "provenance_digest": prov_digest,
            "shap_engine_version": shap_ver,
        }

    def get_cached_run_global_explanation(
        self,
        *,
        run_id: int,
        target_mode: ExplainTargetMode = "auto",
        background_mode: BackgroundMode = "train_preprocessor_baseline",
        reference_dataset_id: int | None = None,
        reference_graph_id: int | None = None,
        max_background_samples: int = 16,
        max_samples: int | None = None,
        min_stratum_samples: int | None = None,
        sampling_strategy: SamplingStrategy = "class_balanced",
        nsamples: int | None = None,
        seed: int | None = None,
        settings: Settings,
        db: Session,
    ) -> GlobalFlowExplanationResponse:
        ctx = self._prepare_run_context(
            run_id=run_id,
            target_mode=target_mode,
            background_mode=background_mode,
            reference_dataset_id=reference_dataset_id,
            reference_graph_id=reference_graph_id,
            max_background_samples=max_background_samples,
            max_samples=max_samples,
            min_stratum_samples=min_stratum_samples,
            sampling_strategy=sampling_strategy,
            nsamples=nsamples,
            seed=seed,
            settings=settings,
            db=db,
        )
        cached, _ = _read_global_cache_entry_readonly(
            global_dir=ctx["global_dir"],
            processed_root=ctx["processed_root"],
            run=ctx["run"],
            run_prov=ctx["run_prov"],
            pop_identity=ctx["pop_identity"],
            cache_key=ctx["cache_key"],
            provenance_digest=ctx["provenance_digest"],
            shap_engine_version=ctx["shap_engine_version"],
            graph_artifacts_sha256=ctx["graph_artifacts_sha256"],
            predictions_sha256=ctx["predictions_sha256"],
            ref_graph_sha256=ctx["ref_graph_sha256"],
            requested_target_mode=ctx["target_mode"],
            background_mode=ctx["background_mode"],
            ref_dataset_id=ctx["ref_dataset_id"],
            ref_graph_id=ctx["ref_graph_id"],
            max_background_samples=ctx["max_background_samples"],
            max_samples=ctx["max_samples"],
            min_stratum_samples=ctx["min_stratum_samples"],
            sampling_strategy=ctx["sampling_strategy"],
            nsamples=ctx["nsamples"],
            seed=ctx["seed"],
            l1_reg_used=ctx["l1_reg_used"],
        )
        if cached is None:
            raise AppException(
                message=(
                    f"No valid cached global explanation exists for run {run_id} under the "
                    "requested configuration."
                ),
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="GLOBAL_EXPLANATION_NOT_FOUND",
                details={"missing_run_ids": [int(run_id)]},
            )
        return cached

    def explain_run_global(
        self,
        *,
        run_id: int,
        request: ExplainGlobalRequest,
        settings: Settings,
        db: Session,
        lifecycle_manager: ModelLifecycleManager,
        progress_callback: Callable[[int, int, int, int], None] | None = None,
    ) -> GlobalFlowExplanationResponse:
        start_perf = time.perf_counter()
        snapshot = lifecycle_manager.require_active_snapshot()

        ctx = self._prepare_run_context(
            run_id=run_id,
            target_mode=request.target_mode,
            background_mode=request.background_mode,
            reference_dataset_id=request.reference_dataset_id,
            reference_graph_id=request.reference_graph_id,
            max_background_samples=request.max_background_samples,
            max_samples=request.max_samples,
            min_stratum_samples=request.min_stratum_samples,
            sampling_strategy=request.sampling_strategy,
            nsamples=request.nsamples,
            seed=request.seed,
            settings=settings,
            db=db,
        )
        _verify_snapshot_matches_run_provenance(snapshot=snapshot, run_prov=ctx["run_prov"])

        if request.use_cache and not request.force_recompute:
            cached, _ = _read_global_cache_entry_readonly(
                global_dir=ctx["global_dir"],
                processed_root=ctx["processed_root"],
                run=ctx["run"],
                run_prov=ctx["run_prov"],
                pop_identity=ctx["pop_identity"],
                cache_key=ctx["cache_key"],
                provenance_digest=ctx["provenance_digest"],
                shap_engine_version=ctx["shap_engine_version"],
                graph_artifacts_sha256=ctx["graph_artifacts_sha256"],
                predictions_sha256=ctx["predictions_sha256"],
                ref_graph_sha256=ctx["ref_graph_sha256"],
                requested_target_mode=ctx["target_mode"],
                background_mode=ctx["background_mode"],
                ref_dataset_id=ctx["ref_dataset_id"],
                ref_graph_id=ctx["ref_graph_id"],
                max_background_samples=ctx["max_background_samples"],
                max_samples=ctx["max_samples"],
                min_stratum_samples=ctx["min_stratum_samples"],
                sampling_strategy=ctx["sampling_strategy"],
                nsamples=ctx["nsamples"],
                seed=ctx["seed"],
                l1_reg_used=ctx["l1_reg_used"],
            )
            if cached is not None:
                return cached

        with lifecycle_manager.acquire_explanation_slot(settings.max_concurrent_explanations):
            if request.use_cache and not request.force_recompute:
                with _cache_io_lock(ctx["cache_key"]):
                    cached, had_corrupt = _read_global_cache_entry_readonly(
                        global_dir=ctx["global_dir"],
                        processed_root=ctx["processed_root"],
                        run=ctx["run"],
                        run_prov=ctx["run_prov"],
                        pop_identity=ctx["pop_identity"],
                        cache_key=ctx["cache_key"],
                        provenance_digest=ctx["provenance_digest"],
                        shap_engine_version=ctx["shap_engine_version"],
                        graph_artifacts_sha256=ctx["graph_artifacts_sha256"],
                        predictions_sha256=ctx["predictions_sha256"],
                        ref_graph_sha256=ctx["ref_graph_sha256"],
                        requested_target_mode=ctx["target_mode"],
                        background_mode=ctx["background_mode"],
                        ref_dataset_id=ctx["ref_dataset_id"],
                        ref_graph_id=ctx["ref_graph_id"],
                        max_background_samples=ctx["max_background_samples"],
                        max_samples=ctx["max_samples"],
                        min_stratum_samples=ctx["min_stratum_samples"],
                        sampling_strategy=ctx["sampling_strategy"],
                        nsamples=ctx["nsamples"],
                        seed=ctx["seed"],
                        l1_reg_used=ctx["l1_reg_used"],
                    )
                    if cached is not None:
                        return cached
                    if had_corrupt:
                        _quarantine_corrupt_cache_file(
                            explanations_dir=ctx["global_dir"],
                            processed_root=ctx["processed_root"],
                            cache_key=ctx["cache_key"],
                        )

            plan = select_stratified_flow_candidates(
                predictions_df=ctx["pred_df"],
                max_samples=ctx["max_samples"],
                min_stratum_samples=ctx["min_stratum_samples"],
                sampling_strategy=ctx["sampling_strategy"],
                seed=ctx["seed"],
            )
            _validate_target_mode_compatibility(
                requested_target_mode=ctx["target_mode"],
                population_counts=plan.population_counts,
            )
            total_target_flows = sum(sp.target_quota for sp in plan.strata_plans)
            if progress_callback is not None:
                progress_callback(0, total_target_flows, 0, 0)

            lazy_full: dict[str, Any] = {}

            def _ensure_full_graph_embeddings() -> dict[str, Any]:
                if lazy_full:
                    return lazy_full
                artifacts = load_graph_artifacts(ctx["graph_dir"])
                ref_artifacts = (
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
                fid_to_edge_idx = {int(fid): idx for idx, fid in enumerate(flow_series.tolist())}
                lazy_full.update(
                    {
                        "artifacts": artifacts,
                        "ref_artifacts": ref_artifacts,
                        "prepared_full": prepared_full,
                        "extracted_full": extracted_full,
                        "fid_to_edge_idx": fid_to_edge_idx,
                    }
                )
                return lazy_full

            threshold_val = float(snapshot.baseline.threshold_calibration.threshold)
            cfg = LocalShapConfig(
                target_mode=ctx["target_mode"],
                background_mode=ctx["background_mode"],
                nsamples=ctx["nsamples"],
                seed=ctx["seed"],
                max_subgraph_edges=settings.max_explanation_subgraph_edges,
                max_subgraph_nodes=settings.max_explanation_subgraph_nodes,
                max_background_samples=ctx["max_background_samples"],
                embedding_atol=settings.explanation_embedding_atol,
                similarity_atol=settings.explanation_similarity_atol,
                eval_batch_size=settings.explanation_eval_batch_size,
                l1_reg=False,
            )

            max_total_attempts = min(
                plan.total_population_flows,
                int(ctx["max_samples"]) * int(settings.max_global_candidate_attempt_factor),
            )
            total_attempts = 0
            reused_cnt = 0
            computed_cnt = 0
            local_results: list[LocalFlowShapResult] = []
            target_quotas: dict[tuple[PredictionCategory, str | None], int] = {
                (sp.category, sp.predicted_class): sp.target_quota for sp in plan.strata_plans
            }
            attempted_counts: dict[tuple[PredictionCategory, str | None], int] = {}
            oversized_counts: dict[tuple[PredictionCategory, str | None], int] = {}
            pred_rows_by_fid = ctx["pred_rows_by_fid"]

            for sp in plan.strata_plans:
                key = (sp.category, sp.predicted_class)
                explained_in_stratum = 0
                for fid in sp.candidate_flow_ids:
                    if explained_in_stratum >= sp.target_quota or total_attempts >= max_total_attempts:
                        break
                    total_attempts += 1
                    attempted_counts[key] = attempted_counts.get(key, 0) + 1
                    prow = pred_rows_by_fid[int(fid)]
                    raw_cls = prow.get("predicted_class")
                    pred_cls = None if (raw_cls is None or pd.isna(raw_cls)) else str(raw_cls)

                    resolved_target = _resolve_target_mode_for_category(
                        requested_mode=ctx["target_mode"],
                        category=sp.category,
                    )

                    if request.use_local_cache:
                        local_ck, local_pd, local_sv = _compute_cache_key_and_provenance_digest(
                            run=ctx["run"],
                            flow_id=int(fid),
                            run_prov=ctx["run_prov"],
                            graph_artifacts_sha256=ctx["graph_artifacts_sha256"],
                            predictions_sha256=ctx["predictions_sha256"],
                            resolved_target=resolved_target,
                            requested_target_mode=ctx["target_mode"],
                            background_mode=ctx["background_mode"],
                            ref_dataset_id=ctx["ref_dataset_id"],
                            ref_graph_id=ctx["ref_graph_id"],
                            ref_graph_sha256=ctx["ref_graph_sha256"],
                            max_background_samples=ctx["max_background_samples"],
                            nsamples=ctx["nsamples"],
                            seed=ctx["seed"],
                            l1_reg_used=ctx["l1_reg_used"],
                            settings=settings,
                        )
                        cached_local, _ = _read_cache_entry_readonly(
                            explanations_dir=ctx["explanations_dir"],
                            processed_root=ctx["processed_root"],
                            run=ctx["run"],
                            flow_id=int(fid),
                            run_prov=ctx["run_prov"],
                            cache_key=local_ck,
                            provenance_digest=local_pd,
                            shap_engine_version=local_sv,
                            graph_artifacts_sha256=ctx["graph_artifacts_sha256"],
                            predictions_sha256=ctx["predictions_sha256"],
                            ref_graph_sha256=ctx["ref_graph_sha256"],
                            expected_category=sp.category,
                            expected_predicted_class=pred_cls,
                            requested_target_mode=ctx["target_mode"],
                            resolved_target=resolved_target,
                            background_mode=ctx["background_mode"],
                            ref_dataset_id=ctx["ref_dataset_id"],
                            ref_graph_id=ctx["ref_graph_id"],
                            max_background_samples=ctx["max_background_samples"],
                            nsamples=ctx["nsamples"],
                            seed=ctx["seed"],
                            l1_reg_used=ctx["l1_reg_used"],
                        )
                        if cached_local is not None:
                            local_results.append(_local_response_to_shap_result(cached_local))
                            explained_in_stratum += 1
                            reused_cnt += 1
                            if progress_callback is not None:
                                progress_callback(
                                    len(local_results),
                                    total_target_flows,
                                    reused_cnt,
                                    computed_cnt,
                                )
                            continue

                    fg = _ensure_full_graph_embeddings()
                    edge_idx = fg["fid_to_edge_idx"].get(int(fid))
                    if edge_idx is None:
                        raise AppException(
                            message=f"Target flow_id {fid} was not found in graph artifacts.",
                            status_code=status.HTTP_404_NOT_FOUND,
                            error_code="FLOW_NOT_FOUND",
                        )
                    target_emb_full = fg["extracted_full"].embeddings[edge_idx].detach().cpu()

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
                    persisted_sim = float(prow["max_similarity"])
                    if (
                        str(live_pred.category) != sp.category
                        or live_pred.predicted_class != pred_cls
                        or abs(float(live_pred.max_similarity) - persisted_sim)
                        > float(settings.explanation_similarity_atol)
                    ):
                        raise AppException(
                            message=(
                                f"Live full-graph prediction for flow_id={fid} diverges from "
                                f"persisted detection run {run_id} prediction provenance."
                            ),
                            status_code=status.HTTP_409_CONFLICT,
                            error_code="EXPLANATION_MODEL_MISMATCH",
                        )

                    try:
                        shap_res = explain_flow_prediction(
                            artifacts=fg["artifacts"],
                            target_flow_id=int(fid),
                            preprocessor=snapshot.baseline.preprocessor,
                            encoder=snapshot.baseline.encoder,
                            prototype_bank=snapshot.active_bank,
                            threshold=threshold_val,
                            normal_label_config=snapshot.normal_label_config,
                            config=cfg,
                            reference_artifacts=fg["ref_artifacts"],
                            reference_same_dataset=bool(ctx["reference_same_dataset"]),
                            expected_category=sp.category,
                            expected_predicted_class=pred_cls,
                            full_prepared=fg["prepared_full"],
                            full_target_embedding=target_emb_full,
                        )
                    except AppException as exc:
                        if exc.error_code == "EXPLANATION_SUBGRAPH_TOO_LARGE":
                            oversized_counts[key] = oversized_counts.get(key, 0) + 1
                            continue
                        raise

                    local_results.append(shap_res)
                    explained_in_stratum += 1
                    computed_cnt += 1
                    if progress_callback is not None:
                        progress_callback(
                            len(local_results),
                            total_target_flows,
                            reused_cnt,
                            computed_cnt,
                        )

            agg = aggregate_local_shap_explanations(
                population_counts=plan.population_counts,
                target_quotas=target_quotas,
                attempted_counts=attempted_counts,
                oversized_excluded_counts=oversized_counts,
                reused_local_cache_count=reused_cnt,
                newly_computed_count=computed_cnt,
                local_results=local_results,
                budget_excluded_strata=plan.budget_excluded_strata,
                low_coverage_threshold=float(settings.global_explanation_low_coverage_threshold),
                max_subgraph_exclusion_rate=float(settings.max_global_subgraph_exclusion_rate),
                require_minimum_coverage=bool(request.require_minimum_coverage),
            )
            schemas_bundle = _aggregation_to_schemas(agg)
            run_prov: PersistedRunProvenanceSchema = ctx["run_prov"]
            duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)

            draft = GlobalFlowExplanationResponse(
                run_id=int(ctx["run"].id),
                dataset_id=int(ctx["run"].dataset_id),
                graph_id=int(ctx["run"].graph_id),
                preprocessing_run_id=int(ctx["run"].preprocessing_run_id),
                requested_target_mode=ctx["target_mode"],
                background_mode=ctx["background_mode"],
                reference_dataset_id=ctx["ref_dataset_id"],
                reference_graph_id=ctx["ref_graph_id"],
                max_background_samples=ctx["max_background_samples"],
                max_samples=ctx["max_samples"],
                min_stratum_samples=ctx["min_stratum_samples"],
                sampling_strategy=ctx["sampling_strategy"],
                nsamples=ctx["nsamples"],
                seed=ctx["seed"],
                l1_reg_used=ctx["l1_reg_used"],
                signed_mean_status=agg.signed_mean_status,
                quantiles_status=agg.quantiles_status,
                population_identity=ctx["pop_identity"],
                coverage=schemas_bundle["coverage"],
                features=schemas_bundle["features"],
                groups=schemas_bundle["groups"],
                by_objective=schemas_bundle["by_objective"],
                by_category=schemas_bundle["by_category"],
                class_profiles=schemas_bundle["class_profiles"],
                pairwise_class_similarities=schemas_bundle["pairwise_class_similarities"],
                stratum_sufficient_statistics=schemas_bundle["sufficient_stats"],
                limitations=list(agg.limitations),
                duration_ms=duration_ms,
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
                cache=GlobalExplanationCacheMetadataSchema(
                    cache_hit=False,
                    cache_key=ctx["cache_key"],
                    provenance_digest=ctx["provenance_digest"],
                    payload_sha256="0" * 64,
                    global_schema_version=GLOBAL_EXPLANATION_SCHEMA_VERSION,
                    local_schema_version=EXPLANATION_SCHEMA_VERSION,
                    shap_engine_version=ctx["shap_engine_version"],
                    computed_at=datetime.now(UTC),
                    graph_artifacts_sha256=ctx["graph_artifacts_sha256"],
                    predictions_sha256=ctx["predictions_sha256"],
                    reference_graph_artifacts_sha256=ctx["ref_graph_sha256"],
                ),
            )
            normalized = GlobalFlowExplanationResponse.model_validate_json(draft.model_dump_json())
            payload_sha = compute_global_explanation_payload_sha256(normalized)
            finalized = normalized.model_copy(
                update={"cache": normalized.cache.model_copy(update={"payload_sha256": payload_sha})}
            )
            _atomic_write_json_file(
                target_dir=ctx["global_dir"],
                processed_root=ctx["processed_root"],
                cache_key=ctx["cache_key"],
                serialized_json=finalized.model_dump_json(indent=2),
            )
            return finalized

    def submit_run_global_job(
        self,
        *,
        run_id: int,
        request: ExplainGlobalRequest,
        settings: Settings,
        db: Session,
        lifecycle_manager: ModelLifecycleManager,
    ) -> GlobalExplanationJobStatusResponse:
        snapshot = lifecycle_manager.require_active_snapshot()
        ctx = self._prepare_run_context(
            run_id=run_id,
            target_mode=request.target_mode,
            background_mode=request.background_mode,
            reference_dataset_id=request.reference_dataset_id,
            reference_graph_id=request.reference_graph_id,
            max_background_samples=request.max_background_samples,
            max_samples=request.max_samples,
            min_stratum_samples=request.min_stratum_samples,
            sampling_strategy=request.sampling_strategy,
            nsamples=request.nsamples,
            seed=request.seed,
            settings=settings,
            db=db,
        )
        _verify_snapshot_matches_run_provenance(snapshot=snapshot, run_prov=ctx["run_prov"])

        cache_key = str(ctx["cache_key"])
        if request.use_cache and not request.force_recompute:
            cached, _ = _read_global_cache_entry_readonly(
                global_dir=ctx["global_dir"],
                processed_root=ctx["processed_root"],
                run=ctx["run"],
                run_prov=ctx["run_prov"],
                pop_identity=ctx["pop_identity"],
                cache_key=cache_key,
                provenance_digest=ctx["provenance_digest"],
                shap_engine_version=ctx["shap_engine_version"],
                graph_artifacts_sha256=ctx["graph_artifacts_sha256"],
                predictions_sha256=ctx["predictions_sha256"],
                ref_graph_sha256=ctx["ref_graph_sha256"],
                requested_target_mode=ctx["target_mode"],
                background_mode=ctx["background_mode"],
                ref_dataset_id=ctx["ref_dataset_id"],
                ref_graph_id=ctx["ref_graph_id"],
                max_background_samples=ctx["max_background_samples"],
                max_samples=ctx["max_samples"],
                min_stratum_samples=ctx["min_stratum_samples"],
                sampling_strategy=ctx["sampling_strategy"],
                nsamples=ctx["nsamples"],
                seed=ctx["seed"],
                l1_reg_used=ctx["l1_reg_used"],
            )
            if cached is not None:
                now = datetime.now(UTC)
                job_id = uuid.uuid4().hex
                rec = _GlobalExplanationJobRecord(
                    job_id=job_id,
                    run_id=int(run_id),
                    cache_key=cache_key,
                    status="completed",
                    completed_flows=int(cached.coverage.explained_flows),
                    total_flows=int(cached.coverage.explained_flows),
                    reused_local_cache_count=int(cached.coverage.reused_local_cache_count),
                    newly_computed_count=int(cached.coverage.newly_computed_count),
                    created_at=now,
                    started_at=now,
                    completed_at=now,
                    result=cached,
                )
                rec.done_event.set()
                with self._jobs_lock:
                    self._jobs_by_id[job_id] = rec
                    self._latest_job_by_run[int(run_id)] = job_id
                return rec.to_schema(deduplicated=False)

        plan = select_stratified_flow_candidates(
            predictions_df=ctx["pred_df"],
            max_samples=ctx["max_samples"],
            min_stratum_samples=ctx["min_stratum_samples"],
            sampling_strategy=ctx["sampling_strategy"],
            seed=ctx["seed"],
        )
        _validate_target_mode_compatibility(
            requested_target_mode=ctx["target_mode"],
            population_counts=plan.population_counts,
        )
        initial_total = sum(sp.target_quota for sp in plan.strata_plans)

        active_key = (int(run_id), cache_key)
        with self._jobs_lock:
            existing_id = self._active_key_to_job_id.get(active_key)
            if existing_id is not None:
                existing = self._jobs_by_id.get(existing_id)
                if existing is not None and existing.status in {"queued", "running"}:
                    return existing.to_schema(deduplicated=True)

            active_others = sum(
                1
                for jid in self._active_key_to_job_id.values()
                if (j := self._jobs_by_id.get(jid)) is not None and j.status in {"queued", "running"}
            )
            if active_others >= max(1, int(settings.max_concurrent_explanations)):
                raise AppException(
                    message=(
                        f"CPU SHAP explanation capacity reached ({active_others}/"
                        f"{max(1, int(settings.max_concurrent_explanations))} active). Retry shortly."
                    ),
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    error_code="EXPLANATION_CAPACITY_EXHAUSTED",
                )

            job_id = uuid.uuid4().hex
            rec = _GlobalExplanationJobRecord(
                job_id=job_id,
                run_id=int(run_id),
                cache_key=cache_key,
                status="queued",
                completed_flows=0,
                total_flows=initial_total,
                created_at=datetime.now(UTC),
            )
            self._jobs_by_id[job_id] = rec
            self._active_key_to_job_id[active_key] = job_id
            self._latest_job_by_run[int(run_id)] = job_id

        db_bind = db.get_bind()
        req_copy = request.model_copy(deep=True)

        def _on_progress(completed: int, total: int, reused: int, computed: int) -> None:
            with self._jobs_lock:
                rec.completed_flows = int(completed)
                rec.total_flows = int(total)
                rec.reused_local_cache_count = int(reused)
                rec.newly_computed_count = int(computed)

        def _worker() -> None:
            with self._jobs_lock:
                rec.status = "running"
                rec.started_at = datetime.now(UTC)

            worker_db = Session(bind=db_bind)
            try:
                resp = self.explain_run_global(
                    run_id=int(run_id),
                    request=req_copy,
                    settings=settings,
                    db=worker_db,
                    lifecycle_manager=lifecycle_manager,
                    progress_callback=_on_progress,
                )
                with self._jobs_lock:
                    rec.status = "completed"
                    rec.result = resp
                    rec.completed_flows = int(resp.coverage.explained_flows)
                    rec.total_flows = max(rec.total_flows, int(resp.coverage.explained_flows))
                    rec.reused_local_cache_count = int(resp.coverage.reused_local_cache_count)
                    rec.newly_computed_count = int(resp.coverage.newly_computed_count)
                    rec.completed_at = datetime.now(UTC)
            except AppException as exc:
                with self._jobs_lock:
                    rec.status = "failed"
                    rec.error_code = exc.error_code
                    rec.error_message = exc.message
                    rec.completed_at = datetime.now(UTC)
            except Exception as exc:
                logger.exception("Background global SHAP job %s failed", job_id)
                with self._jobs_lock:
                    rec.status = "failed"
                    rec.error_code = "GLOBAL_EXPLANATION_JOB_FAILED"
                    rec.error_message = str(exc)
                    rec.completed_at = datetime.now(UTC)
            finally:
                worker_db.close()
                with self._jobs_lock:
                    if self._active_key_to_job_id.get(active_key) == job_id:
                        self._active_key_to_job_id.pop(active_key, None)
                    rec.done_event.set()

        self._executor.submit(_worker)
        with self._jobs_lock:
            return rec.to_schema(deduplicated=False)

    def get_run_global_job_status(
        self,
        *,
        run_id: int,
        job_id: str,
    ) -> GlobalExplanationJobStatusResponse:
        with self._jobs_lock:
            rec = self._jobs_by_id.get(job_id)
            if rec is None or rec.run_id != int(run_id):
                raise AppException(
                    message=f"Global SHAP job '{job_id}' was not found for detection run {run_id}.",
                    status_code=status.HTTP_404_NOT_FOUND,
                    error_code="GLOBAL_EXPLANATION_JOB_NOT_FOUND",
                )
            return rec.to_schema(deduplicated=False)

    def get_latest_run_global_job_status(
        self,
        *,
        run_id: int,
    ) -> GlobalExplanationJobStatusResponse:
        with self._jobs_lock:
            for jid in self._active_key_to_job_id.values():
                rec = self._jobs_by_id.get(jid)
                if rec is not None and rec.run_id == int(run_id) and rec.status in {"queued", "running"}:
                    return rec.to_schema(deduplicated=False)
            latest_id = self._latest_job_by_run.get(int(run_id))
            rec = self._jobs_by_id.get(latest_id) if latest_id else None
            if rec is None:
                raise AppException(
                    message=f"No background global SHAP job exists for detection run {run_id}.",
                    status_code=status.HTTP_404_NOT_FOUND,
                    error_code="GLOBAL_EXPLANATION_JOB_NOT_FOUND",
                )
            return rec.to_schema(deduplicated=False)

    def _resolve_single_dataset_run(
        self,
        *,
        dataset_id: int,
        run_id: int | None,
        run_ids: list[int] | None,
        inference_mode: Literal["stage_a", "stage_b"] | None,
        model_version_id: str | None,
        db: Session,
    ) -> DetectionRun:
        dataset = db.query(TrafficDataset).filter(TrafficDataset.id == int(dataset_id)).first()
        if dataset is None:
            raise AppException(
                message=f"TrafficDataset {dataset_id} not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="DATASET_NOT_FOUND",
            )
        if run_ids is not None:
            if len(run_ids) == 0:
                raise AppException(
                    message="run_ids must not be empty when specified.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="INVALID_EXPLANATION_REQUEST",
                )
            if len(run_ids) >= 2:
                raise AppException(
                    message=(
                        f"Cannot pool multiple runs {run_ids} under single dataset {dataset_id}: "
                        "runs sharing dataset_id/source_file_hash evaluate the same traffic population."
                    ),
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="OVERLAPPING_RUN_POPULATIONS",
                )
            run_id = int(run_ids[0])

        if run_id is not None:
            run = (
                db.query(DetectionRun)
                .filter(DetectionRun.id == int(run_id), DetectionRun.dataset_id == int(dataset_id))
                .first()
            )
            if run is None:
                raise AppException(
                    message=f"Detection run {run_id} not found for dataset {dataset_id}.",
                    status_code=status.HTTP_404_NOT_FOUND,
                    error_code="DETECTION_RUN_NOT_FOUND",
                )
            return run

        query = db.query(DetectionRun).filter(
            DetectionRun.dataset_id == int(dataset_id),
            DetectionRun.status == "completed",
        )
        if inference_mode is not None:
            query = query.filter(DetectionRun.inference_mode == inference_mode)
        if model_version_id is not None:
            query = query.filter(DetectionRun.model_version_id == model_version_id)
        latest = query.order_by(DetectionRun.run_number.desc(), DetectionRun.id.desc()).first()
        if latest is None:
            raise AppException(
                message=f"No completed detection run found for dataset {dataset_id}.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="DETECTION_RUN_NOT_FOUND",
            )
        return latest

    def _compute_dataset_cache_key_and_digest(
        self,
        *,
        dataset_ids: Sequence[int],
        run_ids: Sequence[int],
        run_cache_keys: Sequence[str],
        model_prov_sha: str,
        compat_sha: str,
        pooling_semantics: str,
        screening_status: str,
        require_minimum_coverage: bool,
    ) -> tuple[str, str]:
        payload = {
            "global_schema_version": GLOBAL_EXPLANATION_SCHEMA_VERSION,
            "local_schema_version": EXPLANATION_SCHEMA_VERSION,
            "dataset_ids": [int(x) for x in dataset_ids],
            "run_ids": [int(x) for x in run_ids],
            "source_run_cache_keys": list(run_cache_keys),
            "bundle_provenance_sha256": model_prov_sha,
            "extraction_config_compatibility_sha256": compat_sha,
            "pooling_semantics": pooling_semantics,
            "population_screening_status": screening_status,
            "require_minimum_coverage": bool(require_minimum_coverage),
        }
        ck = canonical_sha256_json(payload)
        pd_sha = canonical_sha256_json({"cache_key": ck, **payload})
        return ck, pd_sha

    def _validate_and_finalize_dataset_response(
        self,
        *,
        draft: DatasetGlobalExplanationResponse,
        target_dir: Path,
        processed_root: Path,
    ) -> DatasetGlobalExplanationResponse:
        normalized = DatasetGlobalExplanationResponse.model_validate_json(draft.model_dump_json())
        payload_sha = compute_global_explanation_payload_sha256(normalized)
        finalized = normalized.model_copy(
            update={"cache": normalized.cache.model_copy(update={"payload_sha256": payload_sha})}
        )
        _atomic_write_json_file(
            target_dir=target_dir,
            processed_root=processed_root,
            cache_key=finalized.cache.cache_key,
            serialized_json=finalized.model_dump_json(indent=2),
        )
        return finalized

    def _read_dataset_cache_entry_readonly(
        self,
        *,
        target_dir: Path,
        processed_root: Path,
        cache_key: str,
        expected_provenance_digest: str | None,
    ) -> tuple[DatasetGlobalExplanationResponse | None, bool]:
        with _cache_io_lock(cache_key):
            if target_dir.exists() or target_dir.is_symlink():
                if target_dir.is_symlink() or not target_dir.is_dir():
                    raise AppException(
                        message="Dataset global cache directory is invalid or a symbolic link.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="INVALID_ARTIFACT_PATH",
                    )
                _validate_no_symlinks_under_root(processed_root, target_dir)
            else:
                return None, False

            cache_file = target_dir / f"{cache_key}.json"
            _validate_no_symlinks_under_root(processed_root, cache_file)
            if not cache_file.exists():
                return None, False
            if not cache_file.is_file():
                raise AppException(
                    message="Dataset global cache path is not a regular file.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="INVALID_ARTIFACT_PATH",
                )
            try:
                raw_text = cache_file.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                return None, True

        try:
            cached = DatasetGlobalExplanationResponse.model_validate_json(raw_text)
        except (ValidationError, ValueError):
            return None, True

        computed_sha = compute_global_explanation_payload_sha256(cached)
        checks = [
            cached.cache.cache_hit is False,
            cached.cache.cache_key == cache_key,
            cached.cache.payload_sha256 == computed_sha,
            cached.cache.global_schema_version == GLOBAL_EXPLANATION_SCHEMA_VERSION,
            cached.cache.local_schema_version == EXPLANATION_SCHEMA_VERSION,
            len(cached.features) == NUM_EXPLAINED_GROUPS,
            len(cached.groups) == len(CANONICAL_GROUP_ORDER),
        ]
        if expected_provenance_digest is not None:
            checks.append(cached.cache.provenance_digest == expected_provenance_digest)
        if not all(checks):
            return None, True
        return cached.model_copy(update={"cache": cached.cache.model_copy(update={"cache_hit": True})}), False

    def _build_single_run_dataset_response(
        self,
        *,
        run_resp: GlobalFlowExplanationResponse,
        cache_key: str,
        provenance_digest: str,
        duration_ms: float,
    ) -> DatasetGlobalExplanationResponse:
        return DatasetGlobalExplanationResponse(
            dataset_ids=[int(run_resp.dataset_id)],
            run_ids=[int(run_resp.run_id)],
            pooling_semantics="single_run_for_dataset",
            population_screening_status="single_run",
            extraction_config_compatibility_sha256=(
                run_resp.population_identity.extraction_config_compatibility_sha256
            ),
            requested_target_mode=run_resp.requested_target_mode,
            background_mode=run_resp.background_mode,
            reference_dataset_id=run_resp.reference_dataset_id,
            reference_graph_id=run_resp.reference_graph_id,
            max_background_samples=run_resp.max_background_samples,
            max_samples=run_resp.max_samples,
            min_stratum_samples=run_resp.min_stratum_samples,
            sampling_strategy=run_resp.sampling_strategy,
            nsamples=run_resp.nsamples,
            seed=run_resp.seed,
            l1_reg_used=run_resp.l1_reg_used,
            signed_mean_status=run_resp.signed_mean_status,
            quantiles_status=run_resp.quantiles_status,
            source_runs=[run_resp.population_identity],
            coverage=run_resp.coverage,
            features=run_resp.features,
            groups=run_resp.groups,
            by_objective=run_resp.by_objective,
            by_category=run_resp.by_category,
            class_profiles=run_resp.class_profiles,
            pairwise_class_similarities=run_resp.pairwise_class_similarities,
            limitations=list(run_resp.limitations),
            duration_ms=duration_ms,
            model=run_resp.model,
            cache=DatasetGlobalCacheMetadataSchema(
                cache_hit=False,
                cache_key=cache_key,
                provenance_digest=provenance_digest,
                payload_sha256="0" * 64,
                global_schema_version=GLOBAL_EXPLANATION_SCHEMA_VERSION,
                local_schema_version=EXPLANATION_SCHEMA_VERSION,
                shap_engine_version=run_resp.cache.shap_engine_version,
                computed_at=datetime.now(UTC),
                source_run_cache_keys=[run_resp.cache.cache_key],
                extraction_config_compatibility_sha256=(
                    run_resp.population_identity.extraction_config_compatibility_sha256
                ),
            ),
        )

    def explain_dataset_global(
        self,
        *,
        dataset_id: int,
        request: DatasetGlobalExplainRequest,
        settings: Settings,
        db: Session,
    ) -> DatasetGlobalExplanationResponse:
        start_perf = time.perf_counter()
        target_run = self._resolve_single_dataset_run(
            dataset_id=dataset_id,
            run_id=request.run_id,
            run_ids=request.run_ids,
            inference_mode=request.inference_mode,
            model_version_id=request.model_version_id,
            db=db,
        )
        run_resp = self.get_cached_run_global_explanation(
            run_id=int(target_run.id),
            target_mode=request.target_mode,
            background_mode=request.background_mode,
            reference_dataset_id=request.reference_dataset_id,
            reference_graph_id=request.reference_graph_id,
            max_background_samples=request.max_background_samples,
            max_samples=request.max_samples,
            min_stratum_samples=request.min_stratum_samples,
            sampling_strategy=request.sampling_strategy,
            nsamples=request.nsamples,
            seed=request.seed,
            settings=settings,
            db=db,
        )
        if request.require_minimum_coverage and run_resp.coverage.coverage_status == "low_coverage":
            raise AppException(
                message="Dataset global summary fails minimum coverage requirement.",
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                error_code="INSUFFICIENT_EXPLANATION_COVERAGE",
            )

        processed_root = Path(settings.processed_data_dir).resolve()
        target_dir = processed_root / f"dataset_{int(dataset_id)}" / DATASET_GLOBAL_EXPLANATIONS_SUBDIR
        ck, pd_sha = self._compute_dataset_cache_key_and_digest(
            dataset_ids=[int(dataset_id)],
            run_ids=[int(run_resp.run_id)],
            run_cache_keys=[run_resp.cache.cache_key],
            model_prov_sha=run_resp.model.bundle_provenance_sha256,
            compat_sha=run_resp.population_identity.extraction_config_compatibility_sha256,
            pooling_semantics="single_run_for_dataset",
            screening_status="single_run",
            require_minimum_coverage=bool(request.require_minimum_coverage),
        )
        if request.use_cache and not request.force_recompute:
            cached, had_corrupt = self._read_dataset_cache_entry_readonly(
                target_dir=target_dir,
                processed_root=processed_root,
                cache_key=ck,
                expected_provenance_digest=pd_sha,
            )
            if cached is not None:
                return cached
            if had_corrupt:
                _quarantine_corrupt_cache_file(
                    explanations_dir=target_dir,
                    processed_root=processed_root,
                    cache_key=ck,
                )

        duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)
        draft = self._build_single_run_dataset_response(
            run_resp=run_resp,
            cache_key=ck,
            provenance_digest=pd_sha,
            duration_ms=duration_ms,
        )
        return self._validate_and_finalize_dataset_response(
            draft=draft,
            target_dir=target_dir,
            processed_root=processed_root,
        )

    def get_cached_dataset_global_explanation(
        self,
        *,
        dataset_id: int,
        run_id: int | None = None,
        inference_mode: Literal["stage_a", "stage_b"] | None = None,
        model_version_id: str | None = None,
        target_mode: ExplainTargetMode = "auto",
        background_mode: BackgroundMode = "train_preprocessor_baseline",
        reference_dataset_id: int | None = None,
        reference_graph_id: int | None = None,
        max_background_samples: int = 16,
        max_samples: int | None = None,
        min_stratum_samples: int | None = None,
        sampling_strategy: SamplingStrategy = "class_balanced",
        nsamples: int | None = None,
        seed: int | None = None,
        require_minimum_coverage: bool = False,
        settings: Settings,
        db: Session,
    ) -> DatasetGlobalExplanationResponse:
        target_run = self._resolve_single_dataset_run(
            dataset_id=dataset_id,
            run_id=run_id,
            run_ids=None,
            inference_mode=inference_mode,
            model_version_id=model_version_id,
            db=db,
        )
        run_resp = self.get_cached_run_global_explanation(
            run_id=int(target_run.id),
            target_mode=target_mode,
            background_mode=background_mode,
            reference_dataset_id=reference_dataset_id,
            reference_graph_id=reference_graph_id,
            max_background_samples=max_background_samples,
            max_samples=max_samples,
            min_stratum_samples=min_stratum_samples,
            sampling_strategy=sampling_strategy,
            nsamples=nsamples,
            seed=seed,
            settings=settings,
            db=db,
        )
        processed_root = Path(settings.processed_data_dir).resolve()
        target_dir = processed_root / f"dataset_{int(dataset_id)}" / DATASET_GLOBAL_EXPLANATIONS_SUBDIR
        ck, pd_sha = self._compute_dataset_cache_key_and_digest(
            dataset_ids=[int(dataset_id)],
            run_ids=[int(run_resp.run_id)],
            run_cache_keys=[run_resp.cache.cache_key],
            model_prov_sha=run_resp.model.bundle_provenance_sha256,
            compat_sha=run_resp.population_identity.extraction_config_compatibility_sha256,
            pooling_semantics="single_run_for_dataset",
            screening_status="single_run",
            require_minimum_coverage=bool(require_minimum_coverage),
        )
        cached, _ = self._read_dataset_cache_entry_readonly(
            target_dir=target_dir,
            processed_root=processed_root,
            cache_key=ck,
            expected_provenance_digest=pd_sha,
        )
        if cached is None:
            raise AppException(
                message=f"No valid cached dataset global explanation exists for dataset {dataset_id}.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="GLOBAL_EXPLANATION_NOT_FOUND",
            )
        return cached

    def pool_multi_dataset_globals(
        self,
        *,
        request: MultiDatasetGlobalExplainRequest,
        settings: Settings,
        db: Session,
    ) -> DatasetGlobalExplanationResponse:
        start_perf = time.perf_counter()
        if not request.dataset_ids and not request.run_ids:
            raise AppException(
                message="Either dataset_ids or run_ids must be provided.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_EXPLANATION_REQUEST",
            )

        resolved_run_ids: list[int] = []
        if request.run_ids:
            if len(set(request.run_ids)) != len(request.run_ids):
                raise AppException(
                    message="Duplicate run_ids represent identical traffic populations and cannot be pooled.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="OVERLAPPING_RUN_POPULATIONS",
                )
            resolved_run_ids = [int(r) for r in request.run_ids]
        else:
            assert request.dataset_ids is not None
            if len(set(request.dataset_ids)) != len(request.dataset_ids):
                raise AppException(
                    message="Duplicate dataset_ids represent identical traffic populations.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="OVERLAPPING_RUN_POPULATIONS",
                )
            for ds_id in request.dataset_ids:
                chosen = self._resolve_single_dataset_run(
                    dataset_id=int(ds_id),
                    run_id=None,
                    run_ids=None,
                    inference_mode=request.inference_mode,
                    model_version_id=request.model_version_id,
                    db=db,
                )
                resolved_run_ids.append(int(chosen.id))

        run_contexts_and_resps: list[tuple[dict[str, Any], GlobalFlowExplanationResponse]] = []
        missing_runs: list[int] = []
        for rid in resolved_run_ids:
            ctx = self._prepare_run_context(
                run_id=rid,
                target_mode=request.target_mode,
                background_mode=request.background_mode,
                reference_dataset_id=request.reference_dataset_id,
                reference_graph_id=request.reference_graph_id,
                max_background_samples=request.max_background_samples,
                max_samples=request.max_samples,
                min_stratum_samples=request.min_stratum_samples,
                sampling_strategy=request.sampling_strategy,
                nsamples=request.nsamples,
                seed=request.seed,
                settings=settings,
                db=db,
            )
            cached, _ = _read_global_cache_entry_readonly(
                global_dir=ctx["global_dir"],
                processed_root=ctx["processed_root"],
                run=ctx["run"],
                run_prov=ctx["run_prov"],
                pop_identity=ctx["pop_identity"],
                cache_key=ctx["cache_key"],
                provenance_digest=ctx["provenance_digest"],
                shap_engine_version=ctx["shap_engine_version"],
                graph_artifacts_sha256=ctx["graph_artifacts_sha256"],
                predictions_sha256=ctx["predictions_sha256"],
                ref_graph_sha256=ctx["ref_graph_sha256"],
                requested_target_mode=ctx["target_mode"],
                background_mode=ctx["background_mode"],
                ref_dataset_id=ctx["ref_dataset_id"],
                ref_graph_id=ctx["ref_graph_id"],
                max_background_samples=ctx["max_background_samples"],
                max_samples=ctx["max_samples"],
                min_stratum_samples=ctx["min_stratum_samples"],
                sampling_strategy=ctx["sampling_strategy"],
                nsamples=ctx["nsamples"],
                seed=ctx["seed"],
                l1_reg_used=ctx["l1_reg_used"],
            )
            if cached is None:
                missing_runs.append(int(rid))
            else:
                run_contexts_and_resps.append((ctx, cached))

        if missing_runs:
            raise AppException(
                message=(
                    f"Dataset pooling requires existing verified run-level global explanations; "
                    f"missing or unverified global caches for run_ids={missing_runs}."
                ),
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="GLOBAL_EXPLANATION_NOT_FOUND",
                details={"missing_run_ids": missing_runs},
            )

        if len(run_contexts_and_resps) == 1:
            ctx0, resp0 = run_contexts_and_resps[0]
            processed_root = ctx0["processed_root"]
            target_dir = processed_root / DATASET_GLOBAL_EXPLANATIONS_SUBDIR / CORPUS_GLOBAL_EXPLANATIONS_SUBDIR
            ck, pd_sha = self._compute_dataset_cache_key_and_digest(
                dataset_ids=[int(resp0.dataset_id)],
                run_ids=[int(resp0.run_id)],
                run_cache_keys=[resp0.cache.cache_key],
                model_prov_sha=resp0.model.bundle_provenance_sha256,
                compat_sha=resp0.population_identity.extraction_config_compatibility_sha256,
                pooling_semantics="single_run_for_dataset",
                screening_status="single_run",
                require_minimum_coverage=bool(request.require_minimum_coverage),
            )
            draft = self._build_single_run_dataset_response(
                run_resp=resp0,
                cache_key=ck,
                provenance_digest=pd_sha,
                duration_ms=round((time.perf_counter() - start_perf) * 1000.0, 3),
            )
            return self._validate_and_finalize_dataset_response(
                draft=draft, target_dir=target_dir, processed_root=processed_root
            )

        ref_ctx, ref_resp = run_contexts_and_resps[0]
        ref_bundle_sha = ref_resp.model.bundle_provenance_sha256
        for _ctx, resp in run_contexts_and_resps[1:]:
            if (
                resp.model.bundle_provenance_sha256 != ref_bundle_sha
                or resp.model.model_dump() != ref_resp.model.model_dump()
            ):
                raise AppException(
                    message=(
                        "Cannot pool global explanations across runs with differing model versions, "
                        "Stage A vs. Stage B states, or runtime provenance digests."
                    ),
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="INCOMPATIBLE_MODEL_PROVENANCE",
                )

        seen_dataset_ids: set[int] = set()
        seen_file_hashes: set[str] = set()
        seen_prep_ids: set[int] = set()
        seen_graph_ids: set[int] = set()
        seen_graph_shas: set[str] = set()
        seen_pred_shas: set[str] = set()
        compat_shas: set[str] = set()
        seen_tuples: set[bytes] = set()

        for ctx, resp in run_contexts_and_resps:
            pid = resp.population_identity
            if (
                pid.dataset_id in seen_dataset_ids
                or pid.source_file_hash in seen_file_hashes
                or pid.preprocessing_run_id in seen_prep_ids
                or pid.graph_id in seen_graph_ids
                or pid.graph_artifacts_sha256 in seen_graph_shas
                or pid.predictions_sha256 in seen_pred_shas
            ):
                raise AppException(
                    message=(
                        "Detected duplicate or overlapping source dataset, preprocessing, graph, or "
                        "prediction artifacts across pooled runs."
                    ),
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="OVERLAPPING_RUN_POPULATIONS",
                )
            seen_dataset_ids.add(pid.dataset_id)
            seen_file_hashes.add(pid.source_file_hash)
            seen_prep_ids.add(pid.preprocessing_run_id)
            seen_graph_ids.add(pid.graph_id)
            seen_graph_shas.add(pid.graph_artifacts_sha256)
            seen_pred_shas.add(pid.predictions_sha256)

            if not ctx["compat_verified"]:
                raise AppException(
                    message=(
                        f"Run {pid.run_id} lacks verified preprocessing extraction configuration; "
                        "failing closed on multi-dataset overlap screening."
                    ),
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="OVERLAPPING_RUN_POPULATIONS",
                )
            compat_shas.add(pid.extraction_config_compatibility_sha256)
            if len(compat_shas) > 1:
                raise AppException(
                    message=(
                        "Pooled runs use incompatible flow extraction or canonicalization configurations; "
                        "cannot compare canonical flow tuples safely."
                    ),
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="OVERLAPPING_RUN_POPULATIONS",
                )
            if not pid.has_timestamps:
                raise AppException(
                    message=(
                        f"Run {pid.run_id} graph lacks timestamps (has_timestamps=False); cannot "
                        "conservatively screen cross-upload population overlap."
                    ),
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="OVERLAPPING_RUN_POPULATIONS",
                )
            run_tuples = _extract_canonical_flow_tuple_digests(
                graph_dir=ctx["graph_dir"],
                processed_root=ctx["processed_root"],
                run_id=pid.run_id,
            )
            if not seen_tuples.isdisjoint(run_tuples):
                raise AppException(
                    message=(
                        "Detected intersecting canonical flow tuples (5-tuple + timestamp + packet/byte counts) "
                        "across uploaded datasets; rejecting overlapping traffic population pooling."
                    ),
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="OVERLAPPING_RUN_POPULATIONS",
                )
            seen_tuples.update(run_tuples)

        ordered_pairs = sorted(run_contexts_and_resps, key=lambda pair: int(pair[1].run_id))
        ordered_resps = [p[1] for p in ordered_pairs]
        compat_sha = next(iter(compat_shas))
        processed_root = ref_ctx["processed_root"]
        target_dir = processed_root / DATASET_GLOBAL_EXPLANATIONS_SUBDIR / CORPUS_GLOBAL_EXPLANATIONS_SUBDIR

        ck, pd_sha = self._compute_dataset_cache_key_and_digest(
            dataset_ids=[int(r.dataset_id) for r in ordered_resps],
            run_ids=[int(r.run_id) for r in ordered_resps],
            run_cache_keys=[r.cache.cache_key for r in ordered_resps],
            model_prov_sha=ref_bundle_sha,
            compat_sha=compat_sha,
            pooling_semantics="screened_non_overlapping_traffic_populations",
            screening_status="screened_non_overlapping",
            require_minimum_coverage=bool(request.require_minimum_coverage),
        )
        if request.use_cache and not request.force_recompute:
            cached, had_corrupt = self._read_dataset_cache_entry_readonly(
                target_dir=target_dir,
                processed_root=processed_root,
                cache_key=ck,
                expected_provenance_digest=pd_sha,
            )
            if cached is not None:
                return cached
            if had_corrupt:
                _quarantine_corrupt_cache_file(
                    explanations_dir=target_dir,
                    processed_root=processed_root,
                    cache_key=ck,
                )

        pooled_agg = pool_run_sufficient_statistics(
            run_coverages_and_stats=[
                _schemas_to_domain_stats_and_coverage(resp) for resp in ordered_resps
            ],
            low_coverage_threshold=float(settings.global_explanation_low_coverage_threshold),
            max_subgraph_exclusion_rate=float(settings.max_global_subgraph_exclusion_rate),
            require_minimum_coverage=bool(request.require_minimum_coverage),
        )
        schemas_bundle = _aggregation_to_schemas(pooled_agg)
        duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)

        draft = DatasetGlobalExplanationResponse(
            dataset_ids=[int(r.dataset_id) for r in ordered_resps],
            run_ids=[int(r.run_id) for r in ordered_resps],
            pooling_semantics="screened_non_overlapping_traffic_populations",
            population_screening_status="screened_non_overlapping",
            extraction_config_compatibility_sha256=compat_sha,
            requested_target_mode=ref_resp.requested_target_mode,
            background_mode=ref_resp.background_mode,
            reference_dataset_id=ref_resp.reference_dataset_id,
            reference_graph_id=ref_resp.reference_graph_id,
            max_background_samples=ref_resp.max_background_samples,
            max_samples=ref_resp.max_samples,
            min_stratum_samples=ref_resp.min_stratum_samples,
            sampling_strategy=ref_resp.sampling_strategy,
            nsamples=ref_resp.nsamples,
            seed=ref_resp.seed,
            l1_reg_used=ref_resp.l1_reg_used,
            signed_mean_status=pooled_agg.signed_mean_status,
            quantiles_status=pooled_agg.quantiles_status,
            source_runs=[r.population_identity for r in ordered_resps],
            coverage=schemas_bundle["coverage"],
            features=schemas_bundle["features"],
            groups=schemas_bundle["groups"],
            by_objective=schemas_bundle["by_objective"],
            by_category=schemas_bundle["by_category"],
            class_profiles=schemas_bundle["class_profiles"],
            pairwise_class_similarities=schemas_bundle["pairwise_class_similarities"],
            limitations=list(pooled_agg.limitations),
            duration_ms=duration_ms,
            model=ref_resp.model,
            cache=DatasetGlobalCacheMetadataSchema(
                cache_hit=False,
                cache_key=ck,
                provenance_digest=pd_sha,
                payload_sha256="0" * 64,
                global_schema_version=GLOBAL_EXPLANATION_SCHEMA_VERSION,
                local_schema_version=EXPLANATION_SCHEMA_VERSION,
                shap_engine_version=ref_resp.cache.shap_engine_version,
                computed_at=datetime.now(UTC),
                source_run_cache_keys=[r.cache.cache_key for r in ordered_resps],
                extraction_config_compatibility_sha256=compat_sha,
            ),
        )
        return self._validate_and_finalize_dataset_response(
            draft=draft,
            target_dir=target_dir,
            processed_root=processed_root,
        )

    def get_cached_corpus_global_explanation(
        self,
        *,
        corpus_cache_key: str,
        settings: Settings,
        db: Session,
    ) -> DatasetGlobalExplanationResponse:
        processed_root = Path(settings.processed_data_dir).resolve()
        target_dir = processed_root / DATASET_GLOBAL_EXPLANATIONS_SUBDIR / CORPUS_GLOBAL_EXPLANATIONS_SUBDIR
        cached, _ = self._read_dataset_cache_entry_readonly(
            target_dir=target_dir,
            processed_root=processed_root,
            cache_key=corpus_cache_key,
            expected_provenance_digest=None,
        )
        if cached is None:
            raise AppException(
                message=f"No valid pooled global explanation exists for key '{corpus_cache_key}'.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="GLOBAL_EXPLANATION_NOT_FOUND",
            )

        matches_key_and_digest = any(
            self._compute_dataset_cache_key_and_digest(
                dataset_ids=cached.dataset_ids,
                run_ids=cached.run_ids,
                run_cache_keys=cached.cache.source_run_cache_keys,
                model_prov_sha=cached.model.bundle_provenance_sha256,
                compat_sha=cached.extraction_config_compatibility_sha256,
                pooling_semantics=cached.pooling_semantics,
                screening_status=cached.population_screening_status,
                require_minimum_coverage=req_cov_flag,
            )
            == (corpus_cache_key, cached.cache.provenance_digest)
            for req_cov_flag in (False, True)
        )
        if not matches_key_and_digest:
            raise AppException(
                message="Pooled global explanation key/provenance digest check failed.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="GLOBAL_EXPLANATION_NOT_FOUND",
            )

        for src in cached.source_runs:
            run = db.query(DetectionRun).filter(DetectionRun.id == int(src.run_id)).first()
            if run is None or run.status != "completed" or int(run.dataset_id) != int(src.dataset_id):
                raise AppException(
                    message=f"Source detection run {src.run_id} is unavailable or incomplete.",
                    status_code=status.HTTP_404_NOT_FOUND,
                    error_code="GLOBAL_EXPLANATION_NOT_FOUND",
                )
            det_dir = resolve_safe_processed_path(processed_root, run.artifact_dir)
            _validate_no_symlinks_under_root(processed_root, det_dir)
            run_prov = _load_and_verify_run_provenance(
                run=run,
                detection_dir=det_dir,
                processed_root=processed_root,
            )
            if run_prov.bundle_provenance_sha256 != cached.model.bundle_provenance_sha256:
                raise AppException(
                    message="Source detection run provenance does not match pooled cache.",
                    status_code=status.HTTP_404_NOT_FOUND,
                    error_code="GLOBAL_EXPLANATION_NOT_FOUND",
                )
        return cached

    def compare_cached_run_globals(
        self,
        *,
        baseline_run_id: int,
        candidate_run_id: int,
        target_mode: ExplainTargetMode = "auto",
        background_mode: BackgroundMode = "train_preprocessor_baseline",
        reference_dataset_id: int | None = None,
        reference_graph_id: int | None = None,
        max_background_samples: int = 16,
        max_samples: int | None = None,
        min_stratum_samples: int | None = None,
        sampling_strategy: SamplingStrategy = "class_balanced",
        nsamples: int | None = None,
        seed: int | None = None,
        settings: Settings,
        db: Session,
    ) -> GlobalExplanationComparisonResponse:
        if int(baseline_run_id) == int(candidate_run_id):
            raise AppException(
                message="baseline_run_id and candidate_run_id must refer to distinct detection runs.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_EXPLANATION_REQUEST",
            )

        base_resp = self.get_cached_run_global_explanation(
            run_id=baseline_run_id,
            target_mode=target_mode,
            background_mode=background_mode,
            reference_dataset_id=reference_dataset_id,
            reference_graph_id=reference_graph_id,
            max_background_samples=max_background_samples,
            max_samples=max_samples,
            min_stratum_samples=min_stratum_samples,
            sampling_strategy=sampling_strategy,
            nsamples=nsamples,
            seed=seed,
            settings=settings,
            db=db,
        )
        cand_resp = self.get_cached_run_global_explanation(
            run_id=candidate_run_id,
            target_mode=target_mode,
            background_mode=background_mode,
            reference_dataset_id=reference_dataset_id,
            reference_graph_id=reference_graph_id,
            max_background_samples=max_background_samples,
            max_samples=max_samples,
            min_stratum_samples=min_stratum_samples,
            sampling_strategy=sampling_strategy,
            nsamples=nsamples,
            seed=seed,
            settings=settings,
            db=db,
        )

        cmp = compare_global_shap_summaries(
            baseline_features=_schemas_to_domain_features(base_resp.features),
            candidate_features=_schemas_to_domain_features(cand_resp.features),
            baseline_groups=_schemas_to_domain_groups(base_resp.groups),
            candidate_groups=_schemas_to_domain_groups(cand_resp.groups),
            baseline_categories=_schemas_to_domain_categories(base_resp.by_category),
            candidate_categories=_schemas_to_domain_categories(cand_resp.by_category),
            baseline_class_profiles=_schemas_to_domain_class_profiles(base_resp.class_profiles),
            candidate_class_profiles=_schemas_to_domain_class_profiles(cand_resp.class_profiles),
            baseline_total_flows=int(base_resp.coverage.total_population_flows),
            candidate_total_flows=int(cand_resp.coverage.total_population_flows),
        )
        return GlobalExplanationComparisonResponse(
            baseline_run_id=int(base_resp.run_id),
            candidate_run_id=int(cand_resp.run_id),
            same_dataset=(int(base_resp.dataset_id) == int(cand_resp.dataset_id)),
            same_graph=(int(base_resp.graph_id) == int(cand_resp.graph_id)),
            baseline_dataset_id=int(base_resp.dataset_id),
            candidate_dataset_id=int(cand_resp.dataset_id),
            baseline_inference_mode=base_resp.model.inference_mode,
            candidate_inference_mode=cand_resp.model.inference_mode,
            baseline_cache_key=base_resp.cache.cache_key,
            candidate_cache_key=cand_resp.cache.cache_key,
            baseline_model=base_resp.model,
            candidate_model=cand_resp.model,
            category_distribution_deltas=[
                CategoryDistributionDeltaSchema(**cd.__dict__)
                for cd in cmp.category_distribution_deltas
            ],
            profile_cosine_similarity=cmp.profile_cosine_similarity,
            profile_spearman_correlation=cmp.profile_spearman_correlation,
            top5_jaccard_overlap=cmp.top5_jaccard_overlap,
            top10_jaccard_overlap=cmp.top10_jaccard_overlap,
            feature_deltas=[FeatureImportanceDeltaSchema(**fd.__dict__) for fd in cmp.feature_deltas],
            group_deltas=[GroupImportanceDeltaSchema(**gd.__dict__) for gd in cmp.group_deltas],
            unknown_to_novel_transitions=[
                UnknownToNovelTransitionSchema(
                    novel_class_name=t.novel_class_name,
                    stage_a_unknown_objective=t.stage_a_unknown_objective,
                    stage_b_novel_objective=t.stage_b_novel_objective,
                    stage_a_unknown_count=t.stage_a_unknown_count,
                    stage_b_novel_count=t.stage_b_novel_count,
                    stage_b_remaining_unknown_count=t.stage_b_remaining_unknown_count,
                    profile_cosine_similarity=t.profile_cosine_similarity,
                    top_feature_shifts=[
                        FeatureImportanceDeltaSchema(**fd.__dict__) for fd in t.top_feature_shifts
                    ],
                    objective_shift_note=t.objective_shift_note,
                )
                for t in cmp.unknown_to_novel_transitions
            ],
            limitations=list(cmp.limitations),
        )
