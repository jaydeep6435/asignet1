
from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Body, Depends, Header, Path, Query, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import AppException
from app.database.session import get_db
from app.ml.global_shap_aggregator import SamplingStrategy
from app.ml.shap_explainer import BackgroundMode, ExplainTargetMode
from app.schemas.alert import AlertGenerationResponse
from app.schemas.detection import (
    DetectionRunDetailResponse,
    DetectionRunListResponse,
    DetectionRunStatus,
    FlowPredictionPage,
    PredictionCategoryType,
    PredictionSortField,
    RunDetectionRequest,
    SortOrder,
)
from app.schemas.explainability import (
    DatasetGlobalExplainRequest,
    DatasetGlobalExplanationResponse,
    ExplainFlowRequest,
    ExplainGlobalRequest,
    FlowExplanationResponse,
    GlobalExplanationComparisonResponse,
    GlobalExplanationJobStatusResponse,
    GlobalFlowExplanationResponse,
    MultiDatasetGlobalExplainRequest,
)
from app.services.alert_service import AlertService
from app.services.detection_service import DetectionService
from app.services.explainability_service import ExplainabilityService
from app.services.global_explainability_service import GlobalExplainabilityService
from app.services.model_lifecycle_service import (
    ModelLifecycleManager,
    get_model_lifecycle_manager,
)

router = APIRouter(prefix="/detection", tags=["Detection"])
_alert_service = AlertService()
_detection_service = DetectionService()
_explainability_service = ExplainabilityService()
_global_explainability_service = GlobalExplainabilityService()

SettingsDep = Annotated[Settings, Depends(get_settings)]
DbDep = Annotated[Session, Depends(get_db)]
LifecycleDep = Annotated[ModelLifecycleManager, Depends(get_model_lifecycle_manager)]

@router.post(
    "/runs",
    response_model=DetectionRunDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Execute Stage A intrusion detection on a preprocessed dataset or graph",
)
def run_detection(
    request: RunDetectionRequest,
    settings: SettingsDep,
    db: DbDep,
    lifecycle_manager: LifecycleDep,
    idempotency_key_header: Annotated[
        str | None, Header(alias="Idempotency-Key")
    ] = None,
) -> DetectionRunDetailResponse:
    effective_request = request
    if idempotency_key_header is not None:
        cleaned_header = idempotency_key_header.strip()
        if not cleaned_header or any(ord(ch) < 32 for ch in cleaned_header):
            raise AppException(
                message="Idempotency-Key header must be non-empty printable text.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_IDEMPOTENCY_KEY",
            )
        if request.idempotency_key is not None and request.idempotency_key != cleaned_header:
            raise AppException(
                message=(
                    "Conflicting idempotency_key values between request body and "
                    "Idempotency-Key header."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_IDEMPOTENCY_KEY",
            )
        if request.idempotency_key is None:
            effective_request = request.model_copy(update={"idempotency_key": cleaned_header})

    return _detection_service.run_detection(
        request=effective_request,
        settings=settings,
        db=db,
        lifecycle_manager=lifecycle_manager,
    )

@router.get(
    "/runs",
    response_model=DetectionRunListResponse,
    status_code=status.HTTP_200_OK,
    summary="List persisted detection runs",
)
def list_detection_runs(
    db: DbDep,
    dataset_id: Annotated[int | None, Query(ge=1)] = None,
    graph_id: Annotated[int | None, Query(ge=1)] = None,
    status_filter: Annotated[DetectionRunStatus | None, Query(alias="status")] = None,
    inference_mode: Annotated[Literal["stage_a", "stage_b"] | None, Query()] = None,
    experiment_id: Annotated[str | None, Query(min_length=1, max_length=128)] = None,
    lineage_id: Annotated[str | None, Query(min_length=1, max_length=128)] = None,
    model_version_id: Annotated[str | None, Query(min_length=1, max_length=32)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> DetectionRunListResponse:
    return _detection_service.list_detection_runs(
        db=db,
        dataset_id=dataset_id,
        graph_id=graph_id,
        status_filter=status_filter,
        inference_mode=inference_mode,
        experiment_id=experiment_id,
        lineage_id=lineage_id,
        model_version_id=model_version_id,
        offset=offset,
        limit=limit,
    )

@router.post(
    "/runs/{run_id}/alerts/generate",
    response_model=AlertGenerationResponse,
    status_code=status.HTTP_200_OK,
    summary="Idempotently verify artifacts and backfill alerts/provenance for a completed detection run",
)
def generate_detection_run_alerts(
    run_id: Annotated[int, Path(ge=1)],
    settings: SettingsDep,
    db: DbDep,
) -> AlertGenerationResponse:
    rec = _alert_service.reconcile_detection_run_alerts(
        run_id=run_id,
        db=db,
        settings=settings,
        commit=True,
    )
    return AlertGenerationResponse(
        run_id=rec.run_id,
        provenance_created=rec.provenance_created,
        created_count=rec.created_count,
        existing_count=rec.existing_count,
        suppressed_count=rec.suppressed_count,
        total_alerts_for_run=rec.total_alerts_for_run,
    )

@router.get(
    "/runs/{run_id}",
    response_model=DetectionRunDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Get detection run metadata and summary counts",
)
def get_detection_run(
    run_id: int,
    db: DbDep,
) -> DetectionRunDetailResponse:
    return _detection_service.get_detection_run(run_id=run_id, db=db)

@router.get(
    "/runs/{run_id}/predictions",
    response_model=FlowPredictionPage,
    status_code=status.HTTP_200_OK,
    summary="Get paginated per-flow predictions for a completed detection run",
)
def get_detection_run_predictions(
    run_id: int,
    settings: SettingsDep,
    db: DbDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    category: Annotated[PredictionCategoryType | None, Query()] = None,
    predicted_class: Annotated[str | None, Query()] = None,
    sort_by: Annotated[PredictionSortField, Query()] = "flow_id",
    sort_order: Annotated[SortOrder, Query()] = "asc",
) -> FlowPredictionPage:
    return _detection_service.get_run_predictions(
        run_id=run_id,
        db=db,
        settings=settings,
        offset=offset,
        limit=limit,
        category=category,
        predicted_class=predicted_class,
        sort_by=sort_by,
        sort_order=sort_order,
    )

@router.post(
    "/runs/{run_id}/explanations/flows/{flow_id}",
    response_model=FlowExplanationResponse,
    status_code=status.HTTP_200_OK,
    summary="Compute or retrieve a local faithful KernelSHAP explanation for one detected flow",
)
def explain_detection_flow(
    run_id: Annotated[int, Path(ge=1)],
    flow_id: int,
    settings: SettingsDep,
    db: DbDep,
    lifecycle_manager: LifecycleDep,
    request: Annotated[ExplainFlowRequest | None, Body()] = None,
) -> FlowExplanationResponse:
    effective_request = request if request is not None else ExplainFlowRequest()
    return _explainability_service.explain_flow(
        run_id=run_id,
        flow_id=flow_id,
        request=effective_request,
        settings=settings,
        db=db,
        lifecycle_manager=lifecycle_manager,
    )

@router.get(
    "/runs/{run_id}/explanations/flows/{flow_id}",
    response_model=FlowExplanationResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve a previously cached historical KernelSHAP explanation (read-only)",
)
def get_cached_flow_explanation(
    run_id: Annotated[int, Path(ge=1)],
    flow_id: int,
    settings: SettingsDep,
    db: DbDep,
    target_mode: Annotated[ExplainTargetMode, Query()] = "auto",
    background_mode: Annotated[BackgroundMode, Query()] = "train_preprocessor_baseline",
    reference_dataset_id: Annotated[int | None, Query(ge=1)] = None,
    reference_graph_id: Annotated[int | None, Query(ge=1)] = None,
    max_background_samples: Annotated[int, Query(ge=1, le=64)] = 16,
    nsamples: Annotated[int | None, Query(ge=32, le=2048)] = None,
    seed: Annotated[int | None, Query(ge=0, le=2**31 - 1)] = None,
) -> FlowExplanationResponse:
    lookup_request = ExplainFlowRequest(
        target_mode=target_mode,
        background_mode=background_mode,
        reference_dataset_id=reference_dataset_id,
        reference_graph_id=reference_graph_id,
        max_background_samples=max_background_samples,
        nsamples=nsamples,
        seed=seed,
        use_cache=True,
        force_recompute=False,
    )
    return _explainability_service.get_cached_explanation(
        run_id=run_id,
        flow_id=flow_id,
        request=lookup_request,
        settings=settings,
        db=db,
    )

@router.post(
    "/runs/{run_id}/explanations/global",
    response_model=GlobalFlowExplanationResponse,
    status_code=status.HTTP_200_OK,
    summary="Compute or retrieve a bounded stratified global KernelSHAP summary for a detection run",
)
def explain_detection_run_global(
    run_id: Annotated[int, Path(ge=1)],
    settings: SettingsDep,
    db: DbDep,
    lifecycle_manager: LifecycleDep,
    request: Annotated[ExplainGlobalRequest | None, Body()] = None,
) -> GlobalFlowExplanationResponse:
    effective_request = request if request is not None else ExplainGlobalRequest()
    return _global_explainability_service.explain_run_global(
        run_id=run_id,
        request=effective_request,
        settings=settings,
        db=db,
        lifecycle_manager=lifecycle_manager,
    )

@router.post(
    "/runs/{run_id}/explanations/global/jobs",
    response_model=GlobalExplanationJobStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit or deduplicate a background global SHAP job for a detection run",
)
def submit_detection_run_global_job(
    run_id: Annotated[int, Path(ge=1)],
    settings: SettingsDep,
    db: DbDep,
    lifecycle_manager: LifecycleDep,
    request: Annotated[ExplainGlobalRequest | None, Body()] = None,
) -> GlobalExplanationJobStatusResponse:
    effective_request = request if request is not None else ExplainGlobalRequest()
    return _global_explainability_service.submit_run_global_job(
        run_id=run_id,
        request=effective_request,
        settings=settings,
        db=db,
        lifecycle_manager=lifecycle_manager,
    )

@router.get(
    "/runs/{run_id}/explanations/global/jobs",
    response_model=GlobalExplanationJobStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve active or latest background global SHAP job status for a detection run",
)
def get_latest_detection_run_global_job(
    run_id: Annotated[int, Path(ge=1)],
) -> GlobalExplanationJobStatusResponse:
    return _global_explainability_service.get_latest_run_global_job_status(run_id=run_id)

@router.get(
    "/runs/{run_id}/explanations/global/jobs/{job_id}",
    response_model=GlobalExplanationJobStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Poll a background global SHAP job status and progress",
)
def get_detection_run_global_job(
    run_id: Annotated[int, Path(ge=1)],
    job_id: Annotated[str, Path(min_length=1, max_length=64)],
) -> GlobalExplanationJobStatusResponse:
    return _global_explainability_service.get_run_global_job_status(run_id=run_id, job_id=job_id)

@router.get(
    "/runs/{run_id}/explanations/global",
    response_model=GlobalFlowExplanationResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve a previously cached run-level global SHAP explanation (read-only)",
)
def get_cached_detection_run_global(
    run_id: Annotated[int, Path(ge=1)],
    settings: SettingsDep,
    db: DbDep,
    target_mode: Annotated[ExplainTargetMode, Query()] = "auto",
    background_mode: Annotated[BackgroundMode, Query()] = "train_preprocessor_baseline",
    reference_dataset_id: Annotated[int | None, Query(ge=1)] = None,
    reference_graph_id: Annotated[int | None, Query(ge=1)] = None,
    max_background_samples: Annotated[int, Query(ge=1, le=64)] = 16,
    max_samples: Annotated[int | None, Query(ge=1, le=256)] = None,
    min_stratum_samples: Annotated[int | None, Query(ge=1, le=32)] = None,
    sampling_strategy: Annotated[SamplingStrategy, Query()] = "class_balanced",
    nsamples: Annotated[int | None, Query(ge=32, le=2048)] = None,
    seed: Annotated[int | None, Query(ge=0, le=2**31 - 1)] = None,
) -> GlobalFlowExplanationResponse:
    return _global_explainability_service.get_cached_run_global_explanation(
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

@router.get(
    "/runs/{baseline_run_id}/explanations/global/compare/{candidate_run_id}",
    response_model=GlobalExplanationComparisonResponse,
    status_code=status.HTTP_200_OK,
    summary="Compare two cached run-level global SHAP explanations (e.g., Stage A vs. Stage B)",
)
def compare_detection_run_globals(
    baseline_run_id: Annotated[int, Path(ge=1)],
    candidate_run_id: Annotated[int, Path(ge=1)],
    settings: SettingsDep,
    db: DbDep,
    target_mode: Annotated[ExplainTargetMode, Query()] = "auto",
    background_mode: Annotated[BackgroundMode, Query()] = "train_preprocessor_baseline",
    reference_dataset_id: Annotated[int | None, Query(ge=1)] = None,
    reference_graph_id: Annotated[int | None, Query(ge=1)] = None,
    max_background_samples: Annotated[int, Query(ge=1, le=64)] = 16,
    max_samples: Annotated[int | None, Query(ge=1, le=256)] = None,
    min_stratum_samples: Annotated[int | None, Query(ge=1, le=32)] = None,
    sampling_strategy: Annotated[SamplingStrategy, Query()] = "class_balanced",
    nsamples: Annotated[int | None, Query(ge=32, le=2048)] = None,
    seed: Annotated[int | None, Query(ge=0, le=2**31 - 1)] = None,
) -> GlobalExplanationComparisonResponse:
    return _global_explainability_service.compare_cached_run_globals(
        baseline_run_id=baseline_run_id,
        candidate_run_id=candidate_run_id,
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

@router.post(
    "/datasets/{dataset_id}/explanations/global",
    response_model=DatasetGlobalExplanationResponse,
    status_code=status.HTTP_200_OK,
    summary="Assemble and cache a single-dataset global SHAP summary from a verified run global cache",
)
def explain_dataset_global(
    dataset_id: Annotated[int, Path(ge=1)],
    settings: SettingsDep,
    db: DbDep,
    request: Annotated[DatasetGlobalExplainRequest | None, Body()] = None,
) -> DatasetGlobalExplanationResponse:
    effective_request = request if request is not None else DatasetGlobalExplainRequest()
    return _global_explainability_service.explain_dataset_global(
        dataset_id=dataset_id,
        request=effective_request,
        settings=settings,
        db=db,
    )

@router.get(
    "/datasets/{dataset_id}/explanations/global",
    response_model=DatasetGlobalExplanationResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve a cached dataset-scoped global SHAP explanation (read-only)",
)
def get_cached_dataset_global(
    dataset_id: Annotated[int, Path(ge=1)],
    settings: SettingsDep,
    db: DbDep,
    run_id: Annotated[int | None, Query(ge=1)] = None,
    inference_mode: Annotated[Literal["stage_a", "stage_b"] | None, Query()] = None,
    model_version_id: Annotated[str | None, Query()] = None,
    target_mode: Annotated[ExplainTargetMode, Query()] = "auto",
    background_mode: Annotated[BackgroundMode, Query()] = "train_preprocessor_baseline",
    reference_dataset_id: Annotated[int | None, Query(ge=1)] = None,
    reference_graph_id: Annotated[int | None, Query(ge=1)] = None,
    max_background_samples: Annotated[int, Query(ge=1, le=64)] = 16,
    max_samples: Annotated[int | None, Query(ge=1, le=256)] = None,
    min_stratum_samples: Annotated[int | None, Query(ge=1, le=32)] = None,
    sampling_strategy: Annotated[SamplingStrategy, Query()] = "class_balanced",
    nsamples: Annotated[int | None, Query(ge=32, le=2048)] = None,
    seed: Annotated[int | None, Query(ge=0, le=2**31 - 1)] = None,
    require_minimum_coverage: Annotated[bool, Query()] = False,
) -> DatasetGlobalExplanationResponse:
    return _global_explainability_service.get_cached_dataset_global_explanation(
        dataset_id=dataset_id,
        run_id=run_id,
        inference_mode=inference_mode,
        model_version_id=model_version_id,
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
        require_minimum_coverage=require_minimum_coverage,
        settings=settings,
        db=db,
    )

@router.post(
    "/explanations/global/datasets",
    response_model=DatasetGlobalExplanationResponse,
    status_code=status.HTTP_200_OK,
    summary="Pool verified run-level global explanations across screened non-overlapping datasets",
)
def pool_multi_dataset_globals(
    request: MultiDatasetGlobalExplainRequest,
    settings: SettingsDep,
    db: DbDep,
) -> DatasetGlobalExplanationResponse:
    return _global_explainability_service.pool_multi_dataset_globals(
        request=request,
        settings=settings,
        db=db,
    )

@router.get(
    "/explanations/global/datasets/{corpus_cache_key}",
    response_model=DatasetGlobalExplanationResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve a cached pooled multi-dataset global SHAP summary by cache key (read-only)",
)
def get_cached_corpus_global(
    corpus_cache_key: Annotated[str, Path(pattern=r"^[0-9a-f]{64}$")],
    settings: SettingsDep,
    db: DbDep,
) -> DatasetGlobalExplanationResponse:
    return _global_explainability_service.get_cached_corpus_global_explanation(
        corpus_cache_key=corpus_cache_key,
        settings=settings,
        db=db,
    )
