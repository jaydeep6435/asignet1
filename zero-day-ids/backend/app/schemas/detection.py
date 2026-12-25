
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DetectionRunStatus = Literal["running", "completed", "failed"]
PredictionCategoryType = Literal["NORMAL", "KNOWN_ATTACK", "UNKNOWN", "NOVEL_ATTACK"]
PredictionSortField = Literal["flow_id", "max_similarity", "flow_start_ts"]
SortOrder = Literal["asc", "desc"]

class RunDetectionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    dataset_id: int = Field(..., ge=1, description="Target TrafficDataset ID")
    graph_id: int | None = Field(
        default=None,
        ge=1,
        description="Optional completed TrafficGraph ID belonging to dataset_id",
    )
    preprocessing_run_id: int | None = Field(
        default=None,
        ge=1,
        description="Optional completed PreprocessingRun ID used if auto-building a graph",
    )
    auto_build_graph: bool = Field(
        default=True,
        description="Automatically run M2.4 build_dataset_graph() when dataset is preprocessed without a graph",
    )
    include_predictions: bool = Field(
        default=True,
        description="Whether to include the initial paginated flow predictions slice in the response",
    )
    prediction_limit: int = Field(
        default=100,
        ge=1,
        le=1000,
        description="Maximum number of initial per-flow predictions returned inline",
    )
    idempotency_key: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[\x20-\x7e]*\S[\x20-\x7e]*$",
        description="Optional client retry key scoping detection idempotency",
    )

class DetectionModelProvenance(BaseModel):

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    experiment_name: str
    lineage_id: str | None = None
    model_version_id: str | None = None
    inference_mode: Literal["stage_a", "stage_b"]
    zero_day_protocol: str
    threshold: float

class DetectionSummaryCounts(BaseModel):

    model_config = ConfigDict(extra="forbid")

    total_flows: int = Field(..., ge=0)
    normal_count: int = Field(..., ge=0)
    known_attack_count: int = Field(..., ge=0)
    unknown_count: int = Field(..., ge=0)
    novel_attack_count: int = Field(..., ge=0)
    class_counts: dict[str, int] = Field(default_factory=dict)
    unknown_rate: float = Field(..., ge=0.0, le=1.0)
    attack_rate: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Fraction classified as KNOWN_ATTACK or NOVEL_ATTACK (excludes UNKNOWN)",
    )

class FlowPredictionItem(BaseModel):

    model_config = ConfigDict(extra="forbid")

    flow_id: int
    edge_id: int
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    protocol: str
    flow_start_ts: float | None = None
    flow_end_ts: float | None = None
    category: PredictionCategoryType
    predicted_class: str | None = None
    max_similarity: float
    threshold: float

class FlowPredictionPage(BaseModel):

    model_config = ConfigDict(extra="forbid")

    run_id: int
    total: int = Field(..., ge=0)
    offset: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    has_more: bool
    items: list[FlowPredictionItem] = Field(default_factory=list)

class DetectionRunSummary(BaseModel):

    model_config = ConfigDict(extra="forbid")

    run_id: int
    dataset_id: int
    dataset_filename: str | None = None
    graph_id: int
    preprocessing_run_id: int
    run_number: int
    status: DetectionRunStatus
    model: DetectionModelProvenance
    summary: DetectionSummaryCounts | None = None
    duration_ms: float | None = None
    bundle_provenance_sha256: str | None = None
    predictions_sha256: str | None = None
    alerts_generated_count: int | None = None
    alerts_suppressed_count: int | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    completed_at: datetime | None = None

class DetectionRunListResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    total: int = Field(..., ge=0)
    offset: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    runs: list[DetectionRunSummary] = Field(default_factory=list)

class DetectionRunDetailResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    run_id: int
    dataset_id: int
    dataset_filename: str | None = None
    graph_id: int
    preprocessing_run_id: int
    run_number: int
    status: DetectionRunStatus
    model: DetectionModelProvenance
    summary: DetectionSummaryCounts | None = None
    duration_ms: float | None = None
    bundle_provenance_sha256: str | None = None
    predictions_sha256: str | None = None
    alerts_generated_count: int | None = None
    alerts_suppressed_count: int | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    completed_at: datetime | None = None
    predictions: FlowPredictionPage | None = None
