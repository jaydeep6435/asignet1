
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

_SAFE_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
_VERSION_ID_PATTERN = r"^v\d{4}$"
_SHA256_PATTERN = r"^[0-9a-f]{64}$"

class LoadModelRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    experiment_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=_SAFE_ID_PATTERN,
        description="Identifier of a trained baseline experiment directory",
    )
    lineage_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=_SAFE_ID_PATTERN,
        description="Optional Stage B lineage identifier whose active version should be loaded",
    )
    verify_checksums: bool = Field(
        default=True,
        description="Verify SHA-256 digests and sizes before activating model artifacts",
    )

class ModelStatusResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    status: Literal["loaded", "unloaded"] = Field(
        ..., description="Whether a verified model bundle is currently active in memory"
    )
    inference_mode: Literal["stage_a", "stage_b"] | None = Field(
        default=None, description="Active inference mode when loaded"
    )
    experiment_id: str | None = Field(default=None, description="Active baseline experiment ID")
    experiment_name: str | None = Field(default=None, description="Human-readable experiment name")
    lineage_id: str | None = Field(default=None, description="Active continual lineage ID when loaded")
    active_version_id: str | None = Field(
        default=None, description="Active version ID inside the loaded continual lineage"
    )
    zero_day_protocol: str | None = Field(
        default=None, description="Zero-day protocol recorded by the loaded baseline"
    )
    checkpoint_filename: str | None = Field(
        default=None, description="Verified encoder checkpoint filename"
    )
    threshold: float | None = Field(
        default=None, description="Validation-calibrated unknown rejection threshold"
    )
    inequality: str | None = Field(
        default=None, description="Similarity inequality rule for UNKNOWN rejection"
    )
    normal_classes: list[str] = Field(
        default_factory=list, description="Normal/benign classes configured in calibration"
    )
    known_classes: list[str] = Field(
        default_factory=list, description="Registered Stage A known classes"
    )
    novel_classes: list[str] = Field(
        default_factory=list, description="Registered Stage B novel classes"
    )
    withheld_classes: list[str] = Field(
        default_factory=list, description="Withheld classes excluded during baseline training"
    )
    checksums_verified: bool = Field(
        default=False, description="Whether artifact SHA-256 checksums were verified on load"
    )
    loaded_at: datetime | None = Field(
        default=None, description="UTC timestamp when the active bundle was loaded"
    )

class BaselineExperimentSummary(BaseModel):

    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(..., description="Experiment directory identifier")
    experiment_name: str | None = Field(default=None, description="Configured experiment name")
    created_at: str | None = Field(default=None, description="Baseline manifest creation timestamp")
    model_architecture: str | None = Field(default=None, description="Encoder architecture name")
    zero_day_protocol: str | None = Field(default=None, description="Split protocol")
    withheld_classes: list[str] = Field(default_factory=list, description="Withheld classes")
    known_classes: list[str] = Field(default_factory=list, description="Known classes in prototype bank")
    threshold: float | None = Field(default=None, description="Calibrated rejection threshold")
    checkpoint_filename: str | None = Field(default=None, description="Selected checkpoint filename")
    has_valid_manifest: bool = Field(..., description="Whether baseline_manifest.json parsed cleanly")
    error_summary: str | None = Field(
        default=None, description="Sanitized validation note if experiment bundle is incomplete"
    )

class BaselineExperimentListResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    total: int = Field(..., ge=0, description="Total experiment directories inspected")
    experiments: list[BaselineExperimentSummary] = Field(
        default_factory=list, description="Discovered baseline experiments ordered newest first"
    )

class DbFlowIdentity(BaseModel):

    model_config = ConfigDict(extra="forbid")

    kind: Literal["db_run"] = "db_run"
    dataset_id: int = Field(..., ge=1)
    preprocessing_run_id: int = Field(..., ge=1)
    flow_id: int = Field(..., ge=0)
    source_sha256: str | None = Field(default=None, pattern=_SHA256_PATTERN)

class OfflineBaselineFlowIdentity(BaseModel):

    model_config = ConfigDict(extra="forbid")

    kind: Literal["offline_baseline"] = "offline_baseline"
    experiment_id: str = Field(..., min_length=1, max_length=128, pattern=_SAFE_ID_PATTERN)
    source_sha256: str = Field(..., pattern=_SHA256_PATTERN)
    flow_id: int = Field(..., ge=0)

class SourceContentIdentity(BaseModel):

    model_config = ConfigDict(extra="forbid")

    source_sha256: str = Field(..., pattern=_SHA256_PATTERN)
    flow_id: int = Field(..., ge=0)

class DbFlowRef(BaseModel):

    model_config = ConfigDict(extra="forbid")

    dataset_id: int = Field(..., ge=1)
    flow_id: int = Field(..., ge=0)

class ParentModelFingerprintSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    checkpoint_sha256: str = Field(..., pattern=_SHA256_PATTERN)
    preprocessor_sha256: str = Field(..., pattern=_SHA256_PATTERN)
    model_config_sha256: str = Field(..., pattern=_SHA256_PATTERN)
    prototype_bank_sha256: str = Field(..., pattern=_SHA256_PATTERN)
    threshold_calibration_sha256: str = Field(..., pattern=_SHA256_PATTERN)
    lineage_id: str
    active_version_id: str = Field(..., pattern=_VERSION_ID_PATTERN)
    active_manifest_sha256: str = Field(..., pattern=_SHA256_PATTERN)
    historical_support_ledger_sha256: str = Field(..., pattern=_SHA256_PATTERN)
    composite_digest: str = Field(..., pattern=_SHA256_PATTERN)

class LineageBootstrapRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    lineage_id: str = Field(..., min_length=1, max_length=128, pattern=_SAFE_ID_PATTERN)
    experiment_id: str = Field(..., min_length=1, max_length=128, pattern=_SAFE_ID_PATTERN)
    baseline_dataset_id: int | None = Field(default=None, ge=1)
    reason: str = Field(
        default="Bootstrap verified baseline lineage",
        min_length=1,
        max_length=512,
    )
    activate: bool = Field(
        default=True,
        description="Activate the verified bootstrapped version in runtime memory immediately",
    )

class LineageSummaryResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    lineage_id: str
    experiment_id: str
    experiment_name: str
    zero_day_protocol: str
    baseline_origin: Literal["offline_baseline", "db_registered"]
    baseline_dataset_id: int | None = None
    baseline_preprocessing_run_id: int | None = None
    baseline_source_sha256: str
    active_version_id: str
    previous_version_id: str | None = None
    status: str
    known_classes: list[str] = Field(default_factory=list)
    novel_classes: list[str] = Field(default_factory=list)
    historical_support_count: int = Field(..., ge=0)
    historical_support_ledger_sha256: str
    last_operation_id: str | None = None
    last_operation_type: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    active_runtime: ModelStatusResponse | None = None

class LineageListResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    total: int = Field(..., ge=0)
    lineages: list[LineageSummaryResponse] = Field(default_factory=list)

class RegressionGatesInput(BaseModel):

    model_config = ConfigDict(extra="forbid")

    max_old_macro_f1_drop: float = Field(default=0.02, ge=0.0, le=1.0)
    max_benign_attack_increase: float = Field(default=0.01, ge=0.0, le=1.0)
    min_new_class_recall: float = Field(default=0.50, ge=0.0, le=1.0)

class AdaptationProposalCreateRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    lineage_id: str = Field(..., min_length=1, max_length=128, pattern=_SAFE_ID_PATTERN)
    new_class_name: str = Field(..., min_length=1, max_length=128)
    support_dataset_id: int = Field(..., ge=1)
    support_flow_ids: list[int] = Field(..., min_length=5)
    evaluation_dataset_id: int = Field(..., ge=1)
    evaluation_flow_ids: list[int] = Field(..., min_length=1)
    reserved_query_flows: list[DbFlowRef] = Field(default_factory=list)
    min_support_shots: int = Field(default=5, ge=5)
    reason: str = Field(..., min_length=1, max_length=512)
    idempotency_key: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=_SAFE_ID_PATTERN,
    )
    regression_gates: RegressionGatesInput = Field(default_factory=RegressionGatesInput)

class AdaptationApprovalRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(..., min_length=1, max_length=512)
    activate: bool = Field(default=True)

class AdaptationRejectionRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(..., min_length=1, max_length=512)

class AdaptationProposalResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    proposal_uuid: str
    lineage_id: str
    status: str
    parent_version_id: str
    candidate_version_id: str | None = None
    promoted_version_id: str | None = None
    new_class_name: str
    normalized_class_name: str
    assigned_class_id: int | None = None
    support_dataset_id: int
    support_preprocessing_run_id: int
    support_flow_count: int
    evaluation_dataset_id: int
    evaluation_preprocessing_run_id: int
    evaluation_flow_count: int
    reserved_flow_count: int
    parent_model_fingerprint_sha256: str
    parent_model_fingerprint: ParentModelFingerprintSchema
    min_support_shots: int
    regression_passed: bool
    old_class_macro_f1_delta: float | None = None
    benign_as_attack_delta: float | None = None
    new_class_recall: float | None = None
    failed_gates: list[str] = Field(default_factory=list)
    proposed_by: str
    proposal_reason: str
    proposal_timestamp: datetime
    approval_status: str
    reviewed: bool
    approved_by: str | None = None
    approval_reason: str | None = None
    approval_timestamp: datetime | None = None
    promoted_manifest_sha256: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    active_runtime: ModelStatusResponse | None = None
    created_at: datetime
    updated_at: datetime

class AdaptationProposalListResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    total: int = Field(..., ge=0)
    proposals: list[AdaptationProposalResponse] = Field(default_factory=list)

class LineageRollbackRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    target_version_id: str = Field(..., pattern=_VERSION_ID_PATTERN)
    reason: str = Field(..., min_length=1, max_length=512)
    operation_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=_SAFE_ID_PATTERN,
    )
    activate: bool = Field(default=True)

class LineageRecoverRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    target_version_id: str | None = Field(default=None, pattern=_VERSION_ID_PATTERN)
    reason: str = Field(..., min_length=1, max_length=512)
    operation_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=_SAFE_ID_PATTERN,
    )
    activate: bool = Field(default=True)

class InactiveVersionInspectionItem(BaseModel):

    model_config = ConfigDict(extra="forbid")

    version_id: str
    classification: str
    recoverable: bool
    integrity_valid: bool
    encoder_compatible: bool | None = None
    parent_version_id: str | None = None
    added_class_name: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    uncertainty_reason: str | None = None

class LineageRecoveryResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    lineage_id: str
    operation_type: Literal["rollback", "recover"]
    status: str
    active_version_id: str | None = None
    previous_version_id: str | None = None
    audit_recorded: bool
    idempotent_noop: bool = False
    inactive_versions: list[InactiveVersionInspectionItem] = Field(default_factory=list)
    recoverable_versions: list[str] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    active_runtime: ModelStatusResponse | None = None
