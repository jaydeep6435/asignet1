
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

AlertType = Literal["KNOWN_ATTACK", "NOVEL_ATTACK", "ZERO_DAY_CANDIDATE"]
AlertCategory = Literal["KNOWN_ATTACK", "NOVEL_ATTACK", "UNKNOWN"]
TriagePriority = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
AlertStatus = Literal["NEW", "ACKNOWLEDGED", "INVESTIGATING", "RESOLVED", "FALSE_POSITIVE"]
AnalystVerdict = Literal[
    "UNREVIEWED",
    "CONFIRMED_KNOWN_ATTACK",
    "CONFIRMED_ZERO_DAY",
    "BENIGN_FALSE_POSITIVE",
    "INCONCLUSIVE",
]
AlertSortField = Literal["created_at", "updated_at", "score_margin", "triage_priority"]
SortOrder = Literal["asc", "desc"]

class AlertFlowSnapshotSchema(BaseModel):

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

class AlertModelEvidenceSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    predicted_category: AlertCategory
    predicted_class: str | None = None
    is_model_confirmed_attack: bool
    max_similarity: float
    threshold: float
    score_margin: float
    triage_priority: TriagePriority = Field(
        ...,
        description=(
            "Heuristic queue priority derived from model similarity distance to threshold; "
            "does not represent real-world operational severity or attack impact."
        ),
    )
    priority_basis: str = Field(
        default="model_score_margin_heuristic",
        description="Explicit indicator documenting heuristic priority basis.",
    )
    priority_rationale: str
    experiment_id: str
    lineage_id: str | None = None
    model_version_id: str | None = None
    inference_mode: Literal["stage_a", "stage_b"]
    bundle_provenance_sha256: str | None = None

class AlertRunProvenanceSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    detection_run_id: int
    dataset_id: int
    dataset_filename: str | None = None
    graph_id: int
    preprocessing_run_id: int
    experiment_id: str
    experiment_name: str
    lineage_id: str | None = None
    model_version_id: str | None = None
    inference_mode: Literal["stage_a", "stage_b"]
    zero_day_protocol: str
    threshold: float
    bundle_provenance_sha256: str | None = None
    checkpoint_filename: str | None = None
    artifact_file_hashes: dict[str, Any] | None = None
    runtime_state_hashes: dict[str, Any] | None = None
    predictions_sha256: str
    summary_sha256: str
    alerts_generated_count: int = Field(..., ge=0)
    alerts_suppressed_count: int = Field(..., ge=0)
    alert_policy_version: str
    created_at: datetime

class AlertAuditEventSchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    id: int
    alert_id: int
    event_type: str
    old_status: AlertStatus | None = None
    new_status: AlertStatus
    old_verdict: AnalystVerdict | None = None
    new_verdict: AnalystVerdict | None = None
    old_confirmed_label: str | None = None
    new_confirmed_label: str | None = None
    note: str | None = None
    actor_id: str
    created_at: datetime

class AlertSummarySchema(BaseModel):

    model_config = ConfigDict(extra="forbid")

    id: int
    alert_uid: str
    detection_run_id: int
    dataset_id: int
    graph_id: int
    preprocessing_run_id: int
    alert_type: AlertType
    dedup_fingerprint: str
    flow: AlertFlowSnapshotSchema
    model_evidence: AlertModelEvidenceSchema
    status: AlertStatus
    analyst_verdict: AnalystVerdict
    confirmed_attack_label: str | None = None
    analyst_notes: str | None = None
    assigned_to: str | None = None
    last_updated_by: str | None = None
    created_at: datetime
    updated_at: datetime
    acknowledged_at: datetime | None = None
    resolved_at: datetime | None = None

class AlertDetailResponse(AlertSummarySchema):

    model_config = ConfigDict(extra="forbid")

    run_provenance: AlertRunProvenanceSchema | None = None
    audit_history: list[AlertAuditEventSchema] = Field(default_factory=list)

class AlertListResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    total: int = Field(..., ge=0)
    offset: int = Field(..., ge=0)
    limit: int = Field(..., ge=1)
    has_more: bool
    alerts: list[AlertSummarySchema] = Field(default_factory=list)

class AlertSummaryStatsResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    detection_run_id: int | None = None
    dataset_id: int | None = None
    total_alerts: int = Field(..., ge=0)
    by_status: dict[str, int]
    by_triage_priority: dict[str, int]
    by_alert_type: dict[str, int]
    by_predicted_category: dict[str, int]
    by_analyst_verdict: dict[str, int]
    model_confirmed_attack_count: int = Field(..., ge=0)
    zero_day_candidate_count: int = Field(..., ge=0)
    priority_basis: str = Field(default="model_score_margin_heuristic")

class AlertTriageUpdateRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    status: AlertStatus | None = None
    analyst_verdict: AnalystVerdict | None = None
    confirmed_attack_label: str | None = Field(default=None, max_length=128)
    analyst_notes: str | None = Field(default=None, max_length=2000)
    assigned_to: str | None = Field(default=None, max_length=128)
    expected_updated_at: datetime | None = Field(
        default=None,
        description="Optional client optimistic-concurrency timestamp guard.",
    )

class AlertGenerationResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    run_id: int
    provenance_created: bool
    created_count: int = Field(..., ge=0)
    existing_count: int = Field(..., ge=0)
    suppressed_count: int = Field(..., ge=0)
    total_alerts_for_run: int = Field(..., ge=0)
