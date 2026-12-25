
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):

    status: Literal["healthy", "degraded"] = Field(..., description="API health status")
    application: str = Field(..., description="Application display name")
    version: str = Field(..., description="Application version")
    environment: str = Field(..., description="Active environment name")
    database: Literal["connected", "disconnected"] = Field(
        ..., description="Database connectivity state"
    )
    timestamp: datetime = Field(..., description="UTC timestamp of health evaluation")

class PipelineStageInfo(BaseModel):

    order: int = Field(..., ge=1, description="Sequential stage order")
    name: str = Field(..., description="Stage name")
    status: Literal[
        "implemented",
        "implemented_with_limitations",
        "experimental",
        "planned",
        "not_implemented",
    ] = Field(
        ..., description="Current implementation status"
    )
    description: str = Field(..., description="Concise summary of the stage role")

class InfoResponse(BaseModel):

    application: str = Field(..., description="Application display name")
    project_title: str = Field(..., description="Full research/project title")
    version: str = Field(..., description="Application semantic version")
    environment: str = Field(..., description="Active runtime environment")
    milestone: str = Field(..., description="Current development milestone")
    ml_engine_status: Literal["implemented", "not_implemented"] = Field(
        ..., description="Explicit status of ML detection capabilities"
    )
    summary: str = Field(..., description="High-level description of current scope")
    planned_architecture: list[PipelineStageInfo] = Field(
        ..., description="10-stage target architecture from project specification"
    )

class SystemResetRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    confirmation_phrase: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Must match the exact phrase 'RESET AEGISNET'",
    )
    idempotency_key: str | None = Field(
        default=None,
        max_length=128,
        description="Optional client idempotency key to prevent accidental duplicate resets",
    )

class SystemResetResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    status: Literal["reset", "partial_cleanup_pending"] = Field(
        ..., description="Reset completion status"
    )
    audit_record_id: int = Field(..., description="Retained SystemResetAudit record ID")
    backup_filename: str = Field(..., description="Immutable pre-reset database backup filename")
    backup_sha256: str = Field(..., description="SHA-256 digest of the verified pre-reset backup")
    deleted_counts: dict[str, int] = Field(
        default_factory=dict,
        description="Row counts deleted per operational/testing table",
    )
    deleted_files_count: int = Field(default=0, ge=0)
    cleanup_pending: bool = Field(
        default=False,
        description="True when post-commit filesystem cleanup had remaining staged items",
    )
    pending_cleanup_count: int = Field(default=0, ge=0)
    recovery_manifest_filename: str | None = Field(
        default=None,
        description="Recovery manifest filename inside backups_dir when cleanup_pending is True",
    )
    active_model_preserved: bool = Field(
        default=True,
        description="Confirms active model checkpoints and baseline artifacts remain untouched",
    )
    message: str = Field(..., description="Human-readable reset outcome summary")
