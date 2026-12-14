"""Pydantic schemas for system health and project info endpoints."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response model for GET /api/v1/health."""

    status: Literal["healthy", "degraded"] = Field(..., description="API health status")
    application: str = Field(..., description="Application display name")
    version: str = Field(..., description="Application version")
    environment: str = Field(..., description="Active environment name")
    database: Literal["connected", "disconnected"] = Field(
        ..., description="Database connectivity state"
    )
    timestamp: datetime = Field(..., description="UTC timestamp of health evaluation")


class PipelineStageInfo(BaseModel):
    """Metadata describing one planned stage of the Zero-Day IDS architecture."""

    order: int = Field(..., ge=1, description="Sequential stage order")
    name: str = Field(..., description="Stage name")
    status: Literal["not_implemented", "planned", "ready"] = Field(
        ..., description="Current implementation status"
    )
    description: str = Field(..., description="Concise summary of the stage role")


class InfoResponse(BaseModel):
    """Response model for GET /api/v1/info."""

    application: str = Field(..., description="Application display name")
    project_title: str = Field(..., description="Full research/project title")
    version: str = Field(..., description="Application semantic version")
    environment: str = Field(..., description="Active runtime environment")
    milestone: str = Field(..., description="Current development milestone")
    ml_engine_status: Literal["not_implemented"] = Field(
        ..., description="Explicit status of ML detection capabilities"
    )
    summary: str = Field(..., description="High-level description of current scope")
    planned_architecture: list[PipelineStageInfo] = Field(
        ..., description="10-stage target architecture from project specification"
    )
