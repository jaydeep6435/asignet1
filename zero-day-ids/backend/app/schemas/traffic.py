"""Pydantic schemas for traffic dataset upload and listing endpoints."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DatasetFileType = Literal["pcap", "pcapng", "csv"]
DatasetStatus = Literal[
    "uploaded",
    "processing",
    "preprocessed",
    "graph_ready",
    "failed",
]


class TrafficDatasetResponse(BaseModel):
    """Public dataset metadata returned by upload and listing endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: int = Field(..., description="Unique dataset identifier")
    filename: str = Field(..., description="Original uploaded filename")
    file_type: DatasetFileType = Field(..., description="Validated file format")
    file_size_bytes: int = Field(..., ge=1, description="Uploaded file size in bytes")
    status: DatasetStatus = Field(..., description="Current dataset lifecycle status")
    file_hash: str = Field(..., description="SHA-256 digest of the uploaded file")
    error_message: str | None = Field(
        default=None,
        description="Optional failure details if processing failed",
    )
    created_at: datetime = Field(..., description="UTC creation timestamp")
    updated_at: datetime = Field(..., description="UTC last update timestamp")


class TrafficDatasetListResponse(BaseModel):
    """Response payload for GET /api/v1/traffic/datasets."""

    total: int = Field(..., ge=0, description="Total number of registered datasets")
    datasets: list[TrafficDatasetResponse] = Field(
        ..., description="Registered traffic datasets"
    )
