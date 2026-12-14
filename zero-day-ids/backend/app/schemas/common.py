"""Common shared Pydantic schemas."""

from typing import Any

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    """Standard structured API error payload."""

    error: str = Field(..., description="Machine-readable error code")
    message: str = Field(..., description="Human-readable error summary")
    details: Any | None = Field(default=None, description="Optional diagnostic details")
