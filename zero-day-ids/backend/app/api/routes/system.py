"""System health and project information API routes."""

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.database.session import get_db
from app.schemas.system import HealthResponse, InfoResponse
from app.services.system_service import SystemService

router = APIRouter(tags=["System"])
_system_service = SystemService()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Check API and database health",
)
def read_health(
    settings: Annotated[Settings, Depends(get_settings)],
    db: Annotated[Session, Depends(get_db)],
) -> HealthResponse:
    """Return structured application health and environment status."""
    return _system_service.get_health(settings=settings, db=db)


@router.get(
    "/info",
    response_model=InfoResponse,
    summary="Retrieve project metadata and development stage",
)
def read_info(
    settings: Annotated[Settings, Depends(get_settings)],
) -> InfoResponse:
    """Return project context, current milestone, and target pipeline stages."""
    return _system_service.get_info(settings=settings)
