
from typing import Annotated

from fastapi import APIRouter, Depends, Header, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.database.session import get_db
from app.schemas.system import (
    HealthResponse,
    InfoResponse,
    SystemResetRequest,
    SystemResetResponse,
)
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
    return _system_service.get_health(settings=settings, db=db)

@router.get(
    "/info",
    response_model=InfoResponse,
    summary="Retrieve project metadata and development stage",
)
def read_info(
    settings: Annotated[Settings, Depends(get_settings)],
) -> InfoResponse:
    return _system_service.get_info(settings=settings)

@router.post(
    "/system/reset",
    response_model=SystemResetResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticated full system reset preserving active models, schema, and backup archive",
)
def reset_system(
    request: SystemResetRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    db: Annotated[Session, Depends(get_db)],
    x_aegis_operator_id: Annotated[str | None, Header()] = None,
    x_aegis_operator_token: Annotated[str | None, Header()] = None,
) -> SystemResetResponse:
    return _system_service.reset_system(
        request=request,
        operator_id=x_aegis_operator_id,
        operator_token=x_aegis_operator_token,
        settings=settings,
        db=db,
    )
