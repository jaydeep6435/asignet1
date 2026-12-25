
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Header, Path, Query, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.database.session import get_db
from app.schemas.alert import (
    AlertCategory,
    AlertDetailResponse,
    AlertListResponse,
    AlertSortField,
    AlertStatus,
    AlertSummaryStatsResponse,
    AlertTriageUpdateRequest,
    AlertType,
    AnalystVerdict,
    SortOrder,
    TriagePriority,
)
from app.services.alert_service import AlertService

router = APIRouter(prefix="/alerts", tags=["Alerts"])
_alert_service = AlertService()

SettingsDep = Annotated[Settings, Depends(get_settings)]
DbDep = Annotated[Session, Depends(get_db)]
OperatorIdHeader = Annotated[str | None, Header(alias="X-Aegis-Operator-Id")]
OperatorTokenHeader = Annotated[str | None, Header(alias="X-Aegis-Operator-Token")]

@router.get(
    "",
    response_model=AlertListResponse,
    status_code=status.HTTP_200_OK,
    summary="List persisted security alerts with filtering, sorting, and pagination",
)
def list_alerts(
    db: DbDep,
    status_filter: Annotated[AlertStatus | None, Query(alias="status")] = None,
    triage_priority: Annotated[TriagePriority | None, Query()] = None,
    alert_type: Annotated[AlertType | None, Query()] = None,
    predicted_category: Annotated[AlertCategory | None, Query()] = None,
    is_model_confirmed_attack: Annotated[bool | None, Query()] = None,
    analyst_verdict: Annotated[AnalystVerdict | None, Query()] = None,
    detection_run_id: Annotated[int | None, Query(ge=1)] = None,
    dataset_id: Annotated[int | None, Query(ge=1)] = None,
    experiment_id: Annotated[str | None, Query(min_length=1, max_length=128)] = None,
    model_version_id: Annotated[str | None, Query(min_length=1, max_length=32)] = None,
    predicted_class: Annotated[str | None, Query(min_length=1, max_length=128)] = None,
    ip_query: Annotated[str | None, Query(min_length=1, max_length=64)] = None,
    sort_by: Annotated[AlertSortField, Query()] = "created_at",
    sort_order: Annotated[SortOrder, Query()] = "desc",
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> AlertListResponse:
    return _alert_service.list_alerts(
        db=db,
        status_filter=status_filter,
        triage_priority=triage_priority,
        alert_type=alert_type,
        predicted_category=predicted_category,
        is_model_confirmed_attack=is_model_confirmed_attack,
        analyst_verdict=analyst_verdict,
        detection_run_id=detection_run_id,
        dataset_id=dataset_id,
        experiment_id=experiment_id,
        model_version_id=model_version_id,
        predicted_class=predicted_class,
        ip_query=ip_query,
        sort_by=sort_by,
        sort_order=sort_order,
        offset=offset,
        limit=limit,
    )

@router.get(
    "/summary",
    response_model=AlertSummaryStatsResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve aggregated alert counts across status, priority heuristic, and category",
)
def get_alert_summary(
    db: DbDep,
    detection_run_id: Annotated[int | None, Query(ge=1)] = None,
    dataset_id: Annotated[int | None, Query(ge=1)] = None,
) -> AlertSummaryStatsResponse:
    return _alert_service.get_alert_summary(
        db=db,
        detection_run_id=detection_run_id,
        dataset_id=dataset_id,
    )

@router.get(
    "/{alert_id}",
    response_model=AlertDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Retrieve full persisted alert detail, historical model provenance, and audit log",
)
def get_alert_detail(
    alert_id: Annotated[int, Path(ge=1)],
    db: DbDep,
) -> AlertDetailResponse:
    return _alert_service.get_alert_detail(alert_id=alert_id, db=db)

@router.patch(
    "/{alert_id}",
    response_model=AlertDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Update alert triage status, analyst verdict, notes, or assignment with audit logging",
)
def update_alert_triage(
    alert_id: Annotated[int, Path(ge=1)],
    request: AlertTriageUpdateRequest,
    settings: SettingsDep,
    db: DbDep,
    operator_id: OperatorIdHeader = None,
    operator_token: OperatorTokenHeader = None,
) -> AlertDetailResponse:
    return _alert_service.update_alert_triage(
        alert_id=alert_id,
        request=request,
        operator_id=operator_id,
        operator_token=operator_token,
        settings=settings,
        db=db,
    )
