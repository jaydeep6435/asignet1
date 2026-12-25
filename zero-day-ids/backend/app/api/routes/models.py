
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Header, Query, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.database.session import get_db
from app.schemas.models import (
    AdaptationApprovalRequest,
    AdaptationProposalCreateRequest,
    AdaptationProposalListResponse,
    AdaptationProposalResponse,
    AdaptationRejectionRequest,
    BaselineExperimentListResponse,
    LineageBootstrapRequest,
    LineageListResponse,
    LineageRecoverRequest,
    LineageRecoveryResponse,
    LineageRollbackRequest,
    LineageSummaryResponse,
    LoadModelRequest,
    ModelStatusResponse,
)
from app.services.adaptation_service import AdaptationService, get_adaptation_service
from app.services.model_lifecycle_service import (
    ModelLifecycleManager,
    get_model_lifecycle_manager,
)

router = APIRouter(prefix="/models", tags=["Models"])

SettingsDep = Annotated[Settings, Depends(get_settings)]
DbDep = Annotated[Session, Depends(get_db)]
LifecycleDep = Annotated[ModelLifecycleManager, Depends(get_model_lifecycle_manager)]
AdaptationDep = Annotated[AdaptationService, Depends(get_adaptation_service)]
OperatorIdHeader = Annotated[str | None, Header(alias="X-Aegis-Operator-Id")]
OperatorTokenHeader = Annotated[str | None, Header(alias="X-Aegis-Operator-Token")]

@router.get(
    "/experiments",
    response_model=BaselineExperimentListResponse,
    status_code=status.HTTP_200_OK,
    summary="List available trained baseline experiments",
)
def list_experiments(
    settings: SettingsDep,
    lifecycle_manager: LifecycleDep,
) -> BaselineExperimentListResponse:
    return lifecycle_manager.list_experiments(settings=settings)

@router.post(
    "/load",
    response_model=ModelStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Load and verify a baseline model experiment or active Stage B lineage",
)
def load_model(
    request: LoadModelRequest,
    settings: SettingsDep,
    lifecycle_manager: LifecycleDep,
) -> ModelStatusResponse:
    return lifecycle_manager.load_model(
        experiment_id=request.experiment_id,
        lineage_id=request.lineage_id,
        settings=settings,
        verify_checksums=request.verify_checksums,
    )

@router.post(
    "/unload",
    response_model=ModelStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Unload the currently active runtime model",
)
def unload_model(
    lifecycle_manager: LifecycleDep,
) -> ModelStatusResponse:
    return lifecycle_manager.unload_model()

@router.get(
    "/status",
    response_model=ModelStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Inspect active runtime model status",
)
def get_model_status(
    lifecycle_manager: LifecycleDep,
) -> ModelStatusResponse:
    return lifecycle_manager.get_status()

@router.post(
    "/lineages",
    response_model=LineageSummaryResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Bootstrap an immutable v0001 continual lineage from a verified baseline experiment",
)
def bootstrap_lineage(
    request: LineageBootstrapRequest,
    db: DbDep,
    settings: SettingsDep,
    lifecycle_manager: LifecycleDep,
    adaptation_service: AdaptationDep,
    operator_id: OperatorIdHeader = None,
    operator_token: OperatorTokenHeader = None,
) -> LineageSummaryResponse:
    return adaptation_service.initialize_lineage(
        db=db,
        request=request,
        operator_id=operator_id,
        operator_token=operator_token,
        settings=settings,
        lifecycle_manager=lifecycle_manager,
    )

@router.get(
    "/lineages",
    response_model=LineageListResponse,
    status_code=status.HTTP_200_OK,
    summary="List continual learning model lineages",
)
def list_lineages(
    db: DbDep,
    settings: SettingsDep,
    adaptation_service: AdaptationDep,
) -> LineageListResponse:
    return adaptation_service.list_lineages(db=db, settings=settings)

@router.get(
    "/lineages/{lineage_id}",
    response_model=LineageSummaryResponse,
    status_code=status.HTTP_200_OK,
    summary="Inspect a single continual learning model lineage",
)
def get_lineage(
    lineage_id: str,
    db: DbDep,
    settings: SettingsDep,
    adaptation_service: AdaptationDep,
) -> LineageSummaryResponse:
    return adaptation_service.get_lineage(db=db, lineage_id=lineage_id, settings=settings)

@router.post(
    "/adaptations",
    response_model=AdaptationProposalResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Propose a governed Stage B incremental class adaptation",
)
def create_adaptation_proposal(
    request: AdaptationProposalCreateRequest,
    db: DbDep,
    settings: SettingsDep,
    lifecycle_manager: LifecycleDep,
    adaptation_service: AdaptationDep,
    operator_id: OperatorIdHeader = None,
    operator_token: OperatorTokenHeader = None,
) -> AdaptationProposalResponse:
    return adaptation_service.propose_adaptation(
        db=db,
        request=request,
        operator_id=operator_id,
        operator_token=operator_token,
        settings=settings,
        lifecycle_manager=lifecycle_manager,
    )

@router.get(
    "/adaptations",
    response_model=AdaptationProposalListResponse,
    status_code=status.HTTP_200_OK,
    summary="List Stage B adaptation proposals",
)
def list_adaptation_proposals(
    db: DbDep,
    adaptation_service: AdaptationDep,
    lineage_id: Annotated[str | None, Query()] = None,
) -> AdaptationProposalListResponse:
    return adaptation_service.list_proposals(db=db, lineage_id=lineage_id)

@router.get(
    "/adaptations/{proposal_uuid}",
    response_model=AdaptationProposalResponse,
    status_code=status.HTTP_200_OK,
    summary="Inspect a single Stage B adaptation proposal",
)
def get_adaptation_proposal(
    proposal_uuid: str,
    db: DbDep,
    adaptation_service: AdaptationDep,
) -> AdaptationProposalResponse:
    return adaptation_service.get_proposal(db=db, proposal_uuid=proposal_uuid)

@router.post(
    "/adaptations/{proposal_uuid}/approve",
    response_model=AdaptationProposalResponse,
    status_code=status.HTTP_200_OK,
    summary="Approve and atomically promote a pending adaptation proposal",
)
def approve_adaptation_proposal(
    proposal_uuid: str,
    request: AdaptationApprovalRequest,
    db: DbDep,
    settings: SettingsDep,
    lifecycle_manager: LifecycleDep,
    adaptation_service: AdaptationDep,
    operator_id: OperatorIdHeader = None,
    operator_token: OperatorTokenHeader = None,
) -> AdaptationProposalResponse:
    return adaptation_service.approve_adaptation(
        db=db,
        proposal_uuid=proposal_uuid,
        request=request,
        operator_id=operator_id,
        operator_token=operator_token,
        settings=settings,
        lifecycle_manager=lifecycle_manager,
    )

@router.post(
    "/adaptations/{proposal_uuid}/reject",
    response_model=AdaptationProposalResponse,
    status_code=status.HTTP_200_OK,
    summary="Reject a pending Stage B adaptation proposal",
)
def reject_adaptation_proposal(
    proposal_uuid: str,
    request: AdaptationRejectionRequest,
    db: DbDep,
    settings: SettingsDep,
    lifecycle_manager: LifecycleDep,
    adaptation_service: AdaptationDep,
    operator_id: OperatorIdHeader = None,
    operator_token: OperatorTokenHeader = None,
) -> AdaptationProposalResponse:
    return adaptation_service.reject_adaptation(
        db=db,
        proposal_uuid=proposal_uuid,
        request=request,
        operator_id=operator_id,
        operator_token=operator_token,
        settings=settings,
        lifecycle_manager=lifecycle_manager,
    )

@router.post(
    "/lineages/{lineage_id}/rollback",
    response_model=LineageRecoveryResponse,
    status_code=status.HTTP_200_OK,
    summary="Roll back an active lineage to a verified ancestor version",
)
def rollback_lineage(
    lineage_id: str,
    request: LineageRollbackRequest,
    db: DbDep,
    settings: SettingsDep,
    lifecycle_manager: LifecycleDep,
    adaptation_service: AdaptationDep,
    operator_id: OperatorIdHeader = None,
    operator_token: OperatorTokenHeader = None,
) -> LineageRecoveryResponse:
    return adaptation_service.rollback_lineage(
        db=db,
        lineage_id=lineage_id,
        request=request,
        operator_id=operator_id,
        operator_token=operator_token,
        settings=settings,
        lifecycle_manager=lifecycle_manager,
    )

@router.post(
    "/lineages/{lineage_id}/recover",
    response_model=LineageRecoveryResponse,
    status_code=status.HTTP_200_OK,
    summary="Inspect finalized inactive versions and optionally activate a recovered version",
)
def recover_lineage(
    lineage_id: str,
    request: LineageRecoverRequest,
    db: DbDep,
    settings: SettingsDep,
    lifecycle_manager: LifecycleDep,
    adaptation_service: AdaptationDep,
    operator_id: OperatorIdHeader = None,
    operator_token: OperatorTokenHeader = None,
) -> LineageRecoveryResponse:
    return adaptation_service.recover_lineage(
        db=db,
        lineage_id=lineage_id,
        request=request,
        operator_id=operator_id,
        operator_token=operator_token,
        settings=settings,
        lifecycle_manager=lifecycle_manager,
    )
