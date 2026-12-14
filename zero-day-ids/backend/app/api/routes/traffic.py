"""Traffic dataset upload and listing API routes."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.database.session import get_db
from app.schemas.traffic import TrafficDatasetListResponse, TrafficDatasetResponse
from app.services.traffic_service import TrafficService

router = APIRouter(prefix="/traffic", tags=["Traffic"])
_traffic_service = TrafficService()


@router.post(
    "/upload",
    response_model=TrafficDatasetResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a PCAP, PCAPNG, or CSV traffic file",
)
async def upload_traffic_dataset(
    file: Annotated[UploadFile, File(..., description="Traffic file (.pcap, .pcapng, .csv)")],
    settings: Annotated[Settings, Depends(get_settings)],
    db: Annotated[Session, Depends(get_db)],
) -> TrafficDatasetResponse:
    """Validate, deduplicate, store, and register an uploaded traffic file."""
    dataset = await _traffic_service.upload_dataset(
        file=file,
        settings=settings,
        db=db,
    )
    return TrafficDatasetResponse.model_validate(dataset)


@router.get(
    "/datasets",
    response_model=TrafficDatasetListResponse,
    summary="List registered traffic datasets",
)
def list_traffic_datasets(
    db: Annotated[Session, Depends(get_db)],
) -> TrafficDatasetListResponse:
    """Return all registered traffic datasets with metadata and status."""
    datasets = _traffic_service.list_datasets(db=db)
    return TrafficDatasetListResponse(
        total=len(datasets),
        datasets=[TrafficDatasetResponse.model_validate(ds) for ds in datasets],
    )
