
from typing import Annotated, Literal

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Body,
    Depends,
    File,
    Header,
    Query,
    UploadFile,
    status,
)
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.database.session import get_db, get_session_factory
from app.ml.dataset_profiles import list_dataset_profile_definitions
from app.schemas.traffic import (
    BuildGraphRequest,
    DatasetDeleteResponse,
    DatasetProcessingStatusResponse,
    DatasetProfileListResponse,
    DatasetProfileSummary,
    GraphExploreResponse,
    PreprocessDatasetRequest,
    PreprocessingRunListResponse,
    PreprocessingRunResponse,
    PreprocessTriggerResponse,
    TrafficDatasetListResponse,
    TrafficDatasetResponse,
    TrafficGraphListResponse,
    TrafficGraphResponse,
)
from app.services.graph_builder import (
    build_dataset_graph,
    list_dataset_graphs,
    read_graph_window_metadata,
)
from app.services.graph_explorer_service import explore_graph
from app.services.preprocessing_service import (
    get_dataset_processing_status,
    list_dataset_runs,
    prepare_dataset_preprocessing,
    run_preprocessing_background,
)
from app.services.traffic_service import TrafficService

router = APIRouter(prefix="/traffic", tags=["Traffic"])
_traffic_service = TrafficService()

def _serialize_traffic_graph(graph: object, settings: Settings) -> TrafficGraphResponse:
    base = TrafficGraphResponse.model_validate(graph)
    meta = read_graph_window_metadata(graph, settings)
    return base.model_copy(update=meta)

@router.get(
    "/profiles",
    response_model=DatasetProfileListResponse,
    summary="List registered dataset ingestion profiles",
)
def list_registered_dataset_profiles() -> DatasetProfileListResponse:
    profiles: list[DatasetProfileSummary] = []
    for p in list_dataset_profile_definitions():
        if p.source_format == "pcap":
            exts = [".pcap", ".pcapng"]
            header_fmt = "packet_capture"
        else:
            exts = [".csv"]
            header_fmt = "header_row" if p.has_header else "explicit_headers"
        profiles.append(
            DatasetProfileSummary(
                profile_id=p.profile_name,
                display_name=p.display_name or p.profile_name,
                supported_extensions=exts,
                header_format=header_fmt,
                encoding=p.encoding,
                fallback_encodings=list(p.fallback_encodings),
                duration_unit=p.duration_unit,
                iat_unit=p.iat_unit,
                description=p.description,
            )
        )
    return DatasetProfileListResponse(total=len(profiles), profiles=profiles)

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
    dataset_profile: Annotated[
        str | None,
        Query(description="Optional dataset ingestion profile name (e.g. cic_ids2017_traffic_labelling, unsw_nb15_raw)"),
    ] = None,
    encoding: Annotated[
        str | None,
        Query(description="Optional explicit CSV text encoding override (utf-8-sig, utf-8, cp1252)"),
    ] = None,
) -> TrafficDatasetResponse:
    dataset = await _traffic_service.upload_dataset(
        file=file,
        settings=settings,
        db=db,
        dataset_profile=dataset_profile,
        encoding=encoding,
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
    datasets = _traffic_service.list_datasets(db=db)
    return TrafficDatasetListResponse(
        total=len(datasets),
        datasets=[TrafficDatasetResponse.model_validate(ds) for ds in datasets],
    )

@router.post(
    "/datasets/{dataset_id}/preprocess",
    response_model=PreprocessTriggerResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Trigger background preprocessing for an uploaded dataset",
)
def preprocess_traffic_dataset(
    dataset_id: int,
    background_tasks: BackgroundTasks,
    settings: Annotated[Settings, Depends(get_settings)],
    db: Annotated[Session, Depends(get_db)],
    session_factory: Annotated[sessionmaker[Session], Depends(get_session_factory)],
    payload: Annotated[PreprocessDatasetRequest | None, Body()] = None,
) -> PreprocessTriggerResponse:
    req = payload or PreprocessDatasetRequest()
    dataset, run = prepare_dataset_preprocessing(
        dataset_id=dataset_id,
        settings=settings,
        db=db,
        column_mapping=req.column_mapping,
        label_column=req.label_column,
        deduplicate=req.deduplicate,
        dataset_profile=req.dataset_profile,
        encoding=req.encoding,
    )
    background_tasks.add_task(
        run_preprocessing_background,
        dataset_id=dataset.id,
        run_id=run.id,
        settings=settings,
        column_mapping=req.column_mapping,
        label_column=req.label_column,
        deduplicate=req.deduplicate,
        dataset_profile=req.dataset_profile,
        encoding=req.encoding,
        session_factory=session_factory,
    )
    return PreprocessTriggerResponse(
        dataset_id=dataset.id,
        run_id=run.id,
        run_number=run.run_number,
        dataset_status=dataset.status,
        run_status=run.status,
        message="Dataset preprocessing scheduled.",
    )

@router.get(
    "/datasets/{dataset_id}/status",
    response_model=DatasetProcessingStatusResponse,
    summary="Get dataset processing status and latest run summary",
)
def read_dataset_processing_status(
    dataset_id: int,
    db: Annotated[Session, Depends(get_db)],
) -> DatasetProcessingStatusResponse:
    dataset, latest_run = get_dataset_processing_status(dataset_id=dataset_id, db=db)
    return DatasetProcessingStatusResponse(
        dataset_id=dataset.id,
        status=dataset.status,
        error_message=dataset.error_message,
        latest_run=(
            PreprocessingRunResponse.model_validate(latest_run)
            if latest_run is not None
            else None
        ),
        updated_at=dataset.updated_at,
    )

@router.get(
    "/datasets/{dataset_id}/runs",
    response_model=PreprocessingRunListResponse,
    summary="List historical preprocessing runs for a dataset",
)
def list_dataset_preprocessing_runs(
    dataset_id: int,
    db: Annotated[Session, Depends(get_db)],
) -> PreprocessingRunListResponse:
    runs = list_dataset_runs(dataset_id=dataset_id, db=db)
    return PreprocessingRunListResponse(
        dataset_id=dataset_id,
        total=len(runs),
        runs=[PreprocessingRunResponse.model_validate(r) for r in runs],
    )

@router.post(
    "/datasets/{dataset_id}/build-graph",
    response_model=TrafficGraphResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Build a directed host-flow MultiDiGraph from canonical Parquet artifacts",
)
def build_traffic_graph(
    dataset_id: int,
    settings: Annotated[Settings, Depends(get_settings)],
    db: Annotated[Session, Depends(get_db)],
    payload: Annotated[BuildGraphRequest | None, Body()] = None,
) -> TrafficGraphResponse:
    req = payload or BuildGraphRequest()
    graph = build_dataset_graph(
        dataset_id=dataset_id,
        settings=settings,
        db=db,
        run_id=req.run_id,
        max_flows=req.max_flows,
        window_strategy=req.window_strategy,
    )
    return _serialize_traffic_graph(graph, settings)

@router.get(
    "/datasets/{dataset_id}/graphs",
    response_model=TrafficGraphListResponse,
    summary="List constructed graph artifacts for a dataset",
)
def list_traffic_graphs(
    dataset_id: int,
    settings: Annotated[Settings, Depends(get_settings)],
    db: Annotated[Session, Depends(get_db)],
) -> TrafficGraphListResponse:
    graphs = list_dataset_graphs(dataset_id=dataset_id, db=db)
    return TrafficGraphListResponse(
        dataset_id=dataset_id,
        total=len(graphs),
        graphs=[_serialize_traffic_graph(g, settings) for g in graphs],
    )

@router.get(
    "/graphs/{graph_id}/explore",
    response_model=GraphExploreResponse,
    summary="Explore stored graph topology with bounded subgraph sampling and full-graph statistics",
)
def explore_traffic_graph(
    graph_id: int,
    settings: Annotated[Settings, Depends(get_settings)],
    db: Annotated[Session, Depends(get_db)],
    max_nodes: Annotated[int, Query(ge=1, le=2000)] = 150,
    max_edges: Annotated[int, Query(ge=1, le=5000)] = 350,
    protocol: Annotated[str | None, Query(max_length=32)] = None,
    search: Annotated[str | None, Query(max_length=128)] = None,
    focus_node_id: Annotated[int | None, Query(ge=0)] = None,
    hops: Annotated[int, Query(ge=1, le=2)] = 1,
    direction: Annotated[Literal["all", "outbound", "inbound"], Query()] = "all",
) -> GraphExploreResponse:
    payload = explore_graph(
        graph_id=graph_id,
        settings=settings,
        db=db,
        max_nodes=max_nodes,
        max_edges=max_edges,
        protocol=protocol,
        search=search,
        focus_node_id=focus_node_id,
        hops=hops,
        direction=direction,
    )
    return GraphExploreResponse(**payload)

@router.delete(
    "/datasets/{dataset_id}",
    response_model=DatasetDeleteResponse,
    summary="Delete a registered dataset and all dependent artifacts",
)
def delete_traffic_dataset(
    dataset_id: int,
    settings: Annotated[Settings, Depends(get_settings)],
    db: Annotated[Session, Depends(get_db)],
    x_aegis_operator_id: Annotated[str | None, Header()] = None,
) -> DatasetDeleteResponse:
    result = _traffic_service.delete_dataset(
        dataset_id=dataset_id,
        settings=settings,
        db=db,
        actor_id=x_aegis_operator_id,
    )
    return DatasetDeleteResponse(**result)
