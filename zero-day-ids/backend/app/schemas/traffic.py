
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
PreprocessingRunStatus = Literal["pending", "running", "completed", "failed"]
GraphBuildStatus = Literal["building", "completed", "failed"]
GraphWindowStrategy = Literal["full", "chronological_first", "sequential_first"]

class DatasetProfileSummary(BaseModel):

    model_config = ConfigDict(extra="forbid")

    profile_id: str = Field(..., description="Registered dataset profile identifier")
    display_name: str = Field(..., description="Human-readable profile name")
    supported_extensions: list[str] = Field(
        ..., description="File extensions supported by this profile"
    )
    header_format: Literal["header_row", "explicit_headers", "packet_capture"] = Field(
        ..., description="Header structure expected by this profile"
    )
    encoding: str = Field(..., description="Primary text encoding")
    fallback_encodings: list[str] = Field(
        default_factory=list, description="Ordered fallback text encodings"
    )
    duration_unit: str = Field(..., description="Source flow duration unit")
    iat_unit: str = Field(..., description="Source inter-arrival time unit")
    description: str = Field(..., description="Profile summary and usage notes")

class DatasetProfileListResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    total: int = Field(..., ge=0, description="Total registered dataset profiles")
    profiles: list[DatasetProfileSummary] = Field(
        default_factory=list, description="Registered dataset profiles"
    )

class TrafficDatasetResponse(BaseModel):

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

    total: int = Field(..., ge=0, description="Total number of registered datasets")
    datasets: list[TrafficDatasetResponse] = Field(
        ..., description="Registered traffic datasets"
    )

class PreprocessDatasetRequest(BaseModel):

    column_mapping: dict[str, str] | None = Field(
        default=None,
        description="Optional explicit source-to-canonical column mapping for CSV datasets",
    )
    label_column: str | None = Field(
        default=None,
        description="Optional explicit label column name for CSV datasets",
    )
    deduplicate: bool = Field(
        default=False,
        description="Explicit opt-in flag for removing exact duplicate CSV rows",
    )
    dataset_profile: str | None = Field(
        default=None,
        description="Optional registered dataset ingestion profile name for CSV datasets",
    )
    encoding: str | None = Field(
        default=None,
        description="Optional explicit CSV encoding override (e.g. utf-8-sig, utf-8, cp1252)",
    )

class PreprocessingRunResponse(BaseModel):

    model_config = ConfigDict(from_attributes=True)

    id: int = Field(..., description="Unique preprocessing run ID")
    dataset_id: int = Field(..., description="Parent dataset ID")
    run_number: int = Field(..., ge=1, description="Sequential run number for this dataset")
    status: PreprocessingRunStatus = Field(..., description="Run execution status")
    input_record_count: int = Field(..., ge=0, description="Input packets or rows read")
    output_record_count: int = Field(..., ge=0, description="Canonical flow records written")
    skipped_record_count: int = Field(..., ge=0, description="Skipped or malformed records")
    error_code: str | None = Field(default=None, description="Structured error code if failed")
    error_message: str | None = Field(default=None, description="Failure summary if failed")
    config_version: str = Field(..., description="Preprocessing configuration version")
    created_at: datetime = Field(..., description="UTC creation timestamp")
    completed_at: datetime | None = Field(default=None, description="UTC completion timestamp")

class PreprocessTriggerResponse(BaseModel):

    dataset_id: int = Field(..., description="Target dataset ID")
    run_id: int = Field(..., description="Created PreprocessingRun ID")
    run_number: int = Field(..., ge=1, description="Sequential run number")
    dataset_status: DatasetStatus = Field(..., description="Updated dataset status")
    run_status: PreprocessingRunStatus = Field(..., description="Initial run status")
    message: str = Field(..., description="Status message")

class DatasetProcessingStatusResponse(BaseModel):

    dataset_id: int = Field(..., description="Dataset ID")
    status: DatasetStatus = Field(..., description="Current dataset lifecycle status")
    error_message: str | None = Field(default=None, description="Latest dataset error if failed")
    latest_run: PreprocessingRunResponse | None = Field(
        default=None,
        description="Most recent preprocessing run summary",
    )
    updated_at: datetime = Field(..., description="UTC timestamp of last dataset update")

class PreprocessingRunListResponse(BaseModel):

    dataset_id: int = Field(..., description="Dataset ID")
    total: int = Field(..., ge=0, description="Total number of preprocessing runs")
    runs: list[PreprocessingRunResponse] = Field(
        ..., description="Historical preprocessing runs ordered newest first"
    )

class BuildGraphRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    run_id: int | None = Field(
        default=None,
        ge=1,
        description="Optional completed PreprocessingRun ID (defaults to latest completed run)",
    )
    max_flows: int | None = Field(
        default=None,
        ge=1,
        le=20_000,
        description=(
            "Maximum number of flows when window_strategy is 'chronological_first' "
            "or 'sequential_first' (1..20000)"
        ),
    )
    window_strategy: GraphWindowStrategy = Field(
        default="full",
        description="Graph selection strategy ('full', 'chronological_first', or 'sequential_first')",
    )

class TrafficGraphResponse(BaseModel):

    model_config = ConfigDict(from_attributes=True)

    id: int = Field(..., description="Unique graph artifact ID")
    dataset_id: int = Field(..., description="Parent dataset ID")
    preprocessing_run_id: int = Field(..., description="Source PreprocessingRun ID")
    graph_number: int = Field(..., ge=1, description="Sequential graph build number")
    status: GraphBuildStatus = Field(..., description="Graph build status")
    node_count: int = Field(..., ge=0, description="Unique host nodes")
    edge_count: int = Field(..., ge=0, description="Directed flow edges")
    self_loop_count: int = Field(..., ge=0, description="Self-loop edges (src_ip == dst_ip)")
    has_timestamps: bool = Field(..., description="Whether all flows have flow_start_ts")
    window_strategy: GraphWindowStrategy = Field(
        default="full", description="Window strategy used during graph construction"
    )
    source_flow_count: int | None = Field(
        default=None, description="Total canonical flows available in the source preprocessing run"
    )
    selected_flow_count: int | None = Field(
        default=None, description="Number of flows included in this graph"
    )
    excluded_flow_count: int | None = Field(
        default=None, description="Number of source flows excluded by bounded windowing"
    )
    window_start_ts: float | None = Field(
        default=None, description="Earliest flow_start_ts included in the graph"
    )
    window_end_ts: float | None = Field(
        default=None, description="Latest flow_start_ts included in the graph"
    )
    has_reliable_chronology: bool | None = Field(
        default=None,
        description="Whether the selected window has verified monotonic chronology (false for sequential_first)",
    )
    selection_order: str | None = Field(
        default=None,
        description="Ordering semantics used when selecting bounded flows (e.g. canonical_ingestion_order)",
    )
    max_flows: int | None = Field(
        default=None,
        description="Configured max_flows bound when bounded windowing was requested",
    )
    selected_flow_ids_sha256: str | None = Field(
        default=None,
        description="SHA-256 digest of selected flow_id sequence for provenance verification",
    )
    error_code: str | None = Field(default=None, description="Structured error code if failed")
    error_message: str | None = Field(default=None, description="Failure summary if failed")
    created_at: datetime = Field(..., description="UTC creation timestamp")
    completed_at: datetime | None = Field(default=None, description="UTC completion timestamp")

class TrafficGraphListResponse(BaseModel):

    dataset_id: int = Field(..., description="Dataset ID")
    total: int = Field(..., ge=0, description="Total number of graph builds")
    graphs: list[TrafficGraphResponse] = Field(
        ..., description="Constructed graphs ordered newest first"
    )

class GraphExploreNode(BaseModel):

    node_id: int
    ip: str
    out_flow_count: int
    in_flow_count: int
    total_connections: int
    out_bytes_total: int
    in_bytes_total: int
    out_packets_total: int
    in_packets_total: int
    unique_dst_ports: int
    unique_src_ports: int

class GraphExploreEdge(BaseModel):

    edge_id: int
    flow_id: int
    src_node_id: int
    dst_node_id: int
    src_ip: str
    dst_ip: str
    src_port: int | None = None
    dst_port: int | None = None
    protocol: str
    flow_start_ts: float | None = None
    flow_end_ts: float | None = None
    flow_duration_sec: float | None = None
    fwd_packets: int | None = None
    bwd_packets: int | None = None
    fwd_bytes: int | None = None
    bwd_bytes: int | None = None
    total_packets: int
    total_bytes: int
    syn_count: int | None = None
    ack_count: int | None = None
    fin_count: int | None = None
    rst_count: int | None = None
    psh_count: int | None = None
    urg_count: int | None = None

class GraphProtocolStat(BaseModel):
    protocol: str
    count: int
    pct: float

class GraphDegreeSummary(BaseModel):
    min_in_degree: int
    max_in_degree: int
    avg_in_degree: float
    min_out_degree: int
    max_out_degree: int
    avg_out_degree: float

class GraphExploreStats(BaseModel):

    total_nodes: int
    total_edges: int
    self_loop_count: int
    connected_components: int
    isolated_nodes: int
    degree_summary: GraphDegreeSummary
    protocol_distribution: list[GraphProtocolStat]
    top_hubs: list[GraphExploreNode]

class GraphExploreResponse(BaseModel):

    graph_id: int
    dataset_id: int
    graph_number: int
    window_strategy: GraphWindowStrategy
    exceeds_inference_limit: bool
    max_inference_edges: int
    sampled: bool
    sampling_strategy: Literal[
        "full_graph",
        "neighbourhood_bfs",
        "top_hub_subgraph",
        "filtered_subgraph",
    ]
    filtered_node_count: int
    filtered_edge_count: int
    rendered_node_count: int
    rendered_edge_count: int
    stats: GraphExploreStats
    nodes: list[GraphExploreNode]
    edges: list[GraphExploreEdge]

class DatasetDeleteResponse(BaseModel):

    model_config = ConfigDict(extra="forbid")

    status: Literal["deleted"] = Field(default="deleted", description="Deletion outcome")
    dataset_id: int = Field(..., description="Deleted dataset ID")
    filename: str = Field(..., description="Deleted dataset filename")
    audit_record_id: int = Field(..., description="Created DatasetDeletionAudit record ID")
    deleted_preprocessing_runs: int = Field(default=0, ge=0)
    deleted_graphs: int = Field(default=0, ge=0)
    deleted_detection_runs: int = Field(default=0, ge=0)
    deleted_alerts: int = Field(default=0, ge=0)
    deleted_provenance_records: int = Field(default=0, ge=0)
    preserved_detection_runs: int = Field(default=0, ge=0)
    preserved_alerts: int = Field(default=0, ge=0)
    preserved_audit_events: int = Field(default=0, ge=0)
    preserved_provenance_records: int = Field(default=0, ge=0)
    deleted_files_count: int = Field(default=0, ge=0)
    message: str = Field(..., description="Human-readable deletion summary")
