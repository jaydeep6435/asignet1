
from __future__ import annotations

import hashlib
import json
import math
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import networkx as nx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.models.traffic import PreprocessingRun, TrafficDataset, TrafficGraph
from app.services.artifact_store import cleanup_staging_dir

logger = get_logger(__name__)

NODES_ARROW_SCHEMA = pa.schema(
    [
        ("node_id", pa.int64()),
        ("ip", pa.string()),
        ("out_flow_count", pa.int64()),
        ("in_flow_count", pa.int64()),
        ("out_bytes_total", pa.int64()),
        ("in_bytes_total", pa.int64()),
        ("out_packets_total", pa.int64()),
        ("in_packets_total", pa.int64()),
        ("unique_dst_ports", pa.int64()),
        ("unique_src_ports", pa.int64()),
    ]
)

EDGES_ARROW_SCHEMA = pa.schema(
    [
        ("edge_id", pa.int64()),
        ("flow_id", pa.int64()),
        ("source_row_index", pa.int64()),
        ("src_node_id", pa.int64()),
        ("dst_node_id", pa.int64()),
        ("src_ip", pa.string()),
        ("dst_ip", pa.string()),
        ("src_port", pa.int64()),
        ("dst_port", pa.int64()),
        ("protocol", pa.string()),
        ("flow_start_ts", pa.float64()),
        ("flow_end_ts", pa.float64()),
        ("flow_duration_sec", pa.float64()),
        ("fwd_packets", pa.int64()),
        ("bwd_packets", pa.int64()),
        ("fwd_bytes", pa.int64()),
        ("bwd_bytes", pa.int64()),
        ("total_packets", pa.int64()),
        ("total_bytes", pa.int64()),
        ("pkt_len_min", pa.float64()),
        ("pkt_len_max", pa.float64()),
        ("pkt_len_mean", pa.float64()),
        ("pkt_len_std", pa.float64()),
        ("iat_min", pa.float64()),
        ("iat_max", pa.float64()),
        ("iat_mean", pa.float64()),
        ("iat_std", pa.float64()),
        ("syn_count", pa.int64()),
        ("ack_count", pa.int64()),
        ("fin_count", pa.int64()),
        ("rst_count", pa.int64()),
        ("psh_count", pa.int64()),
        ("urg_count", pa.int64()),
    ]
)

GRAPH_ALLOWED_DATASET_STATES: tuple[str, ...] = ("preprocessed", "graph_ready", "failed")

@dataclass(frozen=True)
class BuiltGraphArtifacts:

    graph: nx.MultiDiGraph
    node_records: list[dict[str, Any]]
    edge_records: list[dict[str, Any]]
    self_loop_count: int
    has_timestamps: bool

def _is_valid_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())

def _safe_int(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    return int(val)

def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    f_val = float(val)
    if not math.isfinite(f_val):
        return None
    return f_val

class TrafficGraphBuilder:

    def build_from_records(self, records: list[dict[str, Any]]) -> BuiltGraphArtifacts:
        if not records:
            raise AppException(
                message="Canonical flow artifact contains no records for graph construction.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="GRAPH_NOT_SUPPORTED",
            )

        seen_flow_ids: set[int] = set()
        unique_ips: set[str] = set()
        has_timestamps = True

        for rec in records:
            src_ip = rec.get("src_ip")
            dst_ip = rec.get("dst_ip")
            if not _is_valid_str(src_ip) or not _is_valid_str(dst_ip):
                raise AppException(
                    message=(
                        "Graph construction requires valid non-empty src_ip and dst_ip "
                        "values on every canonical flow."
                    ),
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="GRAPH_NOT_SUPPORTED",
                )

            raw_flow_id = _safe_int(rec.get("flow_id"))
            if raw_flow_id is None:
                raise AppException(
                    message="Canonical flow record is missing flow_id for traceability.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="DUPLICATE_FLOW_ID",
                )
            if raw_flow_id in seen_flow_ids:
                raise AppException(
                    message=f"Duplicate flow_id {raw_flow_id} detected in canonical flows.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="DUPLICATE_FLOW_ID",
                )
            seen_flow_ids.add(raw_flow_id)

            unique_ips.add(src_ip.strip())
            unique_ips.add(dst_ip.strip())

            if (
                _safe_float(rec.get("flow_start_ts")) is None
                or _safe_float(rec.get("flow_end_ts")) is None
            ):
                has_timestamps = False

        sorted_ips = sorted(unique_ips)
        ip_to_node_id: dict[str, int] = {ip: idx for idx, ip in enumerate(sorted_ips)}

        node_stats: dict[int, dict[str, Any]] = {
            idx: {
                "node_id": idx,
                "ip": ip,
                "out_flow_count": 0,
                "in_flow_count": 0,
                "out_bytes_total": 0,
                "in_bytes_total": 0,
                "out_packets_total": 0,
                "in_packets_total": 0,
                "dst_ports_set": set(),
                "src_ports_set": set(),
            }
            for idx, ip in enumerate(sorted_ips)
        }

        graph = nx.MultiDiGraph()
        edge_records: list[dict[str, Any]] = []
        self_loop_count = 0

        for edge_id, rec in enumerate(records, start=1):
            src_ip = rec["src_ip"].strip()
            dst_ip = rec["dst_ip"].strip()
            src_node_id = ip_to_node_id[src_ip]
            dst_node_id = ip_to_node_id[dst_ip]
            flow_id = int(rec["flow_id"])
            source_row_index = _safe_int(rec.get("source_row_index"))
            if source_row_index is None:
                source_row_index = flow_id

            src_port = _safe_int(rec.get("src_port"))
            dst_port = _safe_int(rec.get("dst_port"))
            fwd_packets = _safe_int(rec.get("fwd_packets")) or 0
            bwd_packets = _safe_int(rec.get("bwd_packets")) or 0
            fwd_bytes = _safe_int(rec.get("fwd_bytes")) or 0
            bwd_bytes = _safe_int(rec.get("bwd_bytes")) or 0
            total_packets = _safe_int(rec.get("total_packets")) or (fwd_packets + bwd_packets)
            total_bytes = _safe_int(rec.get("total_bytes")) or (fwd_bytes + bwd_bytes)

            if src_node_id == dst_node_id:
                self_loop_count += 1

            s_stats = node_stats[src_node_id]
            d_stats = node_stats[dst_node_id]
            s_stats["out_flow_count"] += 1
            s_stats["out_bytes_total"] += fwd_bytes
            s_stats["out_packets_total"] += fwd_packets
            d_stats["in_flow_count"] += 1
            d_stats["in_bytes_total"] += bwd_bytes
            d_stats["in_packets_total"] += bwd_packets

            if dst_port is not None:
                s_stats["dst_ports_set"].add(dst_port)
            if src_port is not None:
                d_stats["src_ports_set"].add(src_port)

            edge_record: dict[str, Any] = {
                "edge_id": edge_id,
                "flow_id": flow_id,
                "source_row_index": source_row_index,
                "src_node_id": src_node_id,
                "dst_node_id": dst_node_id,
                "src_ip": src_ip,
                "dst_ip": dst_ip,
                "src_port": src_port,
                "dst_port": dst_port,
                "protocol": str(rec.get("protocol", "")),
                "flow_start_ts": _safe_float(rec.get("flow_start_ts")),
                "flow_end_ts": _safe_float(rec.get("flow_end_ts")),
                "flow_duration_sec": _safe_float(rec.get("flow_duration_sec")),
                "fwd_packets": _safe_int(rec.get("fwd_packets")),
                "bwd_packets": _safe_int(rec.get("bwd_packets")),
                "fwd_bytes": _safe_int(rec.get("fwd_bytes")),
                "bwd_bytes": _safe_int(rec.get("bwd_bytes")),
                "total_packets": total_packets,
                "total_bytes": total_bytes,
                "pkt_len_min": _safe_float(rec.get("pkt_len_min")),
                "pkt_len_max": _safe_float(rec.get("pkt_len_max")),
                "pkt_len_mean": _safe_float(rec.get("pkt_len_mean")),
                "pkt_len_std": _safe_float(rec.get("pkt_len_std")),
                "iat_min": _safe_float(rec.get("iat_min")),
                "iat_max": _safe_float(rec.get("iat_max")),
                "iat_mean": _safe_float(rec.get("iat_mean")),
                "iat_std": _safe_float(rec.get("iat_std")),
                "syn_count": _safe_int(rec.get("syn_count")),
                "ack_count": _safe_int(rec.get("ack_count")),
                "fin_count": _safe_int(rec.get("fin_count")),
                "rst_count": _safe_int(rec.get("rst_count")),
                "psh_count": _safe_int(rec.get("psh_count")),
                "urg_count": _safe_int(rec.get("urg_count")),
            }
            edge_records.append(edge_record)

        node_records: list[dict[str, Any]] = []
        for idx in range(len(sorted_ips)):
            raw_stats = node_stats[idx]
            node_rec = {
                "node_id": raw_stats["node_id"],
                "ip": raw_stats["ip"],
                "out_flow_count": raw_stats["out_flow_count"],
                "in_flow_count": raw_stats["in_flow_count"],
                "out_bytes_total": raw_stats["out_bytes_total"],
                "in_bytes_total": raw_stats["in_bytes_total"],
                "out_packets_total": raw_stats["out_packets_total"],
                "in_packets_total": raw_stats["in_packets_total"],
                "unique_dst_ports": len(raw_stats["dst_ports_set"]),
                "unique_src_ports": len(raw_stats["src_ports_set"]),
            }
            node_records.append(node_rec)
            graph.add_node(idx, **node_rec)

        for edge_rec in edge_records:
            graph.add_edge(
                edge_rec["src_node_id"],
                edge_rec["dst_node_id"],
                key=edge_rec["flow_id"],
                **edge_rec,
            )

        return BuiltGraphArtifacts(
            graph=graph,
            node_records=node_records,
            edge_records=edge_records,
            self_loop_count=self_loop_count,
            has_timestamps=has_timestamps,
        )

def _write_table(records: list[dict[str, Any]], schema: pa.Schema, path: Path) -> None:
    columns = {field.name: [rec.get(field.name) for rec in records] for field in schema}
    table = pa.table(columns, schema=schema)
    pq.write_table(table, path, compression="snappy")

def _validate_staged_graph_artifacts(
    staging_dir: Path,
    expected_nodes: int,
    expected_edges: int,
) -> None:
    nodes_path = staging_dir / "nodes.parquet"
    edges_path = staging_dir / "edges.parquet"
    meta_path = staging_dir / "graph_metadata.json"

    for required in (nodes_path, edges_path, meta_path):
        if not required.exists():
            raise AppException(
                message=f"Staged graph artifact '{required.name}' is missing.",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="GRAPH_ARTIFACT_VALIDATION_FAILED",
            )

    try:
        nodes_tbl = pq.read_table(nodes_path)
        edges_tbl = pq.read_table(edges_path)
        if not nodes_tbl.schema.equals(NODES_ARROW_SCHEMA, check_metadata=False):
            raise ValueError("nodes.parquet schema mismatch")
        if not edges_tbl.schema.equals(EDGES_ARROW_SCHEMA, check_metadata=False):
            raise ValueError("edges.parquet schema mismatch")
        if nodes_tbl.num_rows != expected_nodes:
            raise ValueError(f"nodes.parquet row count {nodes_tbl.num_rows} != {expected_nodes}")
        if edges_tbl.num_rows != expected_edges:
            raise ValueError(f"edges.parquet row count {edges_tbl.num_rows} != {expected_edges}")
        flow_ids = edges_tbl.column("flow_id").to_pylist()
        if len(set(flow_ids)) != expected_edges:
            raise ValueError("Duplicate flow_id values in edges.parquet")
        json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, pa.ArrowInvalid, ValueError, json.JSONDecodeError) as exc:
        raise AppException(
            message=f"Staged graph validation failed: {exc}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="GRAPH_ARTIFACT_VALIDATION_FAILED",
        ) from exc

def _read_canonical_artifacts_for_graph(
    canonical_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    flows_path = canonical_dir / "canonical_flows.parquet"
    meta_path = canonical_dir / "metadata.json"
    if not flows_path.exists() or not meta_path.exists():
        raise AppException(
            message="Canonical Parquet or metadata artifact is missing.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_CANONICAL_ARTIFACT",
        )

    try:
        canonical_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        flow_records = pq.read_table(flows_path).to_pylist()
    except (OSError, pa.ArrowInvalid, json.JSONDecodeError) as exc:
        raise AppException(
            message=f"Failed to read canonical Parquet/metadata artifacts: {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_CANONICAL_ARTIFACT",
        ) from exc
    if not isinstance(canonical_meta, dict):
        raise AppException(
            message="Canonical metadata.json must be a JSON object.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_CANONICAL_ARTIFACT",
        )
    return canonical_meta, flow_records

def _build_and_stage_graph_artifacts(
    flow_records: list[dict[str, Any]],
    staging_dir: Path,
    metadata_extra: dict[str, Any],
) -> tuple[BuiltGraphArtifacts, dict[str, Any]]:
    built = TrafficGraphBuilder().build_from_records(flow_records)

    staging_dir.mkdir(parents=True, exist_ok=True)
    _write_table(built.node_records, NODES_ARROW_SCHEMA, staging_dir / "nodes.parquet")
    _write_table(built.edge_records, EDGES_ARROW_SCHEMA, staging_dir / "edges.parquet")

    metadata: dict[str, Any] = {
        **metadata_extra,
        "node_count": len(built.node_records),
        "edge_count": len(built.edge_records),
        "self_loop_count": built.self_loop_count,
        "has_timestamps": built.has_timestamps,
        "graph_type": "MultiDiGraph",
        "created_at": datetime.now(UTC).isoformat(),
    }
    (staging_dir / "graph_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    _validate_staged_graph_artifacts(
        staging_dir,
        expected_nodes=len(built.node_records),
        expected_edges=len(built.edge_records),
    )
    return built, metadata

_MAX_BOUNDED_GRAPH_FLOWS = 20_000
_BACKWARD_TS_WRAP_THRESHOLD_SEC = 3600.0

def _select_chronological_first_window(
    flow_records: list[dict[str, Any]],
    *,
    max_flows: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    effective_max = _MAX_BOUNDED_GRAPH_FLOWS if max_flows is None else int(max_flows)
    if effective_max < 1 or effective_max > _MAX_BOUNDED_GRAPH_FLOWS:
        raise AppException(
            message=f"max_flows must be between 1 and {_MAX_BOUNDED_GRAPH_FLOWS}.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INVALID_GRAPH_WINDOW",
        )

    source_count = len(flow_records)
    if source_count == 0:
        raise AppException(
            message="Canonical flow artifact contains no records for graph construction.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="GRAPH_NOT_SUPPORTED",
        )

    prev_ts: float | None = None
    for rec in flow_records:
        raw_ts = rec.get("flow_start_ts")
        if raw_ts is None or not math.isfinite(float(raw_ts)):
            raise AppException(
                message=(
                    "Chronological bounded windowing requires valid finite flow_start_ts on every "
                    "flow. Cannot reliably order flows with missing or non-finite timestamps."
                ),
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                error_code="UNRELIABLE_TIMESTAMPS",
            )
        ts_val = float(raw_ts)
        if prev_ts is not None and (prev_ts - ts_val) > _BACKWARD_TS_WRAP_THRESHOLD_SEC:
            raise AppException(
                message=(
                    "Chronological bounded windowing detected a large backward timestamp jump "
                    f"({prev_ts - ts_val:.1f}s > {_BACKWARD_TS_WRAP_THRESHOLD_SEC:.0f}s), "
                    "indicating ambiguous 12-hour or wrapped timestamps."
                ),
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                error_code="UNRELIABLE_TIMESTAMPS",
            )
        prev_ts = ts_val

    ordered = sorted(
        flow_records,
        key=lambda r: (float(r["flow_start_ts"]), int(r["flow_id"])),
    )
    selected = ordered[:effective_max]
    selected_count = len(selected)
    window_meta = {
        "window_strategy": "chronological_first",
        "source_flow_count": source_count,
        "selected_flow_count": selected_count,
        "excluded_flow_count": source_count - selected_count,
        "window_start_ts": float(selected[0]["flow_start_ts"]),
        "window_end_ts": float(selected[-1]["flow_start_ts"]),
    }
    return selected, window_meta

def _select_sequential_first_window(
    flow_records: list[dict[str, Any]],
    *,
    max_flows: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source_count = len(flow_records)
    if source_count == 0:
        raise AppException(
            message="Cannot select sequential bounded window from an empty canonical dataset.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="EMPTY_PREPROCESSED_DATASET",
        )
    if max_flows is None:
        raise AppException(
            message="max_flows must be provided when window_strategy='sequential_first'.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INVALID_GRAPH_WINDOW",
        )
    effective_max = int(max_flows)
    if effective_max < 1 or effective_max > _MAX_BOUNDED_GRAPH_FLOWS:
        raise AppException(
            message=f"max_flows must be between 1 and {_MAX_BOUNDED_GRAPH_FLOWS}.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INVALID_GRAPH_WINDOW",
        )

    selected = flow_records[:effective_max]
    selected_count = len(selected)
    fids_bytes = np.asarray([int(r["flow_id"]) for r in selected], dtype=np.int64).tobytes()
    selected_flow_ids_sha256 = hashlib.sha256(fids_bytes).hexdigest()

    window_meta = {
        "window_strategy": "sequential_first",
        "has_reliable_chronology": False,
        "selection_order": "canonical_ingestion_order",
        "max_flows": effective_max,
        "source_flow_count": source_count,
        "selected_flow_count": selected_count,
        "excluded_flow_count": source_count - selected_count,
        "window_start_ts": None,
        "window_end_ts": None,
        "selected_flow_ids_sha256": selected_flow_ids_sha256,
    }
    return selected, window_meta

def read_graph_window_metadata(graph_rec: TrafficGraph, settings: Settings) -> dict[str, Any]:
    fallback = {
        "window_strategy": "full",
        "source_flow_count": int(graph_rec.edge_count) if graph_rec.status == "completed" else None,
        "selected_flow_count": int(graph_rec.edge_count) if graph_rec.status == "completed" else None,
        "excluded_flow_count": 0 if graph_rec.status == "completed" else None,
        "window_start_ts": None,
        "window_end_ts": None,
        "has_reliable_chronology": None,
        "selection_order": None,
        "max_flows": None,
        "selected_flow_ids_sha256": None,
    }
    if not graph_rec.artifact_dir:
        return fallback
    processed_root = Path(settings.processed_data_dir).resolve()
    meta_path = (processed_root / graph_rec.artifact_dir / "graph_metadata.json").resolve()
    if processed_root not in meta_path.parents or not meta_path.exists():
        return fallback
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        return {
            "window_strategy": payload.get("window_strategy", "full"),
            "source_flow_count": payload.get("source_flow_count", fallback["source_flow_count"]),
            "selected_flow_count": payload.get("selected_flow_count", fallback["selected_flow_count"]),
            "excluded_flow_count": payload.get("excluded_flow_count", fallback["excluded_flow_count"]),
            "window_start_ts": payload.get("window_start_ts"),
            "window_end_ts": payload.get("window_end_ts"),
            "has_reliable_chronology": payload.get("has_reliable_chronology"),
            "selection_order": payload.get("selection_order"),
            "max_flows": payload.get("max_flows"),
            "selected_flow_ids_sha256": payload.get("selected_flow_ids_sha256"),
        }
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return fallback

def build_dataset_graph(
    dataset_id: int,
    settings: Settings,
    db: Session,
    *,
    run_id: int | None = None,
    max_flows: int | None = None,
    window_strategy: Literal["full", "chronological_first", "sequential_first"] = "full",
) -> TrafficGraph:
    dataset = db.query(TrafficDataset).filter(TrafficDataset.id == dataset_id).first()
    if dataset is None or dataset.deleted_at is not None:
        raise AppException(
            message=f"Traffic dataset {dataset_id} not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="DATASET_NOT_FOUND",
        )

    if run_id is not None:
        run = (
            db.query(PreprocessingRun)
            .filter(
                PreprocessingRun.id == run_id,
                PreprocessingRun.dataset_id == dataset_id,
            )
            .first()
        )
        if run is None:
            raise AppException(
                message=f"PreprocessingRun {run_id} not found for dataset {dataset_id}.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="RUN_NOT_FOUND",
            )
    else:
        run = (
            db.query(PreprocessingRun)
            .filter(
                PreprocessingRun.dataset_id == dataset_id,
                PreprocessingRun.status == "completed",
            )
            .order_by(PreprocessingRun.run_number.desc(), PreprocessingRun.id.desc())
            .first()
        )
        if run is None:
            raise AppException(
                message=f"No completed PreprocessingRun found for dataset {dataset_id}.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="RUN_NOT_COMPLETED",
            )

    if run.status != "completed" or not run.artifact_dir:
        raise AppException(
            message=f"PreprocessingRun {run.id} is not completed (status='{run.status}').",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="RUN_NOT_COMPLETED",
        )

    processed_root = Path(settings.processed_data_dir).resolve()
    run_dir = (processed_root / run.artifact_dir).resolve()
    if processed_root not in run_dir.parents:
        raise AppException(
            message="Invalid preprocessing artifact path.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_CANONICAL_ARTIFACT",
        )

    _, flow_records = _read_canonical_artifacts_for_graph(run_dir)
    if window_strategy == "full":
        if max_flows is not None:
            raise AppException(
                message="max_flows can only be set when window_strategy is 'chronological_first' or 'sequential_first'.",
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                error_code="INVALID_GRAPH_WINDOW",
            )
        selected_records = flow_records
        ts_vals = [
            float(r["flow_start_ts"])
            for r in selected_records
            if r.get("flow_start_ts") is not None and math.isfinite(float(r["flow_start_ts"]))
        ]
        window_meta: dict[str, Any] = {
            "window_strategy": "full",
            "source_flow_count": len(flow_records),
            "selected_flow_count": len(selected_records),
            "excluded_flow_count": 0,
            "window_start_ts": min(ts_vals) if ts_vals else None,
            "window_end_ts": max(ts_vals) if ts_vals else None,
        }
    elif window_strategy == "chronological_first":
        selected_records, window_meta = _select_chronological_first_window(
            flow_records,
            max_flows=max_flows,
        )
    elif window_strategy == "sequential_first":
        selected_records, window_meta = _select_sequential_first_window(
            flow_records,
            max_flows=max_flows,
        )
    else:
        raise AppException(
            message=f"Unsupported window_strategy '{window_strategy}'.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INVALID_GRAPH_WINDOW",
        )

    max_graph_num = (
        db.query(func.max(TrafficGraph.graph_number))
        .filter(TrafficGraph.dataset_id == dataset_id)
        .scalar()
    )
    next_graph_num = (max_graph_num or 0) + 1

    graph_rec = TrafficGraph(
        dataset_id=dataset_id,
        preprocessing_run_id=run.id,
        graph_number=next_graph_num,
        status="building",
    )
    db.add(graph_rec)
    db.commit()
    db.refresh(graph_rec)

    graphs_root = (processed_root / f"dataset_{dataset_id}" / "graphs").resolve()
    staging_dir = (graphs_root / f".staging_graph_{graph_rec.id}").resolve()
    final_dir = (graphs_root / f"graph_{graph_rec.id}").resolve()

    try:
        built, _ = _build_and_stage_graph_artifacts(
            selected_records,
            staging_dir,
            metadata_extra={
                "dataset_id": dataset_id,
                "source_dataset_id": dataset_id,
                "source_run_id": run.id,
                "preprocessing_run_id": run.id,
                "graph_id": graph_rec.id,
                "graph_number": graph_rec.graph_number,
                **window_meta,
            },
        )

        final_dir.parent.mkdir(parents=True, exist_ok=True)
        if final_dir.exists():
            raise AppException(
                message=f"Target graph directory already exists: {final_dir.name}",
                status_code=status.HTTP_409_CONFLICT,
                error_code="ARTIFACT_TARGET_EXISTS",
            )
        staging_dir.replace(final_dir)

        graph_rec.status = "completed"
        graph_rec.node_count = len(built.node_records)
        graph_rec.edge_count = len(built.edge_records)
        graph_rec.self_loop_count = built.self_loop_count
        graph_rec.has_timestamps = built.has_timestamps
        graph_rec.artifact_dir = f"dataset_{dataset_id}/graphs/graph_{graph_rec.id}"
        graph_rec.completed_at = datetime.now(UTC)

        db.query(TrafficDataset).filter(
            TrafficDataset.id == dataset_id,
            TrafficDataset.status.in_(GRAPH_ALLOWED_DATASET_STATES),
        ).update(
            {"status": "graph_ready", "error_message": None},
            synchronize_session=False,
        )
        db.commit()
        db.refresh(graph_rec)
        return graph_rec

    except AppException as exc:
        cleanup_staging_dir(staging_dir)
        graph_rec.status = "failed"
        graph_rec.error_code = exc.error_code
        graph_rec.error_message = exc.message
        graph_rec.completed_at = datetime.now(UTC)
        db.commit()
        db.refresh(graph_rec)
        raise
    except Exception as exc:
        cleanup_staging_dir(staging_dir)
        logger.exception("Unexpected error during graph build %s", graph_rec.id)
        graph_rec.status = "failed"
        graph_rec.error_code = "GRAPH_BUILD_FAILED"
        graph_rec.error_message = str(exc)
        graph_rec.completed_at = datetime.now(UTC)
        db.commit()
        db.refresh(graph_rec)
        raise AppException(
            message=f"Graph construction failed: {exc}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="GRAPH_BUILD_FAILED",
        ) from exc

def list_dataset_graphs(dataset_id: int, db: Session) -> list[TrafficGraph]:
    dataset = db.query(TrafficDataset).filter(TrafficDataset.id == dataset_id).first()
    if dataset is None or dataset.deleted_at is not None:
        raise AppException(
            message=f"Traffic dataset {dataset_id} not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="DATASET_NOT_FOUND",
        )
    return (
        db.query(TrafficGraph)
        .filter(TrafficGraph.dataset_id == dataset_id)
        .order_by(TrafficGraph.graph_number.desc(), TrafficGraph.id.desc())
        .all()
    )

@dataclass(frozen=True)
class LocalGraphBuildResult:

    canonical_dir: Path
    graph_dir: Path
    node_count: int
    edge_count: int
    self_loop_count: int
    has_timestamps: bool
    metadata: dict[str, Any]

def build_graph_from_canonical_dir(
    canonical_dir: str | Path,
    graph_dir: str | Path,
    *,
    overwrite: bool = False,
) -> LocalGraphBuildResult:
    canonical_root = Path(canonical_dir).resolve()
    if not canonical_root.exists() or not canonical_root.is_dir():
        raise AppException(
            message=f"Canonical artifact directory not found: {canonical_root.name}",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="INVALID_CANONICAL_ARTIFACT",
        )

    final_dir = Path(graph_dir).resolve()
    if final_dir.exists() and not overwrite:
        raise AppException(
            message=f"Target graph directory already exists: {final_dir.name}",
            status_code=status.HTTP_409_CONFLICT,
            error_code="ARTIFACT_TARGET_EXISTS",
        )

    canonical_meta, flow_records = _read_canonical_artifacts_for_graph(canonical_root)
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = (final_dir.parent / f".staging_graph_{final_dir.name}_{uuid4().hex[:8]}").resolve()
    backup_dir = (final_dir.parent / f".backup_graph_{final_dir.name}_{uuid4().hex[:8]}").resolve()

    try:
        built, metadata = _build_and_stage_graph_artifacts(
            flow_records,
            staging_dir,
            metadata_extra={
                "dataset_id": canonical_meta.get("dataset_id"),
                "source_run_id": canonical_meta.get("run_id"),
                "source_canonical_dir": canonical_root.name,
                "source_dataset_profile": canonical_meta.get("dataset_profile"),
            },
        )

        moved_existing = False
        if overwrite and final_dir.exists():
            final_dir.replace(backup_dir)
            moved_existing = True

        try:
            if final_dir.exists():
                raise AppException(
                    message=f"Target graph directory already exists: {final_dir.name}",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="ARTIFACT_TARGET_EXISTS",
                )
            staging_dir.replace(final_dir)
        except Exception:
            if moved_existing and backup_dir.exists() and not final_dir.exists():
                backup_dir.replace(final_dir)
            raise

        if moved_existing and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)

        return LocalGraphBuildResult(
            canonical_dir=canonical_root,
            graph_dir=final_dir,
            node_count=len(built.node_records),
            edge_count=len(built.edge_records),
            self_loop_count=built.self_loop_count,
            has_timestamps=built.has_timestamps,
            metadata=metadata,
        )
    except AppException:
        cleanup_staging_dir(staging_dir)
        raise
    except Exception as exc:
        cleanup_staging_dir(staging_dir)
        logger.exception("Unexpected error during local graph build from %s", canonical_root.name)
        raise AppException(
            message=f"Local graph construction failed: {exc}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="GRAPH_BUILD_FAILED",
        ) from exc
