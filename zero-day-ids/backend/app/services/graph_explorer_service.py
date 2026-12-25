
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from fastapi import status
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import AppException
from app.models.traffic import TrafficDataset, TrafficGraph
from app.services.graph_builder import read_graph_window_metadata

DirectionFilter = Literal["all", "outbound", "inbound"]

def _safe_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    if isinstance(val, float) and math.isnan(val):
        return default
    return int(val)

def _safe_opt_int(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    return int(val)

def _safe_opt_float(val: Any) -> float | None:
    if val is None:
        return None
    f_val = float(val)
    if not math.isfinite(f_val):
        return None
    return f_val

def _count_weakly_connected_components(
    node_ids: np.ndarray,
    src_ids: np.ndarray,
    dst_ids: np.ndarray,
) -> int:
    n = len(node_ids)
    if n == 0:
        return 0

    max_id = int(node_ids.max())
    if max_id == n - 1 and np.array_equal(node_ids, np.arange(n, dtype=node_ids.dtype)):
        src_idx = src_ids.astype(np.int64, copy=False)
        dst_idx = dst_ids.astype(np.int64, copy=False)
    else:
        order = np.argsort(node_ids)
        sorted_ids = node_ids[order]
        src_idx = order[np.searchsorted(sorted_ids, src_ids)]
        dst_idx = order[np.searchsorted(sorted_ids, dst_ids)]

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    components = n
    for u_raw, v_raw in zip(src_idx.tolist(), dst_idx.tolist()):
        ru = find(u_raw)
        rv = find(v_raw)
        if ru != rv:
            parent[rv] = ru
            components -= 1
    return components

def _serialize_node(row: dict[str, Any]) -> dict[str, Any]:
    out_c = _safe_int(row.get("out_flow_count"))
    in_c = _safe_int(row.get("in_flow_count"))
    return {
        "node_id": _safe_int(row.get("node_id")),
        "ip": str(row.get("ip", "")),
        "out_flow_count": out_c,
        "in_flow_count": in_c,
        "total_connections": out_c + in_c,
        "out_bytes_total": _safe_int(row.get("out_bytes_total")),
        "in_bytes_total": _safe_int(row.get("in_bytes_total")),
        "out_packets_total": _safe_int(row.get("out_packets_total")),
        "in_packets_total": _safe_int(row.get("in_packets_total")),
        "unique_dst_ports": _safe_int(row.get("unique_dst_ports")),
        "unique_src_ports": _safe_int(row.get("unique_src_ports")),
    }

def _serialize_edge(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "edge_id": _safe_int(row.get("edge_id")),
        "flow_id": _safe_int(row.get("flow_id")),
        "src_node_id": _safe_int(row.get("src_node_id")),
        "dst_node_id": _safe_int(row.get("dst_node_id")),
        "src_ip": str(row.get("src_ip", "")),
        "dst_ip": str(row.get("dst_ip", "")),
        "src_port": _safe_opt_int(row.get("src_port")),
        "dst_port": _safe_opt_int(row.get("dst_port")),
        "protocol": str(row.get("protocol", "")),
        "flow_start_ts": _safe_opt_float(row.get("flow_start_ts")),
        "flow_end_ts": _safe_opt_float(row.get("flow_end_ts")),
        "flow_duration_sec": _safe_opt_float(row.get("flow_duration_sec")),
        "fwd_packets": _safe_opt_int(row.get("fwd_packets")),
        "bwd_packets": _safe_opt_int(row.get("bwd_packets")),
        "fwd_bytes": _safe_opt_int(row.get("fwd_bytes")),
        "bwd_bytes": _safe_opt_int(row.get("bwd_bytes")),
        "total_packets": _safe_int(row.get("total_packets")),
        "total_bytes": _safe_int(row.get("total_bytes")),
        "syn_count": _safe_opt_int(row.get("syn_count")),
        "ack_count": _safe_opt_int(row.get("ack_count")),
        "fin_count": _safe_opt_int(row.get("fin_count")),
        "rst_count": _safe_opt_int(row.get("rst_count")),
        "psh_count": _safe_opt_int(row.get("psh_count")),
        "urg_count": _safe_opt_int(row.get("urg_count")),
    }

def _sample_representative_edges(
    edges_df: pd.DataFrame,
    max_edges: int,
) -> pd.DataFrame:
    if max_edges <= 0 or len(edges_df) == 0:
        return edges_df.iloc[0:0]
    if len(edges_df) <= max_edges:
        return edges_df

    ordered = edges_df.sort_values(by="edge_id", ascending=True)
    unique_df = ordered.drop_duplicates(subset=["src_node_id", "dst_node_id"], keep="first")

    selected_positions: list[Any] = []
    selected_set: set[Any] = set()
    covered_nodes: set[int] = set()
    parent: dict[int, int] = {}

    def _find(x: int) -> int:
        root = parent.setdefault(x, x)
        while parent[root] != root:
            parent[root] = parent[parent[root]]
            root = parent[root]
        while parent[x] != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    def _union(a: int, b: int) -> bool:
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return False
        parent[rb] = ra
        return True

    unique_rows = list(
        zip(
            unique_df.index.tolist(),
            unique_df["src_node_id"].to_numpy(dtype=np.int64).tolist(),
            unique_df["dst_node_id"].to_numpy(dtype=np.int64).tolist(),
        )
    )

    for idx_val, u, v in unique_rows:
        if len(selected_positions) >= max_edges:
            break
        if u != v and _union(u, v):
            selected_positions.append(idx_val)
            selected_set.add(idx_val)
            covered_nodes.add(u)
            covered_nodes.add(v)

    if len(selected_positions) < max_edges:
        for idx_val, u, v in unique_rows:
            if len(selected_positions) >= max_edges:
                break
            if idx_val in selected_set:
                continue
            if u not in covered_nodes or v not in covered_nodes:
                selected_positions.append(idx_val)
                selected_set.add(idx_val)
                covered_nodes.add(u)
                covered_nodes.add(v)

    if len(selected_positions) < max_edges:
        for idx_val, _u, _v in unique_rows:
            if len(selected_positions) >= max_edges:
                break
            if idx_val not in selected_set:
                selected_positions.append(idx_val)
                selected_set.add(idx_val)

    if len(selected_positions) < max_edges and len(ordered) > len(unique_df):
        buckets: dict[tuple[int, int], list[Any]] = {}
        for idx_val, u, v in zip(
            ordered.index.tolist(),
            ordered["src_node_id"].to_numpy(dtype=np.int64).tolist(),
            ordered["dst_node_id"].to_numpy(dtype=np.int64).tolist(),
        ):
            if idx_val in selected_set:
                continue
            buckets.setdefault((u, v), []).append(idx_val)

        round_idx = 0
        while len(selected_positions) < max_edges:
            progressed = False
            for pair_list in buckets.values():
                if round_idx < len(pair_list):
                    idx_val = pair_list[round_idx]
                    selected_positions.append(idx_val)
                    selected_set.add(idx_val)
                    progressed = True
                    if len(selected_positions) >= max_edges:
                        break
            if not progressed:
                break
            round_idx += 1

    return ordered.loc[selected_positions].sort_values(by="edge_id", ascending=True)

def explore_graph(
    graph_id: int,
    settings: Settings,
    db: Session,
    *,
    max_nodes: int = 150,
    max_edges: int = 350,
    protocol: str | None = None,
    search: str | None = None,
    focus_node_id: int | None = None,
    hops: int = 1,
    direction: DirectionFilter = "all",
) -> dict[str, Any]:
    graph_rec = db.query(TrafficGraph).filter(TrafficGraph.id == graph_id).first()
    if graph_rec is None:
        raise AppException(
            message=f"Graph {graph_id} not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="GRAPH_NOT_FOUND",
        )
    dataset_deleted = (
        db.query(TrafficDataset.deleted_at)
        .filter(TrafficDataset.id == graph_rec.dataset_id)
        .scalar()
    )
    if dataset_deleted is not None:
        raise AppException(
            message=f"Graph {graph_id} is no longer available because its source dataset was deleted.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="GRAPH_NOT_FOUND",
        )
    if graph_rec.status != "completed" or not graph_rec.artifact_dir:
        raise AppException(
            message=f"Graph {graph_id} is not completed (status='{graph_rec.status}').",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="GRAPH_NOT_COMPLETED",
        )

    processed_root = Path(settings.processed_data_dir).resolve()
    graph_dir = (processed_root / graph_rec.artifact_dir).resolve()
    if processed_root not in graph_dir.parents or not graph_dir.exists():
        raise AppException(
            message="Graph artifact directory is missing or invalid.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="GRAPH_ARTIFACTS_MISSING",
        )

    nodes_path = graph_dir / "nodes.parquet"
    edges_path = graph_dir / "edges.parquet"
    if not nodes_path.exists() or not edges_path.exists():
        raise AppException(
            message="Graph Parquet artifacts (nodes.parquet / edges.parquet) are missing.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="GRAPH_ARTIFACTS_MISSING",
        )

    nodes_df = pq.read_table(nodes_path).to_pandas()
    edges_df = pq.read_table(edges_path).to_pandas()

    total_nodes = len(nodes_df)
    total_edges = len(edges_df)

    if total_nodes > 0:
        out_deg = nodes_df["out_flow_count"].fillna(0).to_numpy(dtype=np.int64)
        in_deg = nodes_df["in_flow_count"].fillna(0).to_numpy(dtype=np.int64)
        total_deg = out_deg + in_deg
        isolated_nodes = int(np.sum(total_deg == 0))
        degree_summary = {
            "min_in_degree": int(in_deg.min()),
            "max_in_degree": int(in_deg.max()),
            "avg_in_degree": round(float(in_deg.mean()), 2),
            "min_out_degree": int(out_deg.min()),
            "max_out_degree": int(out_deg.max()),
            "avg_out_degree": round(float(out_deg.mean()), 2),
        }
        node_ids_arr = nodes_df["node_id"].to_numpy(dtype=np.int64)
        src_arr = edges_df["src_node_id"].to_numpy(dtype=np.int64) if total_edges > 0 else np.empty(0, dtype=np.int64)
        dst_arr = edges_df["dst_node_id"].to_numpy(dtype=np.int64) if total_edges > 0 else np.empty(0, dtype=np.int64)
        connected_components = _count_weakly_connected_components(node_ids_arr, src_arr, dst_arr)

        nodes_df = nodes_df.assign(_total_connections=total_deg)
        top_hubs_df = nodes_df.sort_values(
            by=["_total_connections", "node_id"],
            ascending=[False, True],
        ).head(8)
        top_hubs = [_serialize_node(rec) for rec in top_hubs_df.to_dict(orient="records")]
    else:
        isolated_nodes = 0
        connected_components = 0
        degree_summary = {
            "min_in_degree": 0,
            "max_in_degree": 0,
            "avg_in_degree": 0.0,
            "min_out_degree": 0,
            "max_out_degree": 0,
            "avg_out_degree": 0.0,
        }
        top_hubs = []

    if total_edges > 0:
        proto_series = edges_df["protocol"].fillna("UNKNOWN").astype(str).str.strip()
        proto_counts = proto_series.value_counts()
        protocol_distribution = [
            {
                "protocol": str(proto) if str(proto) else "UNKNOWN",
                "count": int(cnt),
                "pct": round((int(cnt) / total_edges) * 100.0, 2),
            }
            for proto, cnt in proto_counts.items()
        ]
    else:
        protocol_distribution = []

    filtered_edges = edges_df
    if protocol and protocol.strip() and protocol.strip().upper() != "ALL":
        target_proto = protocol.strip().upper()
        filtered_edges = filtered_edges[
            filtered_edges["protocol"].fillna("").astype(str).str.strip().str.upper() == target_proto
        ]

    search_term = search.strip() if search else ""
    matching_node_ids: set[int] = set()
    if search_term:
        search_lower = search_term.lower()
        ip_mask = nodes_df["ip"].fillna("").astype(str).str.lower().str.contains(search_lower, regex=False)
        if search_term.isdigit():
            id_mask = nodes_df["node_id"] == int(search_term)
            match_df = nodes_df[ip_mask | id_mask]
        else:
            match_df = nodes_df[ip_mask]
        matching_node_ids = set(match_df["node_id"].astype(int).tolist())

    if focus_node_id is not None:
        if focus_node_id not in set(nodes_df["node_id"].astype(int).tolist()):
            raise AppException(
                message=f"Node {focus_node_id} not found in graph {graph_id}.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="NODE_NOT_FOUND",
            )
        if direction == "outbound":
            hop1_edges = filtered_edges[filtered_edges["src_node_id"] == focus_node_id]
        elif direction == "inbound":
            hop1_edges = filtered_edges[filtered_edges["dst_node_id"] == focus_node_id]
        else:
            hop1_edges = filtered_edges[
                (filtered_edges["src_node_id"] == focus_node_id)
                | (filtered_edges["dst_node_id"] == focus_node_id)
            ]

        if hops >= 2:
            hop1_nodes = (
                set(hop1_edges["src_node_id"].astype(int).tolist())
                | set(hop1_edges["dst_node_id"].astype(int).tolist())
                | {focus_node_id}
            )
            if direction == "outbound":
                filtered_edges = filtered_edges[filtered_edges["src_node_id"].isin(hop1_nodes)]
            elif direction == "inbound":
                filtered_edges = filtered_edges[filtered_edges["dst_node_id"].isin(hop1_nodes)]
            else:
                filtered_edges = filtered_edges[
                    filtered_edges["src_node_id"].isin(hop1_nodes)
                    | filtered_edges["dst_node_id"].isin(hop1_nodes)
                ]
        else:
            filtered_edges = hop1_edges
        sampling_strategy = "neighbourhood_bfs"
    elif search_term:
        if matching_node_ids:
            filtered_edges = filtered_edges[
                filtered_edges["src_node_id"].isin(matching_node_ids)
                | filtered_edges["dst_node_id"].isin(matching_node_ids)
            ]
        else:
            filtered_edges = filtered_edges.iloc[0:0]
        sampling_strategy = "filtered_subgraph"
    elif protocol and protocol.strip() and protocol.strip().upper() != "ALL":
        sampling_strategy = "filtered_subgraph"
    else:
        sampling_strategy = "full_graph" if total_edges <= max_edges and total_nodes <= max_nodes else "top_hub_subgraph"

    filtered_edge_count = len(filtered_edges)

    if focus_node_id is not None:
        sampled_edges_df = filtered_edges.head(max_edges)
        incident_ids = set(sampled_edges_df["src_node_id"].astype(int).tolist()) | set(
            sampled_edges_df["dst_node_id"].astype(int).tolist()
        )
        incident_ids.add(focus_node_id)
        if len(incident_ids) > max_nodes:
            sub_nodes = nodes_df[nodes_df["node_id"].isin(incident_ids)].copy()
            sub_nodes["_is_focus"] = sub_nodes["node_id"] == focus_node_id
            sub_nodes = sub_nodes.sort_values(
                by=["_is_focus", "_total_connections", "node_id"],
                ascending=[False, False, True],
            ).head(max_nodes)
            keep_ids = set(sub_nodes["node_id"].astype(int).tolist())
            sampled_edges_df = sampled_edges_df[
                sampled_edges_df["src_node_id"].isin(keep_ids)
                & sampled_edges_df["dst_node_id"].isin(keep_ids)
            ]
        else:
            keep_ids = incident_ids
        sampled_nodes_df = nodes_df[nodes_df["node_id"].isin(keep_ids)]
        filtered_node_count = len(
                set(filtered_edges["src_node_id"].astype(int).tolist())
                | set(filtered_edges["dst_node_id"].astype(int).tolist())
                | {focus_node_id}
            )
    elif search_term:
        if not matching_node_ids:
            sampled_nodes_df = nodes_df.iloc[0:0]
            sampled_edges_df = filtered_edges.iloc[0:0]
            filtered_node_count = 0
        else:
            candidate_ids = set(matching_node_ids)
            if len(candidate_ids) < max_nodes and filtered_edge_count > 0:
                edge_head = filtered_edges.head(max_edges)
                neighbour_ids = set(edge_head["src_node_id"].astype(int).tolist()) | set(
                    edge_head["dst_node_id"].astype(int).tolist()
                )
                candidate_ids |= neighbour_ids
            sampled_nodes_df = (
                nodes_df[nodes_df["node_id"].isin(candidate_ids)]
                .sort_values(by=["_total_connections", "node_id"], ascending=[False, True])
                .head(max_nodes)
            )
            keep_ids = set(sampled_nodes_df["node_id"].astype(int).tolist())
            sampled_edges_df = filtered_edges[
                filtered_edges["src_node_id"].isin(keep_ids)
                & filtered_edges["dst_node_id"].isin(keep_ids)
            ].head(max_edges)
            filtered_node_count = len(matching_node_ids)
    else:
        sampled_nodes_df = nodes_df.sort_values(
            by=["_total_connections", "node_id"],
            ascending=[False, True],
        ).head(max_nodes)
        keep_ids = set(sampled_nodes_df["node_id"].astype(int).tolist())
        induced_edges = filtered_edges[
            filtered_edges["src_node_id"].isin(keep_ids)
            & filtered_edges["dst_node_id"].isin(keep_ids)
        ]
        if len(induced_edges) == 0 and len(filtered_edges) > 0:
            sampled_edges_df = _sample_representative_edges(filtered_edges, max_edges)
            keep_ids = set(sampled_edges_df["src_node_id"].astype(int).tolist()) | set(
                sampled_edges_df["dst_node_id"].astype(int).tolist()
            )
            sampled_nodes_df = nodes_df[nodes_df["node_id"].isin(keep_ids)].head(max_nodes)
            keep_ids = set(sampled_nodes_df["node_id"].astype(int).tolist())
            sampled_edges_df = sampled_edges_df[
                sampled_edges_df["src_node_id"].isin(keep_ids)
                & sampled_edges_df["dst_node_id"].isin(keep_ids)
            ]
        else:
            sampled_edges_df = _sample_representative_edges(induced_edges, max_edges)
        filtered_node_count = total_nodes

    rendered_nodes = [_serialize_node(rec) for rec in sampled_nodes_df.to_dict(orient="records")]
    rendered_edges = [_serialize_edge(rec) for rec in sampled_edges_df.to_dict(orient="records")]

    window_meta = read_graph_window_metadata(graph_rec, settings)
    exceeds_inference_limit = (
        total_edges > int(settings.max_inference_edges)
        or total_nodes > int(settings.max_inference_nodes)
    )

    return {
        "graph_id": graph_rec.id,
        "dataset_id": graph_rec.dataset_id,
        "graph_number": graph_rec.graph_number,
        "window_strategy": window_meta["window_strategy"],
        "exceeds_inference_limit": exceeds_inference_limit,
        "max_inference_edges": int(settings.max_inference_edges),
        "sampled": len(rendered_edges) < total_edges or len(rendered_nodes) < total_nodes,
        "sampling_strategy": sampling_strategy,
        "filtered_node_count": filtered_node_count,
        "filtered_edge_count": filtered_edge_count,
        "rendered_node_count": len(rendered_nodes),
        "rendered_edge_count": len(rendered_edges),
        "stats": {
            "total_nodes": total_nodes,
            "total_edges": total_edges,
            "self_loop_count": int(graph_rec.self_loop_count),
            "connected_components": connected_components,
            "isolated_nodes": isolated_nodes,
            "degree_summary": degree_summary,
            "protocol_distribution": protocol_distribution,
            "top_hubs": top_hubs,
        },
        "nodes": rendered_nodes,
        "edges": rendered_edges,
    }
