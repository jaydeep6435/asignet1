
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from fastapi import status
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from app.core.exceptions import AppException
from app.services.csv_ingestor import LABEL_COLUMN_ALIASES
from app.services.graph_builder import EDGES_ARROW_SCHEMA, NODES_ARROW_SCHEMA
from app.services.preprocessing_service import NUMERIC_FEATURE_COLUMNS

UNKNOWN_PROTOCOL_TOKEN = "__UNKNOWN__"
GRAPH_PREPROCESSOR_ARTIFACT_VERSION = "1.0.0"

NODE_FEATURE_COLUMNS: tuple[str, ...] = (
    "out_flow_count",
    "in_flow_count",
    "out_bytes_total",
    "in_bytes_total",
    "out_packets_total",
    "in_packets_total",
    "unique_dst_ports",
    "unique_src_ports",
)

EXCLUDED_NODE_COLUMNS: tuple[str, ...] = ("node_id", "ip")

EXCLUDED_EDGE_COLUMNS: tuple[str, ...] = (
    "edge_id",
    "flow_id",
    "source_row_index",
    "src_node_id",
    "dst_node_id",
    "src_ip",
    "dst_ip",
    "src_port",
    "dst_port",
    "flow_start_ts",
    "flow_end_ts",
)

ScalerType = Literal["standard", "robust"]

@dataclass(frozen=True)
class LoadedGraphArtifacts:

    nodes_df: pd.DataFrame
    edges_df: pd.DataFrame
    metadata: dict[str, Any]
    edge_index: np.ndarray
    node_traceability: pd.DataFrame
    edge_traceability: pd.DataFrame

@dataclass(frozen=True)
class GraphFeaturePreprocessor:

    protocol_categories: tuple[str, ...]
    protocol_encoder: OneHotEncoder
    edge_imputer: SimpleImputer
    edge_scaler: StandardScaler | RobustScaler
    node_imputer: SimpleImputer
    node_scaler: StandardScaler | RobustScaler
    node_feature_names: tuple[str, ...]
    edge_numeric_columns: tuple[str, ...]
    edge_feature_names: tuple[str, ...]
    scaler_type: ScalerType
    fitted_edge_count: int
    fitted_node_count: int

@dataclass(frozen=True)
class PreparedGraphDataset:

    node_x: np.ndarray
    edge_index: np.ndarray
    edge_attr: np.ndarray
    node_feature_names: tuple[str, ...]
    edge_feature_names: tuple[str, ...]
    node_traceability: pd.DataFrame
    edge_traceability: pd.DataFrame
    metadata: dict[str, Any]

@dataclass(frozen=True)
class EdgeLabels:

    label_column: str
    raw_labels: tuple[str | None, ...]
    y_ids: np.ndarray
    labeled_mask: np.ndarray
    label_to_id: dict[str, int]
    id_to_label: dict[int, str]
    flow_ids: np.ndarray

def load_graph_artifacts(graph_dir: Path) -> LoadedGraphArtifacts:
    nodes_path = graph_dir / "nodes.parquet"
    edges_path = graph_dir / "edges.parquet"
    meta_path = graph_dir / "graph_metadata.json"

    for required in (nodes_path, edges_path, meta_path):
        if not required.exists():
            raise AppException(
                message=f"Required graph artifact '{required.name}' is missing.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_GRAPH_ARTIFACT",
            )

    try:
        nodes_tbl = pq.read_table(nodes_path)
        edges_tbl = pq.read_table(edges_path)
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, pa.ArrowInvalid, json.JSONDecodeError) as exc:
        raise AppException(
            message=f"Corrupt or unreadable graph artifact: {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_GRAPH_ARTIFACT",
        ) from exc

    if not nodes_tbl.schema.equals(NODES_ARROW_SCHEMA, check_metadata=False):
        raise AppException(
            message="nodes.parquet schema does not match NODES_ARROW_SCHEMA.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_GRAPH_ARTIFACT",
        )
    if not edges_tbl.schema.equals(EDGES_ARROW_SCHEMA, check_metadata=False):
        raise AppException(
            message="edges.parquet schema does not match EDGES_ARROW_SCHEMA.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_GRAPH_ARTIFACT",
        )

    nodes_df = nodes_tbl.to_pandas()
    edges_df = edges_tbl.to_pandas()

    if metadata.get("node_count") != len(nodes_df) or metadata.get("edge_count") != len(edges_df):
        raise AppException(
            message="Graph metadata counts do not match Parquet row counts.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_GRAPH_ARTIFACT",
        )

    if nodes_df["node_id"].isna().any():
        raise AppException(
            message="nodes.parquet contains null node_id values.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_GRAPH_ARTIFACT",
        )

    node_ids = nodes_df["node_id"].astype(np.int64).to_numpy()
    if len(set(node_ids.tolist())) != len(node_ids):
        raise AppException(
            message="Duplicate node_id values detected in nodes.parquet.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_GRAPH_ARTIFACT",
        )
    expected_ids = np.arange(len(nodes_df), dtype=np.int64)
    if not np.array_equal(np.sort(node_ids), expected_ids):
        raise AppException(
            message="node_id values must be contiguous integers starting at 0.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_GRAPH_ARTIFACT",
        )

    nodes_df = nodes_df.sort_values("node_id", kind="mergesort").reset_index(drop=True)

    for col in ("edge_id", "flow_id", "src_node_id", "dst_node_id"):
        if edges_df[col].isna().any():
            raise AppException(
                message=f"edges.parquet contains null values in '{col}'.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_GRAPH_ARTIFACT",
            )

    if edges_df["edge_id"].nunique() != len(edges_df):
        raise AppException(
            message="Duplicate edge_id values detected in edges.parquet.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_GRAPH_ARTIFACT",
        )
    if edges_df["flow_id"].nunique() != len(edges_df):
        raise AppException(
            message="Duplicate flow_id values detected in edges.parquet.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_GRAPH_ARTIFACT",
        )

    src_nodes = edges_df["src_node_id"].astype(np.int64).to_numpy()
    dst_nodes = edges_df["dst_node_id"].astype(np.int64).to_numpy()
    num_nodes = len(nodes_df)
    if (
        (src_nodes < 0).any()
        or (src_nodes >= num_nodes).any()
        or (dst_nodes < 0).any()
        or (dst_nodes >= num_nodes).any()
    ):
        raise AppException(
            message="edges.parquet references non-existent node_id.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_GRAPH_ARTIFACT",
        )

    edge_index = np.vstack([src_nodes, dst_nodes]).astype(np.int64)
    node_traceability = nodes_df[["node_id", "ip"]].copy()
    edge_traceability = edges_df[
        ["edge_id", "flow_id", "source_row_index", "src_node_id", "dst_node_id"]
    ].copy()

    return LoadedGraphArtifacts(
        nodes_df=nodes_df,
        edges_df=edges_df,
        metadata=metadata,
        edge_index=edge_index,
        node_traceability=node_traceability,
        edge_traceability=edge_traceability,
    )

def _validate_partition_indices(
    allowed_edge_indices: np.ndarray | list[int],
    total_edges: int,
) -> np.ndarray:
    if isinstance(allowed_edge_indices, np.ndarray):
        if allowed_edge_indices.dtype == bool or not np.issubdtype(
            allowed_edge_indices.dtype, np.integer
        ):
            raise AppException(
                message="allowed_edge_indices must be an integer array.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_PARTITION_INDICES",
            )
        if allowed_edge_indices.ndim != 1:
            raise AppException(
                message="allowed_edge_indices must be a 1D sequence.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_PARTITION_INDICES",
            )
        idx_arr = allowed_edge_indices.astype(np.int64, copy=False)
    elif isinstance(allowed_edge_indices, (list, tuple)):
        if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in allowed_edge_indices):
            raise AppException(
                message="allowed_edge_indices must contain integers only.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_PARTITION_INDICES",
            )
        idx_arr = np.asarray(allowed_edge_indices, dtype=np.int64)
    else:
        raise AppException(
            message="allowed_edge_indices must be a 1D list, tuple, or integer ndarray.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_PARTITION_INDICES",
        )

    if len(idx_arr) == 0:
        raise AppException(
            message="Cannot construct a partition graph view from empty allowed_edge_indices.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="EMPTY_PARTITION_VIEW",
        )
    if (idx_arr < 0).any() or (idx_arr >= total_edges).any():
        raise AppException(
            message="allowed_edge_indices contains out-of-range or negative edge indices.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_PARTITION_INDICES",
        )
    if len(set(idx_arr.tolist())) != len(idx_arr):
        raise AppException(
            message="allowed_edge_indices contains duplicate edge indices.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_PARTITION_INDICES",
        )
    return idx_arr

def _count_unique_ports_per_node(
    node_ids: np.ndarray,
    port_series: pd.Series,
    num_nodes: int,
) -> np.ndarray:
    counts = np.zeros(num_nodes, dtype=np.int64)
    numeric_ports = pd.to_numeric(port_series, errors="coerce")
    valid_mask = numeric_ports.notna().to_numpy(dtype=bool)
    if not np.any(valid_mask):
        return counts
    pair_df = pd.DataFrame(
        {
            "node_id": node_ids[valid_mask],
            "port": numeric_ports.to_numpy()[valid_mask].astype(np.int64),
        }
    )
    nunique_by_node = pair_df.drop_duplicates().groupby("node_id", sort=False).size()
    if not nunique_by_node.empty:
        counts[nunique_by_node.index.to_numpy(dtype=np.int64)] = nunique_by_node.to_numpy(
            dtype=np.int64
        )
    return counts

def build_partition_graph_view(
    artifacts: LoadedGraphArtifacts,
    allowed_edge_indices: np.ndarray | list[int],
    *,
    view_name: str = "partition",
) -> LoadedGraphArtifacts:
    idx_arr = _validate_partition_indices(allowed_edge_indices, len(artifacts.edges_df))
    selected_edges = artifacts.edges_df.iloc[idx_arr].reset_index(drop=True).copy()

    src_ips_list = selected_edges["src_ip"].astype(str).tolist()
    dst_ips_list = selected_edges["dst_ip"].astype(str).tolist()
    unique_ips = sorted(set(src_ips_list) | set(dst_ips_list))
    ip_to_new_id = {ip: idx for idx, ip in enumerate(unique_ips)}
    num_nodes = len(unique_ips)

    new_src_arr = np.fromiter(
        (ip_to_new_id[ip] for ip in src_ips_list),
        dtype=np.int64,
        count=len(src_ips_list),
    )
    new_dst_arr = np.fromiter(
        (ip_to_new_id[ip] for ip in dst_ips_list),
        dtype=np.int64,
        count=len(dst_ips_list),
    )
    self_loops = int(np.count_nonzero(new_src_arr == new_dst_arr))

    selected_edges["src_node_id"] = new_src_arr
    selected_edges["dst_node_id"] = new_dst_arr

    out_flow_count = np.bincount(new_src_arr, minlength=num_nodes).astype(np.int64)
    in_flow_count = np.bincount(new_dst_arr, minlength=num_nodes).astype(np.int64)

    fwd_pkts_arr = (
        pd.to_numeric(selected_edges["fwd_packets"], errors="coerce")
        .fillna(0)
        .to_numpy(dtype=np.int64)
    )
    bwd_pkts_arr = (
        pd.to_numeric(selected_edges["bwd_packets"], errors="coerce")
        .fillna(0)
        .to_numpy(dtype=np.int64)
    )
    fwd_bytes_arr = (
        pd.to_numeric(selected_edges["fwd_bytes"], errors="coerce")
        .fillna(0)
        .to_numpy(dtype=np.int64)
    )
    bwd_bytes_arr = (
        pd.to_numeric(selected_edges["bwd_bytes"], errors="coerce")
        .fillna(0)
        .to_numpy(dtype=np.int64)
    )

    out_bytes_total = np.zeros(num_nodes, dtype=np.int64)
    in_bytes_total = np.zeros(num_nodes, dtype=np.int64)
    out_packets_total = np.zeros(num_nodes, dtype=np.int64)
    in_packets_total = np.zeros(num_nodes, dtype=np.int64)

    np.add.at(out_bytes_total, new_src_arr, fwd_bytes_arr)
    np.add.at(in_bytes_total, new_dst_arr, bwd_bytes_arr)
    np.add.at(out_packets_total, new_src_arr, fwd_pkts_arr)
    np.add.at(in_packets_total, new_dst_arr, bwd_pkts_arr)

    unique_dst_ports = _count_unique_ports_per_node(
        new_src_arr, selected_edges["dst_port"], num_nodes
    )
    unique_src_ports = _count_unique_ports_per_node(
        new_dst_arr, selected_edges["src_port"], num_nodes
    )

    nodes_df = pd.DataFrame(
        {
            "node_id": np.arange(num_nodes, dtype=np.int64),
            "ip": unique_ips,
            "out_flow_count": out_flow_count,
            "in_flow_count": in_flow_count,
            "out_bytes_total": out_bytes_total,
            "in_bytes_total": in_bytes_total,
            "out_packets_total": out_packets_total,
            "in_packets_total": in_packets_total,
            "unique_dst_ports": unique_dst_ports,
            "unique_src_ports": unique_src_ports,
        }
    )

    edge_index = np.vstack([new_src_arr, new_dst_arr]).astype(np.int64)
    node_traceability = nodes_df[["node_id", "ip"]].copy()
    edge_traceability = selected_edges[
        ["edge_id", "flow_id", "source_row_index", "src_node_id", "dst_node_id"]
    ].copy()

    view_meta = dict(artifacts.metadata)
    view_meta["partition_view"] = view_name
    view_meta["node_count"] = len(nodes_df)
    view_meta["edge_count"] = len(selected_edges)
    view_meta["self_loop_count"] = self_loops

    return LoadedGraphArtifacts(
        nodes_df=nodes_df,
        edges_df=selected_edges,
        metadata=view_meta,
        edge_index=edge_index,
        node_traceability=node_traceability,
        edge_traceability=edge_traceability,
    )

def _extract_numeric_matrix(df: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    mat = pd.DataFrame(index=df.index)
    for col in columns:
        series = pd.to_numeric(df[col], errors="coerce")
        mat[col] = series.replace([np.inf, -np.inf], np.nan).astype(np.float64)
    return mat.to_numpy(dtype=np.float64)

def _normalize_protocol_column(
    series: pd.Series,
    known_categories: set[str] | None = None,
) -> np.ndarray:
    cleaned = series.fillna(UNKNOWN_PROTOCOL_TOKEN).astype(str).str.strip()
    cleaned = cleaned.replace({"": UNKNOWN_PROTOCOL_TOKEN, "nan": UNKNOWN_PROTOCOL_TOKEN, "None": UNKNOWN_PROTOCOL_TOKEN})
    if known_categories is not None:
        cleaned = cleaned.where(cleaned.isin(known_categories), UNKNOWN_PROTOCOL_TOKEN)
    return cleaned.to_numpy(dtype=object).reshape(-1, 1)

def fit_graph_preprocessor(
    artifacts: LoadedGraphArtifacts,
    *,
    train_edge_indices: np.ndarray | list[int] | None = None,
    scaler_type: ScalerType = "standard",
) -> GraphFeaturePreprocessor:
    if train_edge_indices is not None:
        fit_view = build_partition_graph_view(
            artifacts,
            train_edge_indices,
            view_name="fit_train",
        )
    else:
        fit_view = artifacts

    train_edges = fit_view.edges_df
    train_nodes = fit_view.nodes_df
    if len(train_edges) == 0 or len(train_nodes) == 0:
        raise AppException(
            message="Cannot fit graph preprocessor on empty training data.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="EMPTY_TRAINING_DATA",
        )

    raw_train_protos = _normalize_protocol_column(train_edges["protocol"]).ravel().tolist()
    known_protos = sorted({p for p in raw_train_protos if p != UNKNOWN_PROTOCOL_TOKEN})
    protocol_categories = (*known_protos, UNKNOWN_PROTOCOL_TOKEN)

    protocol_encoder = OneHotEncoder(
        categories=[list(protocol_categories)],
        sparse_output=False,
        handle_unknown="ignore",
        dtype=np.float64,
    )
    protocol_encoder.fit(_normalize_protocol_column(train_edges["protocol"], set(known_protos)))

    edge_num_raw = _extract_numeric_matrix(train_edges, NUMERIC_FEATURE_COLUMNS)
    edge_imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    edge_num_imp = edge_imputer.fit_transform(edge_num_raw)
    edge_scaler: StandardScaler | RobustScaler = (
        RobustScaler() if scaler_type == "robust" else StandardScaler()
    )
    edge_scaler.fit(edge_num_imp)

    node_num_raw = _extract_numeric_matrix(train_nodes, NODE_FEATURE_COLUMNS)
    node_imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    node_num_imp = node_imputer.fit_transform(node_num_raw)
    node_scaler: StandardScaler | RobustScaler = (
        RobustScaler() if scaler_type == "robust" else StandardScaler()
    )
    node_scaler.fit(node_num_imp)

    proto_feature_names = tuple(f"protocol_{cat}" for cat in protocol_categories)
    edge_feature_names = proto_feature_names + NUMERIC_FEATURE_COLUMNS

    return GraphFeaturePreprocessor(
        protocol_categories=protocol_categories,
        protocol_encoder=protocol_encoder,
        edge_imputer=edge_imputer,
        edge_scaler=edge_scaler,
        node_imputer=node_imputer,
        node_scaler=node_scaler,
        node_feature_names=NODE_FEATURE_COLUMNS,
        edge_numeric_columns=NUMERIC_FEATURE_COLUMNS,
        edge_feature_names=edge_feature_names,
        scaler_type=scaler_type,
        fitted_edge_count=len(train_edges),
        fitted_node_count=len(train_nodes),
    )

def transform_graph_features(
    artifacts: LoadedGraphArtifacts,
    preprocessor: GraphFeaturePreprocessor,
) -> PreparedGraphDataset:
    if preprocessor.node_feature_names != NODE_FEATURE_COLUMNS:
        raise AppException(
            message="Node feature schema mismatch with fitted preprocessor.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INCOMPATIBLE_GRAPH_FEATURES",
        )
    if preprocessor.edge_numeric_columns != NUMERIC_FEATURE_COLUMNS:
        raise AppException(
            message="Edge numeric feature schema mismatch with fitted preprocessor.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INCOMPATIBLE_GRAPH_FEATURES",
        )

    known_protos = {c for c in preprocessor.protocol_categories if c != UNKNOWN_PROTOCOL_TOKEN}
    proto_arr = _normalize_protocol_column(artifacts.edges_df["protocol"], known_protos)
    proto_encoded = preprocessor.protocol_encoder.transform(proto_arr)

    edge_num_raw = _extract_numeric_matrix(artifacts.edges_df, preprocessor.edge_numeric_columns)
    edge_num_imp = preprocessor.edge_imputer.transform(edge_num_raw)
    edge_num_scaled = preprocessor.edge_scaler.transform(edge_num_imp)
    edge_attr = np.hstack([proto_encoded, edge_num_scaled]).astype(np.float64)

    node_num_raw = _extract_numeric_matrix(artifacts.nodes_df, preprocessor.node_feature_names)
    node_num_imp = preprocessor.node_imputer.transform(node_num_raw)
    node_x = preprocessor.node_scaler.transform(node_num_imp).astype(np.float64)

    return PreparedGraphDataset(
        node_x=node_x,
        edge_index=artifacts.edge_index.copy(),
        edge_attr=edge_attr,
        node_feature_names=preprocessor.node_feature_names,
        edge_feature_names=preprocessor.edge_feature_names,
        node_traceability=artifacts.node_traceability.copy(),
        edge_traceability=artifacts.edge_traceability.copy(),
        metadata=dict(artifacts.metadata),
    )

def load_edge_labels(
    labels_path: Path,
    edge_traceability: pd.DataFrame,
    *,
    label_column: str | None = None,
    label_to_id: dict[str, int] | None = None,
) -> EdgeLabels:
    if not labels_path.exists():
        raise AppException(
            message=f"Label artifact '{labels_path.name}' not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="LABELS_NOT_FOUND",
        )

    try:
        labels_df = pq.read_table(labels_path).to_pandas()
    except (OSError, pa.ArrowInvalid) as exc:
        raise AppException(
            message=f"Corrupt or unreadable labels.parquet: {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_LABELS_ARTIFACT",
        ) from exc

    if "flow_id" not in labels_df.columns:
        raise AppException(
            message="labels.parquet is missing required 'flow_id' join key.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_LABELS_ARTIFACT",
        )
    if labels_df["flow_id"].isna().any() or labels_df["flow_id"].nunique() != len(labels_df):
        raise AppException(
            message="Ambiguous labels.parquet: flow_id must be non-null and unique.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="AMBIGUOUS_LABEL_JOIN",
        )

    candidate_cols = [
        c for c in labels_df.columns if c not in {"flow_id", "source_row_index"}
    ]
    if label_column is not None:
        if label_column in candidate_cols:
            selected_col = label_column
        else:
            norm_req = label_column.strip().casefold()
            norm_matches = [c for c in candidate_cols if c.strip().casefold() == norm_req]
            if len(norm_matches) == 1:
                selected_col = norm_matches[0]
            elif len(norm_matches) > 1:
                raise AppException(
                    message=(
                        f"Ambiguous label columns matching '{label_column}' in labels.parquet: "
                        f"{norm_matches}. Specify the exact column name."
                    ),
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="AMBIGUOUS_LABEL_COLUMN",
                )
            else:
                raise AppException(
                    message=f"Requested label column '{label_column}' not found in labels.parquet.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="INVALID_LABEL_COLUMN",
                )
    elif len(candidate_cols) == 1:
        selected_col = candidate_cols[0]
    else:
        alias_matches = [c for c in candidate_cols if c.strip().lower() in LABEL_COLUMN_ALIASES]
        if len(alias_matches) == 1:
            selected_col = alias_matches[0]
        else:
            raise AppException(
                message=(
                    f"Ambiguous label columns in labels.parquet: {candidate_cols}. "
                    "Specify label_column explicitly."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="AMBIGUOUS_LABEL_COLUMN",
            )

    label_fids = labels_df["flow_id"].astype(np.int64).tolist()
    label_vals = labels_df[selected_col].tolist()
    flow_to_label: dict[int, str | None] = {}
    for fid, raw_val in zip(label_fids, label_vals, strict=True):
        if raw_val is None or pd.isna(raw_val):
            flow_to_label[fid] = None
        else:
            text = str(raw_val).strip()
            flow_to_label[fid] = text if text else None

    edge_flow_ids = edge_traceability["flow_id"].to_numpy(dtype=np.int64)
    raw_labels_list: list[str | None] = [
        flow_to_label.get(fid, None) for fid in edge_flow_ids.tolist()
    ]

    if label_to_id is None:
        distinct = sorted({lbl for lbl in raw_labels_list if lbl is not None})
        mapping = {lbl: idx for idx, lbl in enumerate(distinct)}
    else:
        mapping = dict(label_to_id)

    y_ids = np.full(len(raw_labels_list), -1, dtype=np.int64)
    labeled_mask = np.zeros(len(raw_labels_list), dtype=bool)
    for idx, lbl in enumerate(raw_labels_list):
        if lbl is not None:
            labeled_mask[idx] = True
            y_ids[idx] = mapping.get(lbl, -1)

    return EdgeLabels(
        label_column=selected_col,
        raw_labels=tuple(raw_labels_list),
        y_ids=y_ids,
        labeled_mask=labeled_mask,
        label_to_id=mapping,
        id_to_label={v: k for k, v in mapping.items()},
        flow_ids=edge_flow_ids,
    )

def _validate_graph_preprocessor(preprocessor: object) -> GraphFeaturePreprocessor:
    if not isinstance(preprocessor, GraphFeaturePreprocessor):
        raise AppException(
            message="Invalid or corrupt GraphFeaturePreprocessor artifact object.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_PREPROCESSOR_ARTIFACT",
        )
    if preprocessor.node_feature_names != NODE_FEATURE_COLUMNS:
        raise AppException(
            message="Persisted node_feature_names do not match NODE_FEATURE_COLUMNS.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INCOMPATIBLE_GRAPH_FEATURES",
        )
    if preprocessor.edge_numeric_columns != NUMERIC_FEATURE_COLUMNS:
        raise AppException(
            message="Persisted edge_numeric_columns do not match NUMERIC_FEATURE_COLUMNS.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INCOMPATIBLE_GRAPH_FEATURES",
        )
    expected_edge_names = (
        tuple(f"protocol_{cat}" for cat in preprocessor.protocol_categories)
        + preprocessor.edge_numeric_columns
    )
    if preprocessor.edge_feature_names != expected_edge_names:
        raise AppException(
            message="Corrupt GraphFeaturePreprocessor: edge_feature_names ordering mismatch.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_PREPROCESSOR_ARTIFACT",
        )
    if preprocessor.scaler_type not in {"standard", "robust"}:
        raise AppException(
            message=f"Unsupported persisted scaler_type '{preprocessor.scaler_type}'.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_PREPROCESSOR_ARTIFACT",
        )
    if (
        not hasattr(preprocessor.protocol_encoder, "categories_")
        or not hasattr(preprocessor.edge_imputer, "statistics_")
        or not hasattr(preprocessor.edge_scaler, "scale_")
        or not hasattr(preprocessor.node_imputer, "statistics_")
        or not hasattr(preprocessor.node_scaler, "scale_")
    ):
        raise AppException(
            message="Corrupt GraphFeaturePreprocessor: missing fitted transformer state.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_PREPROCESSOR_ARTIFACT",
        )
    if len(preprocessor.edge_imputer.statistics_) != len(preprocessor.edge_numeric_columns) or len(
        preprocessor.node_imputer.statistics_
    ) != len(preprocessor.node_feature_names):
        raise AppException(
            message="Corrupt GraphFeaturePreprocessor: imputer dimension mismatch.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_PREPROCESSOR_ARTIFACT",
        )
    return preprocessor

def save_graph_preprocessor(
    preprocessor: GraphFeaturePreprocessor,
    target_path: Path,
) -> Path:
    validated = _validate_graph_preprocessor(preprocessor)
    resolved_target = Path(target_path).resolve()
    resolved_target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = resolved_target.with_name(f".{resolved_target.name}.{uuid4().hex}.tmp")
    payload: dict[str, Any] = {
        "artifact_version": GRAPH_PREPROCESSOR_ARTIFACT_VERSION,
        "preprocessor": validated,
    }
    try:
        joblib.dump(payload, tmp_path)
        os.replace(tmp_path, resolved_target)
    except AppException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise AppException(
            message=f"Failed to persist GraphFeaturePreprocessor artifact: {exc}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="PREPROCESSOR_SAVE_FAILED",
        ) from exc
    return resolved_target

def load_graph_preprocessor(artifact_path: Path) -> GraphFeaturePreprocessor:
    resolved_path = Path(artifact_path).resolve()
    if not resolved_path.exists() or not resolved_path.is_file():
        raise AppException(
            message=f"Graph preprocessor artifact not found: '{resolved_path.name}'.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="MISSING_PREPROCESSOR_ARTIFACT",
        )
    try:
        loaded = joblib.load(resolved_path)
    except Exception as exc:
        raise AppException(
            message=f"Failed to read graph preprocessor artifact '{resolved_path.name}': {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_PREPROCESSOR_ARTIFACT",
        ) from exc

    if not isinstance(loaded, dict):
        raise AppException(
            message="Graph preprocessor payload must be a versioned mapping.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_PREPROCESSOR_ARTIFACT",
        )
    version = loaded.get("artifact_version")
    if version != GRAPH_PREPROCESSOR_ARTIFACT_VERSION:
        raise AppException(
            message=(
                f"Incompatible graph preprocessor version '{version}' "
                f"(expected '{GRAPH_PREPROCESSOR_ARTIFACT_VERSION}')."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INCOMPATIBLE_PREPROCESSOR_VERSION",
        )
    return _validate_graph_preprocessor(loaded.get("preprocessor"))

def prepare_cross_dataset_pair(
    source_graph_dir: Path,
    target_graph_dir: Path,
    *,
    source_train_edge_indices: np.ndarray | list[int] | None = None,
    scaler_type: ScalerType = "standard",
) -> tuple[PreparedGraphDataset, PreparedGraphDataset, GraphFeaturePreprocessor]:
    source_artifacts = load_graph_artifacts(source_graph_dir)
    target_artifacts = load_graph_artifacts(target_graph_dir)

    preprocessor = fit_graph_preprocessor(
        source_artifacts,
        train_edge_indices=source_train_edge_indices,
        scaler_type=scaler_type,
    )
    source_prepared = transform_graph_features(source_artifacts, preprocessor)
    target_prepared = transform_graph_features(target_artifacts, preprocessor)
    return source_prepared, target_prepared, preprocessor
