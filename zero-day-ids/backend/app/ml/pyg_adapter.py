
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from fastapi import status
from torch_geometric.data import Data

from app.core.exceptions import AppException
from app.ml.graph_dataset import PreparedGraphDataset
from app.services.preprocessing_service import NUMERIC_FEATURE_COLUMNS

FORBIDDEN_PYG_KEYS: frozenset[str] = frozenset(
    {
        "y",
        "label",
        "labels",
        "attack_cat",
        "attack_type",
        "ip",
        "src_ip",
        "dst_ip",
        "src_port",
        "dst_port",
        "flow_id",
        "source_row_index",
        "node_id",
        "edge_id",
    }
)

@dataclass(frozen=True)
class PyGGraphBundle:

    data: Data
    node_feature_names: tuple[str, ...]
    edge_feature_names: tuple[str, ...]
    continuous_edge_feature_indices: tuple[int, ...]
    node_traceability: pd.DataFrame
    edge_traceability: pd.DataFrame
    metadata: dict[str, Any]

def identify_continuous_edge_indices(
    edge_feature_names: tuple[str, ...] | list[str],
    *,
    continuous_feature_names: tuple[str, ...] | frozenset[str] = NUMERIC_FEATURE_COLUMNS,
) -> tuple[int, ...]:
    allowed = set(continuous_feature_names)
    return tuple(
        idx
        for idx, name in enumerate(edge_feature_names)
        if name in allowed and not name.startswith("protocol_")
    )

def _validate_prepared_graph(prepared: PreparedGraphDataset) -> None:
    if prepared.node_x.ndim != 2:
        raise AppException(
            message="Prepared node_x must be a 2D array.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_PYG_INPUT",
        )
    if prepared.edge_index.ndim != 2 or prepared.edge_index.shape[0] != 2:
        raise AppException(
            message="Prepared edge_index must have shape [2, E].",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_PYG_INPUT",
        )
    if prepared.edge_attr.ndim != 2:
        raise AppException(
            message="Prepared edge_attr must be a 2D array.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_PYG_INPUT",
        )
    num_nodes = prepared.node_x.shape[0]
    num_edges = prepared.edge_index.shape[1]
    if prepared.edge_attr.shape[0] != num_edges:
        raise AppException(
            message="Prepared edge_attr row count must match edge_index column count.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_PYG_INPUT",
        )
    if prepared.node_x.shape[1] != len(prepared.node_feature_names):
        raise AppException(
            message="node_x feature dimension does not match node_feature_names.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_PYG_INPUT",
        )
    if prepared.edge_attr.shape[1] != len(prepared.edge_feature_names):
        raise AppException(
            message="edge_attr feature dimension does not match edge_feature_names.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_PYG_INPUT",
        )
    if not np.isfinite(prepared.node_x).all():
        raise AppException(
            message="Prepared node_x contains non-finite values.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_PYG_INPUT",
        )
    if not np.isfinite(prepared.edge_attr).all():
        raise AppException(
            message="Prepared edge_attr contains non-finite values.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_PYG_INPUT",
        )
    if num_edges > 0:
        min_idx = int(prepared.edge_index.min())
        max_idx = int(prepared.edge_index.max())
        if min_idx < 0 or max_idx >= num_nodes:
            raise AppException(
                message="Prepared edge_index references out-of-range node indices.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_PYG_INPUT",
            )

def to_pyg_data(prepared: PreparedGraphDataset) -> Data:
    _validate_prepared_graph(prepared)

    x_tensor = torch.tensor(
        np.ascontiguousarray(prepared.node_x, dtype=np.float32),
        dtype=torch.float32,
    )
    edge_index_tensor = torch.tensor(
        np.ascontiguousarray(prepared.edge_index, dtype=np.int64),
        dtype=torch.int64,
    )
    edge_attr_tensor = torch.tensor(
        np.ascontiguousarray(prepared.edge_attr, dtype=np.float32),
        dtype=torch.float32,
    )

    data = Data(
        x=x_tensor,
        edge_index=edge_index_tensor,
        edge_attr=edge_attr_tensor,
        num_nodes=int(prepared.node_x.shape[0]),
    )
    return data

def prepare_pyg_bundle(prepared: PreparedGraphDataset) -> PyGGraphBundle:
    data = to_pyg_data(prepared)
    continuous_indices = identify_continuous_edge_indices(prepared.edge_feature_names)
    return PyGGraphBundle(
        data=data,
        node_feature_names=tuple(prepared.node_feature_names),
        edge_feature_names=tuple(prepared.edge_feature_names),
        continuous_edge_feature_indices=continuous_indices,
        node_traceability=prepared.node_traceability.copy(deep=True),
        edge_traceability=prepared.edge_traceability.copy(deep=True),
        metadata=dict(prepared.metadata),
    )
