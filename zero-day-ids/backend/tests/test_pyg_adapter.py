
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from app.core.exceptions import AppException
from app.ml.graph_dataset import NODE_FEATURE_COLUMNS, PreparedGraphDataset
from app.ml.pyg_adapter import (
    FORBIDDEN_PYG_KEYS,
    identify_continuous_edge_indices,
    prepare_pyg_bundle,
    to_pyg_data,
)
from app.services.preprocessing_service import NUMERIC_FEATURE_COLUMNS


def _make_prepared_dataset() -> PreparedGraphDataset:
    edge_feature_names = (
        *NUMERIC_FEATURE_COLUMNS,
        "protocol_TCP",
        "protocol_UDP",
        "protocol___UNKNOWN__",
    )
    node_x = np.arange(3 * len(NODE_FEATURE_COLUMNS), dtype=np.float64).reshape(
        3, len(NODE_FEATURE_COLUMNS)
    )
    edge_index = np.array([[0, 0, 1, 0], [1, 1, 2, 0]], dtype=np.int64)
    edge_attr = np.zeros((4, len(edge_feature_names)), dtype=np.float64)
    edge_attr[:, : len(NUMERIC_FEATURE_COLUMNS)] = np.arange(
        4 * len(NUMERIC_FEATURE_COLUMNS), dtype=np.float64
    ).reshape(4, len(NUMERIC_FEATURE_COLUMNS))
    tcp_idx = len(NUMERIC_FEATURE_COLUMNS)
    udp_idx = tcp_idx + 1
    edge_attr[0, tcp_idx] = 1.0
    edge_attr[1, tcp_idx] = 1.0
    edge_attr[2, udp_idx] = 1.0
    edge_attr[3, tcp_idx] = 1.0

    node_trace = pd.DataFrame(
        {"node_id": [0, 1, 2], "ip": ["10.0.0.1", "10.0.0.2", "10.0.0.3"]}
    )
    edge_trace = pd.DataFrame(
        {
            "edge_id": [0, 1, 2, 3],
            "flow_id": ["f0", "f1", "f2", "f3"],
            "source_row_index": [0, 1, 2, 3],
            "src_ip": ["10.0.0.1", "10.0.0.1", "10.0.0.2", "10.0.0.1"],
            "dst_ip": ["10.0.0.2", "10.0.0.2", "10.0.0.3", "10.0.0.1"],
        }
    )

    return PreparedGraphDataset(
        node_x=node_x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        node_feature_names=NODE_FEATURE_COLUMNS,
        edge_feature_names=edge_feature_names,
        node_traceability=node_trace,
        edge_traceability=edge_trace,
        metadata={"dataset_id": 1, "graph_id": 1},
    )

def test_to_pyg_data_shapes_dtypes_and_topology() -> None:
    prepared = _make_prepared_dataset()
    data = to_pyg_data(prepared)

    assert data.x.dtype == torch.float32
    assert data.x.shape == (3, len(NODE_FEATURE_COLUMNS))
    assert data.edge_index.dtype == torch.int64
    assert data.edge_index.shape == (2, 4)
    assert data.edge_attr.dtype == torch.float32
    assert data.edge_attr.shape == (4, len(prepared.edge_feature_names))
    assert data.num_nodes == 3

    assert data.edge_index.tolist() == [[0, 0, 1, 0], [1, 1, 2, 0]]
    assert data.is_directed()

def test_pyg_data_excludes_labels_and_traceability_identifiers() -> None:
    prepared = _make_prepared_dataset()
    bundle = prepare_pyg_bundle(prepared)

    keys = set(bundle.data.keys())
    assert keys == {"x", "edge_index", "edge_attr", "num_nodes"}
    assert keys.isdisjoint(FORBIDDEN_PYG_KEYS)

    assert list(bundle.edge_traceability["flow_id"]) == ["f0", "f1", "f2", "f3"]
    assert list(bundle.node_traceability["ip"]) == ["10.0.0.1", "10.0.0.2", "10.0.0.3"]

def test_identify_continuous_edge_indices_excludes_protocol_onehot() -> None:
    prepared = _make_prepared_dataset()
    cont_indices = identify_continuous_edge_indices(prepared.edge_feature_names)
    cont_names = [prepared.edge_feature_names[i] for i in cont_indices]

    assert cont_names == list(NUMERIC_FEATURE_COLUMNS)
    assert all(not name.startswith("protocol_") for name in cont_names)

def test_to_pyg_data_rejects_non_finite_and_out_of_bounds() -> None:
    prepared = _make_prepared_dataset()
    bad_x = prepared.node_x.copy()
    bad_x[0, 0] = np.nan
    with pytest.raises(AppException) as exc_info:
        to_pyg_data(
            PreparedGraphDataset(
                node_x=bad_x,
                edge_index=prepared.edge_index,
                edge_attr=prepared.edge_attr,
                node_feature_names=prepared.node_feature_names,
                edge_feature_names=prepared.edge_feature_names,
                node_traceability=prepared.node_traceability,
                edge_traceability=prepared.edge_traceability,
                metadata=prepared.metadata,
            )
        )
    assert exc_info.value.error_code == "INVALID_PYG_INPUT"

    bad_edge_index = np.array([[0, 5], [1, 2]], dtype=np.int64)
    with pytest.raises(AppException) as exc_info_2:
        to_pyg_data(
            PreparedGraphDataset(
                node_x=prepared.node_x,
                edge_index=bad_edge_index,
                edge_attr=prepared.edge_attr,
                node_feature_names=prepared.node_feature_names,
                edge_feature_names=prepared.edge_feature_names,
                node_traceability=prepared.node_traceability,
                edge_traceability=prepared.edge_traceability,
                metadata=prepared.metadata,
            )
        )
    assert exc_info_2.value.error_code == "INVALID_PYG_INPUT"
