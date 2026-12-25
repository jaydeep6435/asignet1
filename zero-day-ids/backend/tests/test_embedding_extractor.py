
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from app.core.exceptions import AppException
from app.ml.checkpoint_manager import CheckpointCompatibilitySpec, CheckpointManager
from app.ml.embedding_extractor import (
    extract_edge_embeddings,
    extract_partition_embeddings,
    load_frozen_encoder,
)
from app.ml.experiment_registry import ExperimentConfig, FeatureSchemaMetadata
from app.ml.graph_dataset import (
    NODE_FEATURE_COLUMNS,
    LoadedGraphArtifacts,
    PreparedGraphDataset,
    fit_graph_preprocessor,
)
from app.ml.graph_transformer import GraphTransformerConfig, GraphTransformerEncoder
from app.ml.pyg_adapter import PyGGraphBundle, prepare_pyg_bundle
from app.services.preprocessing_service import NUMERIC_FEATURE_COLUMNS


def _make_schema() -> FeatureSchemaMetadata:
    edge_names = [*NUMERIC_FEATURE_COLUMNS, "protocol_TCP", "protocol___UNKNOWN__"]
    return FeatureSchemaMetadata(
        node_feature_names=list(NODE_FEATURE_COLUMNS),
        edge_feature_names=edge_names,
        node_dim=len(NODE_FEATURE_COLUMNS),
        edge_dim=len(edge_names),
        scaler_type="standard",
        protocol_categories=["TCP", "__UNKNOWN__"],
        fitted_edge_count=10,
        fitted_node_count=4,
    )

def _make_bundle(num_edges: int = 4) -> PyGGraphBundle:
    edge_names = (*NUMERIC_FEATURE_COLUMNS, "protocol_TCP", "protocol___UNKNOWN__")
    node_x = np.ones((4, len(NODE_FEATURE_COLUMNS)), dtype=np.float64)
    if num_edges == 0:
        edge_index = np.empty((2, 0), dtype=np.int64)
        edge_attr = np.empty((0, len(edge_names)), dtype=np.float64)
        edge_trace = pd.DataFrame(
            {"edge_id": [], "flow_id": [], "source_row_index": [], "src_ip": [], "dst_ip": []}
        )
    else:
        edge_index = np.array([[0, 1, 2, 3][:num_edges], [1, 2, 3, 0][:num_edges]], dtype=np.int64)
        edge_attr = np.ones((num_edges, len(edge_names)), dtype=np.float64)
        edge_trace = pd.DataFrame(
            {
                "edge_id": list(range(num_edges)),
                "flow_id": [100 + i for i in range(num_edges)],
                "source_row_index": list(range(num_edges)),
                "src_ip": [f"10.0.0.{i + 1}" for i in range(num_edges)],
                "dst_ip": [f"10.0.0.{i + 2}" for i in range(num_edges)],
            }
        )

    prepared = PreparedGraphDataset(
        node_x=node_x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        node_feature_names=NODE_FEATURE_COLUMNS,
        edge_feature_names=edge_names,
        node_traceability=pd.DataFrame({"node_id": [0, 1, 2, 3], "ip": ["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.4"]}),
        edge_traceability=edge_trace,
        metadata={"dataset_id": 1, "graph_id": 1},
    )
    return prepare_pyg_bundle(prepared)

def test_load_frozen_encoder_and_extract_embeddings_preserves_weights(tmp_path: Path) -> None:
    schema = _make_schema()
    model_cfg = GraphTransformerConfig(node_dim=schema.node_dim, edge_dim=schema.edge_dim)
    encoder_orig = GraphTransformerEncoder(model_cfg)
    initial_weights = {k: v.clone() for k, v in encoder_orig.state_dict().items()}

    ckpt_mgr = CheckpointManager(base_dir=tmp_path)
    exp_cfg = ExperimentConfig(
        experiment_name="m331_extract",
        seed=42,
        dataset_id=1,
        graph_id=1,
        zero_day_protocol="strict_unseen",
        withheld_attack_classes=["ZeroDayAttack"],
    )
    ckpt_mgr.save_checkpoint(
        experiment_id="exp_m331",
        filename="best.pt",
        config=exp_cfg,
        feature_schema=schema,
        epoch=3,
        global_step=3,
        model_state_dict=encoder_orig.state_dict(),
    )

    compat = CheckpointCompatibilitySpec(
        node_feature_names=tuple(schema.node_feature_names),
        edge_feature_names=tuple(schema.edge_feature_names),
        zero_day_protocol="strict_unseen",
        withheld_attack_classes=("ZeroDayAttack",),
        experiment_id="exp_m331",
    )
    frozen, payload = load_frozen_encoder(
        checkpoint_manager=ckpt_mgr,
        experiment_id="exp_m331",
        filename="best.pt",
        model_config=model_cfg,
        compatibility=compat,
    )

    assert frozen.training is False
    assert all(not p.requires_grad for p in frozen.parameters())

    bundle = _make_bundle(num_edges=4)
    extracted = extract_edge_embeddings(frozen, bundle, checkpoint_metadata=payload)

    assert extracted.embeddings.shape == (4, 64)
    assert extracted.embeddings.dtype == torch.float32
    assert extracted.embeddings.requires_grad is False
    assert extracted.flow_ids.tolist() == [100, 101, 102, 103]
    assert extracted.metadata["return_projection"] is False
    assert extracted.metadata["checkpoint_epoch"] == 3

    for k, v in frozen.state_dict().items():
        assert torch.equal(v, initial_weights[k])
    assert frozen.training is False

def test_extract_edge_embeddings_empty_and_invalid_inputs() -> None:
    schema = _make_schema()
    encoder = GraphTransformerEncoder(GraphTransformerConfig(node_dim=schema.node_dim, edge_dim=schema.edge_dim))
    encoder.eval()

    empty_bundle = _make_bundle(num_edges=0)
    res_empty = extract_edge_embeddings(encoder, empty_bundle)
    assert res_empty.embeddings.shape == (0, 64)
    assert len(res_empty.flow_ids) == 0

    dup_bundle = _make_bundle(num_edges=2)
    dup_trace = dup_bundle.edge_traceability.copy()
    dup_trace["flow_id"] = [55, 55]
    dup_bundle_bad = PyGGraphBundle(
        data=dup_bundle.data,
        node_feature_names=dup_bundle.node_feature_names,
        edge_feature_names=dup_bundle.edge_feature_names,
        continuous_edge_feature_indices=dup_bundle.continuous_edge_feature_indices,
        node_traceability=dup_bundle.node_traceability,
        edge_traceability=dup_trace,
        metadata=dup_bundle.metadata,
    )
    with pytest.raises(AppException) as exc_dup:
        extract_edge_embeddings(encoder, dup_bundle_bad)
    assert exc_dup.value.error_code == "AMBIGUOUS_FLOW_TRACEABILITY"

    nan_data = Data(
        x=torch.full((4, schema.node_dim), float("nan"), dtype=torch.float32),
        edge_index=dup_bundle.data.edge_index,
        edge_attr=dup_bundle.data.edge_attr,
        num_nodes=4,
    )
    nan_bundle = PyGGraphBundle(
        data=nan_data,
        node_feature_names=dup_bundle.node_feature_names,
        edge_feature_names=dup_bundle.edge_feature_names,
        continuous_edge_feature_indices=dup_bundle.continuous_edge_feature_indices,
        node_traceability=dup_bundle.node_traceability,
        edge_traceability=dup_bundle.edge_traceability,
        metadata=dup_bundle.metadata,
    )
    with pytest.raises(AppException) as exc_nan:
        extract_edge_embeddings(encoder, nan_bundle)
    assert exc_nan.value.error_code == "NON_FINITE_EMBEDDINGS"

def test_extract_edge_embeddings_traceability_errors() -> None:
    schema = _make_schema()
    encoder = GraphTransformerEncoder(GraphTransformerConfig(node_dim=schema.node_dim, edge_dim=schema.edge_dim))
    encoder.eval()
    base = _make_bundle(num_edges=3)

    no_fid_trace = base.edge_traceability.drop(columns=["flow_id"])
    no_fid_bundle = PyGGraphBundle(
        data=base.data,
        node_feature_names=base.node_feature_names,
        edge_feature_names=base.edge_feature_names,
        continuous_edge_feature_indices=base.continuous_edge_feature_indices,
        node_traceability=base.node_traceability,
        edge_traceability=no_fid_trace,
        metadata=base.metadata,
    )
    with pytest.raises(AppException) as exc_missing:
        extract_edge_embeddings(encoder, no_fid_bundle)
    assert exc_missing.value.error_code == "MISSING_FLOW_TRACEABILITY"

    null_fid_trace = base.edge_traceability.copy()
    null_fid_trace["flow_id"] = [100.0, np.nan, 102.0]
    null_fid_bundle = PyGGraphBundle(
        data=base.data,
        node_feature_names=base.node_feature_names,
        edge_feature_names=base.edge_feature_names,
        continuous_edge_feature_indices=base.continuous_edge_feature_indices,
        node_traceability=base.node_traceability,
        edge_traceability=null_fid_trace,
        metadata=base.metadata,
    )
    with pytest.raises(AppException) as exc_null:
        extract_edge_embeddings(encoder, null_fid_bundle)
    assert exc_null.value.error_code == "AMBIGUOUS_FLOW_TRACEABILITY"

    short_trace = base.edge_traceability.iloc[:2].copy()
    mismatch_bundle = PyGGraphBundle(
        data=base.data,
        node_feature_names=base.node_feature_names,
        edge_feature_names=base.edge_feature_names,
        continuous_edge_feature_indices=base.continuous_edge_feature_indices,
        node_traceability=base.node_traceability,
        edge_traceability=short_trace,
        metadata=base.metadata,
    )
    with pytest.raises(AppException) as exc_count:
        extract_edge_embeddings(encoder, mismatch_bundle)
    assert exc_count.value.error_code == "TRACEABILITY_COUNT_MISMATCH"

def test_extract_partition_embeddings_reuses_fitted_preprocessor_without_refitting() -> None:
    def _make_artifacts(*, num_edges: int, protocol: str, scale: float, start_fid: int) -> LoadedGraphArtifacts:
        node_rows = [
            {
                "node_id": nid,
                "ip": f"10.0.0.{nid + 1}",
                "out_flow_count": nid + 1,
                "in_flow_count": nid + 1,
                "out_bytes_total": int(100 * scale),
                "in_bytes_total": int(50 * scale),
                "out_packets_total": 2,
                "in_packets_total": 1,
                "unique_dst_ports": 1,
                "unique_src_ports": 1,
            }
            for nid in range(3)
        ]
        edge_rows = []
        for idx in range(num_edges):
            row: dict[str, object] = {
                "edge_id": idx,
                "flow_id": start_fid + idx,
                "source_row_index": idx,
                "src_node_id": idx % 3,
                "dst_node_id": (idx + 1) % 3,
                "src_ip": f"10.0.0.{(idx % 3) + 1}",
                "dst_ip": f"10.0.0.{((idx + 1) % 3) + 1}",
                "src_port": 1000 + idx,
                "dst_port": 80,
                "protocol": protocol,
            }
            for col_idx, col in enumerate(NUMERIC_FEATURE_COLUMNS):
                row[col] = float((idx + 1) * (col_idx + 1) * scale)
            edge_rows.append(row)

        nodes_df = pd.DataFrame(node_rows)
        edges_df = pd.DataFrame(edge_rows)
        edge_index = np.vstack(
            [edges_df["src_node_id"].to_numpy(dtype=np.int64), edges_df["dst_node_id"].to_numpy(dtype=np.int64)]
        )
        return LoadedGraphArtifacts(
            nodes_df=nodes_df,
            edges_df=edges_df,
            metadata={"node_count": 3, "edge_count": num_edges},
            edge_index=edge_index,
            node_traceability=nodes_df[["node_id", "ip"]].copy(),
            edge_traceability=edges_df[["edge_id", "flow_id", "source_row_index", "src_ip", "dst_ip"]].copy(),
        )

    train_artifacts = _make_artifacts(num_edges=4, protocol="TCP", scale=1.0, start_fid=10)
    preprocessor = fit_graph_preprocessor(train_artifacts)

    orig_edge_mean = preprocessor.edge_scaler.mean_.copy()
    orig_edge_scale = preprocessor.edge_scaler.scale_.copy()
    orig_node_mean = preprocessor.node_scaler.mean_.copy()
    orig_node_scale = preprocessor.node_scaler.scale_.copy()
    orig_protos = preprocessor.protocol_categories
    orig_fitted_edges = preprocessor.fitted_edge_count

    eval_artifacts = _make_artifacts(num_edges=3, protocol="SCTP", scale=500.0, start_fid=200)
    encoder = GraphTransformerEncoder(
        GraphTransformerConfig(
            node_dim=len(preprocessor.node_feature_names),
            edge_dim=len(preprocessor.edge_feature_names),
        )
    )
    encoder.eval()

    extracted = extract_partition_embeddings(
        partition_view=eval_artifacts,
        preprocessor=preprocessor,
        encoder=encoder,
    )

    assert extracted.embeddings.shape == (3, 64)
    assert extracted.embeddings.requires_grad is False
    assert extracted.flow_ids.tolist() == [200, 201, 202]

    assert np.array_equal(preprocessor.edge_scaler.mean_, orig_edge_mean)
    assert np.array_equal(preprocessor.edge_scaler.scale_, orig_edge_scale)
    assert np.array_equal(preprocessor.node_scaler.mean_, orig_node_mean)
    assert np.array_equal(preprocessor.node_scaler.scale_, orig_node_scale)
    assert preprocessor.protocol_categories == orig_protos
    assert preprocessor.fitted_edge_count == orig_fitted_edges
