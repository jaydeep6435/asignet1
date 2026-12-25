
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch_geometric.data import Data

from app.core.exceptions import AppException
from app.ml.augmentations import AugmentationConfig
from app.ml.graph_dataset import (
    fit_graph_preprocessor,
    load_edge_labels,
    load_graph_artifacts,
    transform_graph_features,
)
from app.ml.pair_builder import build_edge_contrastive_pairs
from app.ml.pyg_adapter import FORBIDDEN_PYG_KEYS, prepare_pyg_bundle
from app.ml.splits import build_protocol_graph_views, generate_zero_day_splits
from app.services.graph_builder import EDGES_ARROW_SCHEMA, NODES_ARROW_SCHEMA
from app.services.preprocessing_service import NUMERIC_FEATURE_COLUMNS


def _write_synthetic_graph_and_labels(tmp_path: Path) -> tuple[Path, Path]:
    graph_dir = tmp_path / "graph"
    graph_dir.mkdir(parents=True, exist_ok=True)
    labels_path = tmp_path / "labels.parquet"

    ips = ["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.4"]
    edge_specs = [
        (0, 1, "TCP", "Benign", 100),
        (0, 1, "TCP", "Benign", 120),
        (1, 2, "UDP", "Benign", 80),
        (2, 3, "UDP", "Benign", 90),
        (3, 0, "TCP", "Benign", 110),
        (1, 0, "TCP", "Benign", 130),
        (0, 2, "TCP", "KnownAttack", 500),
        (0, 2, "TCP", "KnownAttack", 520),
        (2, 1, "TCP", "KnownAttack", 540),
        (3, 1, "UDP", "ZeroDayAttack", 900),
        (3, 2, "UDP", "ZeroDayAttack", 950),
        (1, 3, "TCP", "ZeroDayAttack", 990),
    ]

    edge_rows: list[dict] = []
    label_rows: list[dict] = []
    out_counts = [0] * 4
    in_counts = [0] * 4
    out_bytes = [0] * 4
    in_bytes = [0] * 4
    out_pkts = [0] * 4
    in_pkts = [0] * 4
    dst_ports: list[set[int]] = [set() for _ in range(4)]
    src_ports: list[set[int]] = [set() for _ in range(4)]

    for eid, (src, dst, proto, label, fwd_b) in enumerate(edge_specs):
        bwd_b = fwd_b // 2
        sport = 10000 + eid
        dport = 80 if proto == "TCP" else 53
        out_counts[src] += 1
        in_counts[dst] += 1
        out_bytes[src] += int(fwd_b)
        in_bytes[dst] += int(bwd_b)
        out_pkts[src] += 2
        in_pkts[dst] += 1
        dst_ports[src].add(dport)
        src_ports[dst].add(sport)

        row = {
            "edge_id": eid,
            "flow_id": eid,
            "source_row_index": eid,
            "src_node_id": src,
            "dst_node_id": dst,
            "src_ip": ips[src],
            "dst_ip": ips[dst],
            "src_port": sport,
            "dst_port": dport,
            "protocol": proto,
            "flow_start_ts": float(1000 + eid),
            "flow_end_ts": float(1001 + eid),
            "flow_duration_sec": 1.0,
            "fwd_packets": 2,
            "bwd_packets": 1,
            "fwd_bytes": int(fwd_b),
            "bwd_bytes": int(bwd_b),
            "total_packets": 3,
            "total_bytes": int(fwd_b + bwd_b),
            "pkt_len_min": 40.0,
            "pkt_len_max": 120.0,
            "pkt_len_mean": 80.0,
            "pkt_len_std": 20.0,
            "iat_min": 0.1,
            "iat_max": 0.5,
            "iat_mean": 0.3,
            "iat_std": 0.1,
            "syn_count": 1 if proto == "TCP" else 0,
            "ack_count": 1 if proto == "TCP" else 0,
            "fin_count": 0,
            "rst_count": 0,
            "psh_count": 0,
            "urg_count": 0,
        }
        for col in NUMERIC_FEATURE_COLUMNS:
            assert col in row
        edge_rows.append(row)
        label_rows.append(
            {"flow_id": eid, "source_row_index": eid, "label": label}
        )

    node_rows = [
        {
            "node_id": nid,
            "ip": ips[nid],
            "out_flow_count": out_counts[nid],
            "in_flow_count": in_counts[nid],
            "out_bytes_total": out_bytes[nid],
            "in_bytes_total": in_bytes[nid],
            "out_packets_total": out_pkts[nid],
            "in_packets_total": in_pkts[nid],
            "unique_dst_ports": len(dst_ports[nid]),
            "unique_src_ports": len(src_ports[nid]),
        }
        for nid in range(4)
    ]

    pq.write_table(pa.Table.from_pylist(node_rows, schema=NODES_ARROW_SCHEMA), graph_dir / "nodes.parquet")
    pq.write_table(pa.Table.from_pylist(edge_rows, schema=EDGES_ARROW_SCHEMA), graph_dir / "edges.parquet")
    (graph_dir / "graph_metadata.json").write_text(
        pd.Series({"node_count": 4, "edge_count": len(edge_rows)}).to_json(),
        encoding="utf-8",
    )
    pq.write_table(pa.Table.from_pylist(label_rows), labels_path)
    return graph_dir, labels_path

def test_pair_builder_provenance_alignment_and_no_self_negatives(tmp_path: Path) -> None:
    graph_dir, _ = _write_synthetic_graph_and_labels(tmp_path)
    artifacts = load_graph_artifacts(graph_dir)
    preprocessor = fit_graph_preprocessor(artifacts)
    prepared = transform_graph_features(artifacts, preprocessor)
    bundle = prepare_pyg_bundle(prepared)

    cfg = AugmentationConfig(
        edge_dropout_p=0.35,
        edge_feature_mask_p=0.2,
        node_feature_mask_p=0.1,
        enable_feature_noise=False,
    )
    batch = build_edge_contrastive_pairs(bundle, cfg, seed_view_1=101, seed_view_2=202)

    p = batch.num_positive_pairs
    assert p > 0
    assert batch.positive_view_1_indices.shape == (p,)
    assert batch.positive_view_2_indices.shape == (p,)
    assert batch.negative_pair_indices.shape == (p, p - 1)

    orig_from_v1 = batch.provenance.view_1_surviving_edge_indices[batch.positive_view_1_indices]
    orig_from_v2 = batch.provenance.view_2_surviving_edge_indices[batch.positive_view_2_indices]
    assert torch.equal(orig_from_v1, orig_from_v2)
    assert torch.equal(orig_from_v1, batch.provenance.anchor_original_edge_indices)

    v1_endpoints = batch.view_1.edge_index[:, batch.positive_view_1_indices]
    v2_endpoints = batch.view_2.edge_index[:, batch.positive_view_2_indices]
    assert torch.equal(v1_endpoints, v2_endpoints)

    v1_set = set(batch.provenance.view_1_surviving_edge_indices.tolist())
    v2_set = set(batch.provenance.view_2_surviving_edge_indices.tolist())
    assert set(batch.provenance.anchor_original_edge_indices.tolist()) == (v1_set & v2_set)

    for anchor_idx in range(p):
        neg_row = batch.negative_pair_indices[anchor_idx].tolist()
        assert anchor_idx not in neg_row
        assert all(0 <= n < p for n in neg_row)

    assert set(batch.view_1.keys()).isdisjoint(FORBIDDEN_PYG_KEYS)
    assert set(batch.view_2.keys()).isdisjoint(FORBIDDEN_PYG_KEYS)

def test_pair_builder_rejects_identical_view_seeds(tmp_path: Path) -> None:
    graph_dir, _ = _write_synthetic_graph_and_labels(tmp_path)
    artifacts = load_graph_artifacts(graph_dir)
    bundle = prepare_pyg_bundle(transform_graph_features(artifacts, fit_graph_preprocessor(artifacts)))

    with pytest.raises(AppException) as exc_info:
        build_edge_contrastive_pairs(
            bundle,
            AugmentationConfig(),
            seed_view_1=42,
            seed_view_2=42,
        )
    assert exc_info.value.error_code == "IDENTICAL_VIEW_SEEDS"

@pytest.mark.parametrize("protocol", ["strict_unseen", "unlabeled_exposure"])
def test_zero_day_protocol_safeguards_in_pair_builder(
    tmp_path: Path,
    protocol: str,
) -> None:
    graph_dir, labels_path = _write_synthetic_graph_and_labels(tmp_path)
    artifacts = load_graph_artifacts(graph_dir)
    edge_labels = load_edge_labels(labels_path, artifacts.edge_traceability)
    labels_df = pd.read_parquet(labels_path)

    split_result = generate_zero_day_splits(
        edge_labels,
        withheld_classes=("ZeroDayAttack",),
        protocol=protocol,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        support_per_class=2,
        seed=7,
    )
    views = build_protocol_graph_views(artifacts, split_result)
    assert views.pretrain_view is not None
    assert views.train_view is not None

    preprocessor = fit_graph_preprocessor(views.train_view)
    pretrain_prepared = transform_graph_features(views.pretrain_view, preprocessor)
    pretrain_bundle = prepare_pyg_bundle(pretrain_prepared)

    zero_day_flow_ids = set(
        labels_df.loc[labels_df["label"] == "ZeroDayAttack", "flow_id"].tolist()
    )
    pretrain_flow_ids = set(pretrain_bundle.edge_traceability["flow_id"].tolist())

    if protocol == "strict_unseen":
        assert pretrain_flow_ids.isdisjoint(zero_day_flow_ids)
    else:
        assert not pretrain_flow_ids.isdisjoint(zero_day_flow_ids)

    batch = build_edge_contrastive_pairs(
        pretrain_bundle,
        AugmentationConfig(edge_dropout_p=0.2),
        seed_view_1=11,
        seed_view_2=22,
    )
    assert batch.provenance.total_pretrain_edges == len(split_result.pretrain_indices)
    assert set(batch.view_1.keys()).isdisjoint(FORBIDDEN_PYG_KEYS)
    assert set(batch.view_2.keys()).isdisjoint(FORBIDDEN_PYG_KEYS)

def test_pair_builder_zero_and_single_surviving_anchor() -> None:
    empty_data = Data(
        x=torch.ones((2, 8), dtype=torch.float32),
        edge_index=torch.empty((2, 0), dtype=torch.int64),
        edge_attr=torch.empty((0, 4), dtype=torch.float32),
        num_nodes=2,
    )
    empty_batch = build_edge_contrastive_pairs(
        empty_data,
        AugmentationConfig(edge_dropout_p=0.2),
        seed_view_1=1,
        seed_view_2=2,
    )
    assert empty_batch.num_positive_pairs == 0
    assert empty_batch.positive_view_1_indices.shape == (0,)
    assert empty_batch.positive_view_2_indices.shape == (0,)
    assert empty_batch.negative_pair_indices.shape == (0, 0)

    single_data = Data(
        x=torch.ones((2, 8), dtype=torch.float32),
        edge_index=torch.tensor([[0], [1]], dtype=torch.int64),
        edge_attr=torch.ones((1, 4), dtype=torch.float32),
        num_nodes=2,
    )
    single_batch = build_edge_contrastive_pairs(
        single_data,
        AugmentationConfig(edge_dropout_p=0.0),
        seed_view_1=3,
        seed_view_2=4,
    )
    assert single_batch.num_positive_pairs == 1
    assert single_batch.positive_view_1_indices.tolist() == [0]
    assert single_batch.positive_view_2_indices.tolist() == [0]
    assert single_batch.negative_pair_indices.shape == (1, 0)

def test_pair_builder_max_negatives_boundaries() -> None:
    data = Data(
        x=torch.ones((4, 8), dtype=torch.float32),
        edge_index=torch.tensor([[0, 1, 2, 3, 0], [1, 2, 3, 0, 2]], dtype=torch.int64),
        edge_attr=torch.ones((5, 4), dtype=torch.float32),
        num_nodes=4,
    )
    cfg = AugmentationConfig(edge_dropout_p=0.0)

    subsampled = build_edge_contrastive_pairs(
        data,
        cfg,
        seed_view_1=10,
        seed_view_2=20,
        max_negatives=2,
        negative_seed=99,
    )
    assert subsampled.num_positive_pairs == 5
    assert subsampled.negative_pair_indices.shape == (5, 2)
    for i in range(5):
        row = subsampled.negative_pair_indices[i].tolist()
        assert i not in row
        assert len(set(row)) == 2

    capped = build_edge_contrastive_pairs(
        data,
        cfg,
        seed_view_1=10,
        seed_view_2=20,
        max_negatives=10,
    )
    assert capped.negative_pair_indices.shape == (5, 4)
