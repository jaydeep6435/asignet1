
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from app.ml.augmentations import AugmentationConfig
from app.ml.checkpoint_manager import CheckpointManager
from app.ml.experiment_registry import (
    ExperimentConfig,
    ExperimentRegistry,
    FeatureSchemaMetadata,
)
from app.ml.graph_dataset import (
    fit_graph_preprocessor,
    load_edge_labels,
    load_graph_artifacts,
    transform_graph_features,
)
from app.ml.graph_transformer import GraphTransformerConfig
from app.ml.pyg_adapter import PyGGraphBundle, prepare_pyg_bundle
from app.ml.splits import build_protocol_graph_views, generate_zero_day_splits
from app.ml.ssl_trainer import SelfSupervisedTrainer, SSLTrainingConfig
from app.services.graph_builder import EDGES_ARROW_SCHEMA, NODES_ARROW_SCHEMA
from app.services.preprocessing_service import NUMERIC_FEATURE_COLUMNS


def _write_synthetic_graph(tmp_path: Path) -> tuple[Path, Path]:
    graph_dir = tmp_path / "graph"
    graph_dir.mkdir(parents=True, exist_ok=True)
    labels_path = tmp_path / "labels.parquet"

    ips = ["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.4", "10.0.0.5"]
    edge_specs = [
        (0, 1, "TCP", "Benign", 100),
        (1, 2, "TCP", "Benign", 110),
        (2, 3, "UDP", "Benign", 120),
        (3, 4, "UDP", "Benign", 130),
        (4, 0, "TCP", "Benign", 140),
        (0, 2, "TCP", "Benign", 150),
        (1, 3, "UDP", "Benign", 160),
        (2, 4, "TCP", "Benign", 170),
        (0, 3, "TCP", "KnownAttack", 500),
        (1, 4, "TCP", "KnownAttack", 520),
        (3, 0, "TCP", "KnownAttack", 540),
        (4, 1, "TCP", "KnownAttack", 560),
        (2, 0, "UDP", "ZeroDayAttack", 900),
        (3, 1, "UDP", "ZeroDayAttack", 920),
        (4, 2, "TCP", "ZeroDayAttack", 940),
    ]

    edge_rows: list[dict] = []
    label_rows: list[dict] = []
    n = len(ips)
    out_counts, in_counts = [0] * n, [0] * n
    out_bytes, in_bytes = [0] * n, [0] * n
    out_pkts, in_pkts = [0] * n, [0] * n
    dst_ports: list[set[int]] = [set() for _ in range(n)]
    src_ports: list[set[int]] = [set() for _ in range(n)]

    for eid, (src, dst, proto, label, fwd_b) in enumerate(edge_specs):
        bwd_b = fwd_b // 2
        sport = 20000 + eid
        dport = 443 if proto == "TCP" else 53
        out_counts[src] += 1
        in_counts[dst] += 1
        out_bytes[src] += fwd_b
        in_bytes[dst] += bwd_b
        out_pkts[src] += 3
        in_pkts[dst] += 2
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
            "flow_end_ts": float(1002 + eid),
            "flow_duration_sec": 2.0,
            "fwd_packets": 3,
            "bwd_packets": 2,
            "fwd_bytes": fwd_b,
            "bwd_bytes": bwd_b,
            "total_packets": 5,
            "total_bytes": fwd_b + bwd_b,
            "pkt_len_min": 40.0,
            "pkt_len_max": 160.0,
            "pkt_len_mean": 100.0,
            "pkt_len_std": 25.0,
            "iat_min": 0.1,
            "iat_max": 0.6,
            "iat_mean": 0.3,
            "iat_std": 0.1,
            "syn_count": 1 if proto == "TCP" else 0,
            "ack_count": 2 if proto == "TCP" else 0,
            "fin_count": 0,
            "rst_count": 0,
            "psh_count": 0,
            "urg_count": 0,
        }
        for col in NUMERIC_FEATURE_COLUMNS:
            assert col in row
        edge_rows.append(row)
        label_rows.append({"flow_id": eid, "source_row_index": eid, "label": label})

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
        for nid in range(n)
    ]

    pq.write_table(pa.Table.from_pylist(node_rows, schema=NODES_ARROW_SCHEMA), graph_dir / "nodes.parquet")
    pq.write_table(pa.Table.from_pylist(edge_rows, schema=EDGES_ARROW_SCHEMA), graph_dir / "edges.parquet")
    (graph_dir / "graph_metadata.json").write_text(
        pd.Series({"node_count": n, "edge_count": len(edge_rows)}).to_json(),
        encoding="utf-8",
    )
    pq.write_table(pa.Table.from_pylist(label_rows), labels_path)
    return graph_dir, labels_path

def _prepare_protocol_bundles(
    tmp_path: Path,
    protocol: str,
) -> tuple[PyGGraphBundle, PyGGraphBundle, FeatureSchemaMetadata]:
    graph_dir, labels_path = _write_synthetic_graph(tmp_path)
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
    assert views.val_view is not None

    preprocessor = fit_graph_preprocessor(views.train_view)
    pretrain_bundle = prepare_pyg_bundle(transform_graph_features(views.pretrain_view, preprocessor))
    val_bundle = prepare_pyg_bundle(transform_graph_features(views.val_view, preprocessor))

    zd_flows = set(labels_df.loc[labels_df["label"] == "ZeroDayAttack", "flow_id"].tolist())
    pretrain_flows = set(pretrain_bundle.edge_traceability["flow_id"].tolist())
    if protocol == "strict_unseen":
        assert pretrain_flows.isdisjoint(zd_flows)
    else:
        assert not pretrain_flows.isdisjoint(zd_flows)

    schema = FeatureSchemaMetadata.from_preprocessor(preprocessor)
    return pretrain_bundle, val_bundle, schema

@pytest.mark.parametrize("protocol", ["strict_unseen", "unlabeled_exposure"])
def test_ssl_trainer_end_to_end_both_zero_day_protocols(tmp_path: Path, protocol: str) -> None:
    pretrain_bundle, val_bundle, schema = _prepare_protocol_bundles(tmp_path, protocol)
    registry = ExperimentRegistry(base_dir=tmp_path / "experiments")
    ckpt_mgr = CheckpointManager(base_dir=tmp_path / "checkpoints")

    exp_cfg = ExperimentConfig(
        experiment_name=f"ssl_{protocol}",
        seed=42,
        dataset_id=1,
        graph_id=1,
        zero_day_protocol=protocol,
        split_seed=7,
        withheld_attack_classes=["ZeroDayAttack"],
        augmentation=AugmentationConfig(edge_dropout_p=0.1, edge_feature_mask_p=0.1, node_feature_mask_p=0.1),
    )
    model_cfg = GraphTransformerConfig(
        node_dim=schema.node_dim,
        edge_dim=schema.edge_dim,
        hidden_dim=64,
        edge_hidden_dim=64,
        embedding_dim=64,
        proj_dim=64,
        num_layers=2,
        heads=4,
        dropout=0.1,
    )
    train_cfg = SSLTrainingConfig(epochs=3, early_stopping_patience=5)

    trainer = SelfSupervisedTrainer(
        experiment_config=exp_cfg,
        model_config=model_cfg,
        training_config=train_cfg,
        feature_schema=schema,
        registry=registry,
        checkpoint_manager=ckpt_mgr,
    )
    result = trainer.fit(pretrain_bundle, val_bundle=val_bundle)

    assert result.completed_epochs == 3
    assert result.global_step == 3
    assert result.best_metric is not None
    assert result.best_checkpoint_path is not None and result.best_checkpoint_path.exists()
    assert result.last_checkpoint_path is not None and result.last_checkpoint_path.exists()

    summary = registry.load_summary(result.experiment_id)
    assert summary["status"] == "completed"
    assert len(registry.read_metrics(result.experiment_id)) == 3

def test_ssl_trainer_determinism_and_checkpoint_resume(tmp_path: Path) -> None:
    pretrain_bundle, val_bundle, schema = _prepare_protocol_bundles(tmp_path, "strict_unseen")

    exp_cfg = ExperimentConfig(
        experiment_name="ssl_resume",
        seed=123,
        dataset_id=1,
        graph_id=1,
        zero_day_protocol="strict_unseen",
        split_seed=7,
        withheld_attack_classes=["ZeroDayAttack"],
        augmentation=AugmentationConfig(edge_dropout_p=0.1, edge_feature_mask_p=0.1, node_feature_mask_p=0.1),
    )
    model_cfg = GraphTransformerConfig(node_dim=schema.node_dim, edge_dim=schema.edge_dim)

    reg_full = ExperimentRegistry(base_dir=tmp_path / "exp_full")
    ckpt_full = CheckpointManager(base_dir=tmp_path / "ckpt_full")
    trainer_full = SelfSupervisedTrainer(
        experiment_config=exp_cfg,
        model_config=model_cfg,
        training_config=SSLTrainingConfig(epochs=4, early_stopping_patience=10),
        feature_schema=schema,
        registry=reg_full,
        checkpoint_manager=ckpt_full,
    )
    res_full = trainer_full.fit(pretrain_bundle, val_bundle=val_bundle, experiment_id="run_full")

    reg_res = ExperimentRegistry(base_dir=tmp_path / "exp_res")
    ckpt_res = CheckpointManager(base_dir=tmp_path / "ckpt_res")
    trainer_part1 = SelfSupervisedTrainer(
        experiment_config=exp_cfg,
        model_config=model_cfg,
        training_config=SSLTrainingConfig(epochs=2, early_stopping_patience=10),
        feature_schema=schema,
        registry=reg_res,
        checkpoint_manager=ckpt_res,
    )
    trainer_part1.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(trainer_part1.optimizer, T_max=4)
    res_p1 = trainer_part1.fit(pretrain_bundle, val_bundle=val_bundle, experiment_id="run_resume")
    assert res_p1.completed_epochs == 2

    trainer_part2 = SelfSupervisedTrainer(
        experiment_config=exp_cfg,
        model_config=model_cfg,
        training_config=SSLTrainingConfig(epochs=4, early_stopping_patience=10),
        feature_schema=schema,
        registry=reg_res,
        checkpoint_manager=ckpt_res,
    )
    res_p2 = trainer_part2.fit(
        pretrain_bundle,
        val_bundle=val_bundle,
        experiment_id="run_resume",
        resume_from_filename="last.pt",
    )

    assert res_p2.completed_epochs == 2
    assert res_p2.global_step == res_full.global_step == 4
    for h_full, h_res in zip(res_full.history[2:], res_p2.history, strict=True):
        assert h_full["train_loss"] == pytest.approx(h_res["train_loss"], rel=1e-5, abs=1e-5)
        assert h_full["val_loss"] == pytest.approx(h_res["val_loss"], rel=1e-5, abs=1e-5)

def test_ssl_trainer_skips_insufficient_anchor_batches_without_updating(tmp_path: Path) -> None:
    pretrain_bundle, _, schema = _prepare_protocol_bundles(tmp_path, "strict_unseen")
    one_edge_data = pretrain_bundle.data.clone()
    one_edge_data.edge_index = one_edge_data.edge_index[:, :1]
    one_edge_data.edge_attr = one_edge_data.edge_attr[:1, :]
    one_edge_bundle = PyGGraphBundle(
        data=one_edge_data,
        node_feature_names=pretrain_bundle.node_feature_names,
        edge_feature_names=pretrain_bundle.edge_feature_names,
        continuous_edge_feature_indices=pretrain_bundle.continuous_edge_feature_indices,
        node_traceability=pretrain_bundle.node_traceability,
        edge_traceability=pretrain_bundle.edge_traceability.iloc[:1].copy(),
        metadata=pretrain_bundle.metadata,
    )

    trainer = SelfSupervisedTrainer(
        experiment_config=ExperimentConfig(
            experiment_name="skip_one_edge",
            seed=42,
            dataset_id=1,
            graph_id=1,
            zero_day_protocol="strict_unseen",
            augmentation=AugmentationConfig(edge_dropout_p=0.0),
        ),
        model_config=GraphTransformerConfig(node_dim=schema.node_dim, edge_dim=schema.edge_dim),
        training_config=SSLTrainingConfig(epochs=2),
        feature_schema=schema,
        registry=ExperimentRegistry(base_dir=tmp_path / "exp_skip"),
        checkpoint_manager=CheckpointManager(base_dir=tmp_path / "ckpt_skip"),
    )
    initial_weights = {k: v.clone() for k, v in trainer.encoder.state_dict().items()}
    result = trainer.fit(one_edge_bundle)

    assert result.global_step == 0
    assert all(entry["train_skipped"] is True for entry in result.history)
    assert all(entry["train_skip_reason"] == "SINGLE_ANCHOR_NO_NEGATIVES" for entry in result.history)
    for k, v in trainer.encoder.state_dict().items():
        assert torch.equal(v, initial_weights[k])

def test_ssl_trainer_without_val_bundle_completes_all_epochs_and_no_val_loss(tmp_path: Path) -> None:
    pretrain_bundle, _, schema = _prepare_protocol_bundles(tmp_path, "strict_unseen")
    registry = ExperimentRegistry(base_dir=tmp_path / "exp_no_val")
    ckpt_mgr = CheckpointManager(base_dir=tmp_path / "ckpt_no_val")

    trainer = SelfSupervisedTrainer(
        experiment_config=ExperimentConfig(
            experiment_name="no_val_bundle",
            seed=42,
            dataset_id=1,
            graph_id=1,
            zero_day_protocol="strict_unseen",
            augmentation=AugmentationConfig(edge_dropout_p=0.1),
        ),
        model_config=GraphTransformerConfig(node_dim=schema.node_dim, edge_dim=schema.edge_dim),
        training_config=SSLTrainingConfig(epochs=4, early_stopping_patience=1),
        feature_schema=schema,
        registry=registry,
        checkpoint_manager=ckpt_mgr,
    )
    result = trainer.fit(pretrain_bundle, val_bundle=None)

    assert result.completed_epochs == 4
    assert result.global_step == 4
    assert result.stopped_early is False
    assert result.best_metric is None
    assert result.best_checkpoint_path is None
    assert result.last_checkpoint_path is not None and result.last_checkpoint_path.exists()

    for entry in result.history:
        assert entry["train_loss"] is not None
        assert "val_loss" not in entry

    logged = registry.read_metrics(result.experiment_id)
    assert len(logged) == 4
    assert all("val_loss" not in record["metrics"] for record in logged)

def test_ssl_trainer_with_val_bundle_triggers_early_stopping(tmp_path: Path) -> None:
    pretrain_bundle, val_bundle, schema = _prepare_protocol_bundles(tmp_path, "strict_unseen")
    registry = ExperimentRegistry(base_dir=tmp_path / "exp_early_stop")
    ckpt_mgr = CheckpointManager(base_dir=tmp_path / "ckpt_early_stop")

    trainer = SelfSupervisedTrainer(
        experiment_config=ExperimentConfig(
            experiment_name="early_stop_val",
            seed=42,
            dataset_id=1,
            graph_id=1,
            zero_day_protocol="strict_unseen",
            augmentation=AugmentationConfig(edge_dropout_p=0.1),
        ),
        model_config=GraphTransformerConfig(node_dim=schema.node_dim, edge_dim=schema.edge_dim),
        training_config=SSLTrainingConfig(
            epochs=6,
            early_stopping_patience=1,
            early_stopping_min_delta=10.0,
        ),
        feature_schema=schema,
        registry=registry,
        checkpoint_manager=ckpt_mgr,
    )
    result = trainer.fit(pretrain_bundle, val_bundle=val_bundle)

    assert result.stopped_early is True
    assert result.completed_epochs == 2
    assert result.best_metric is not None
    assert result.best_checkpoint_path is not None and result.best_checkpoint_path.exists()
    assert result.last_checkpoint_path is not None and result.last_checkpoint_path.exists()
