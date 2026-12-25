
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from app.core.exceptions import AppException
from app.ml.embedding_extractor import ExtractedEmbeddings, extract_partition_embeddings
from app.ml.evaluator import (
    EvaluationConfig,
    compute_classification_metrics,
    compute_unknown_detection_metrics,
    evaluate_cross_dataset_comparison,
    evaluate_stage_a_discovery,
    record_evaluation_to_registry,
    run_repeated_stage_b_episodes,
)
from app.ml.experiment_registry import ExperimentConfig, ExperimentRegistry
from app.ml.few_shot_episodes import NormalLabelConfig
from app.ml.graph_dataset import (
    fit_graph_preprocessor,
    load_edge_labels,
    load_graph_artifacts,
    prepare_cross_dataset_pair,
)
from app.ml.graph_transformer import GraphTransformerConfig, GraphTransformerEncoder
from app.ml.prototype_classifier import build_known_prototype_bank
from app.ml.pyg_adapter import prepare_pyg_bundle
from app.ml.splits import (
    build_two_stage_protocol_graph_views,
    generate_two_stage_zero_day_splits,
)
from app.ml.zero_day_detector import calibrate_rejection_threshold
from app.services.graph_builder import EDGES_ARROW_SCHEMA, NODES_ARROW_SCHEMA
from app.services.preprocessing_service import NUMERIC_FEATURE_COLUMNS


def _write_two_stage_graph(tmp_path: Path, *, name: str = "graph") -> tuple[Path, Path]:
    graph_dir = tmp_path / name
    graph_dir.mkdir(parents=True, exist_ok=True)
    labels_path = tmp_path / f"{name}_labels.parquet"

    ips = ["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.4", "10.0.0.5"]
    specs: list[tuple[int, int, str, str, int]] = []
    for i in range(15):
        specs.append((i % 5, (i + 1) % 5, "TCP", "Benign", 100 + i))
    for i in range(15):
        specs.append(((i + 1) % 5, (i + 3) % 5, "TCP", "KnownAttack", 500 + i))
    for i in range(12):
        specs.append(((i + 2) % 5, (i + 4) % 5, "UDP", "ZeroDayA", 900 + i))
    for i in range(2):
        specs.append((0, 4, "UDP", "ZeroDayRare", 1200 + i))

    n = len(ips)
    out_c, in_c = [0] * n, [0] * n
    out_b, in_b = [0] * n, [0] * n
    out_p, in_p = [0] * n, [0] * n
    dst_p: list[set[int]] = [set() for _ in range(n)]
    src_p: list[set[int]] = [set() for _ in range(n)]
    edge_rows: list[dict] = []
    label_rows: list[dict] = []

    for eid, (src, dst, proto, lbl, fwd_b) in enumerate(specs):
        bwd_b = fwd_b // 2
        sport = 15000 + eid
        dport = 443 if proto == "TCP" else 53
        out_c[src] += 1
        in_c[dst] += 1
        out_b[src] += fwd_b
        in_b[dst] += bwd_b
        out_p[src] += 3
        in_p[dst] += 2
        dst_p[src].add(dport)
        src_p[dst].add(sport)

        row = {
            "edge_id": eid,
            "flow_id": 1000 + eid,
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
        label_rows.append({"flow_id": 1000 + eid, "source_row_index": eid, "label": lbl})

    node_rows = [
        {
            "node_id": nid,
            "ip": ips[nid],
            "out_flow_count": out_c[nid],
            "in_flow_count": in_c[nid],
            "out_bytes_total": out_b[nid],
            "in_bytes_total": in_b[nid],
            "out_packets_total": out_p[nid],
            "in_packets_total": in_p[nid],
            "unique_dst_ports": len(dst_p[nid]),
            "unique_src_ports": len(src_p[nid]),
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

def test_metrics_calculation_and_undefined_edge_cases() -> None:
    y_true = ["Benign", "Benign", "DoS", "DoS"]
    y_pred = ["Benign", "DoS", "DoS", "DoS"]
    cls_m = compute_classification_metrics(y_true, y_pred)

    assert cls_m.accuracy == pytest.approx(0.75)
    assert cls_m.balanced_accuracy == pytest.approx(0.75)
    assert cls_m.per_class["Benign"]["precision"] == pytest.approx(1.0)
    assert cls_m.per_class["Benign"]["recall"] == pytest.approx(0.5)
    assert cls_m.per_class["DoS"]["precision"] == pytest.approx(2.0 / 3.0)
    assert cls_m.per_class["DoS"]["recall"] == pytest.approx(1.0)
    assert cls_m.confusion_matrix == [[1, 1], [0, 2]]

    cls_undef = compute_classification_metrics(["Benign", "DoS"], ["Benign", "Benign"])
    assert cls_undef.per_class["DoS"]["precision"] is None
    assert "per_class.DoS.precision" in cls_undef.undefined_reasons

    unk_m = compute_unknown_detection_metrics(
        y_is_unknown=[False, False, True, True],
        pred_is_unknown=[False, True, True, True],
        unknown_scores=[0.1, 0.4, 0.8, 0.9],
        y_is_benign=[True, False, False, False],
    )
    assert unk_m.auroc == pytest.approx(1.0)
    assert unk_m.auprc == pytest.approx(1.0)
    assert unk_m.zero_day_recall == pytest.approx(1.0)
    assert unk_m.zero_day_precision == pytest.approx(2.0 / 3.0)
    assert unk_m.known_traffic_fpr == pytest.approx(0.5)
    assert unk_m.benign_flagged_as_unknown_rate == pytest.approx(0.0)

    all_known = compute_unknown_detection_metrics(
        y_is_unknown=[False, False],
        pred_is_unknown=[False, False],
        unknown_scores=[0.1, 0.2],
    )
    assert all_known.auroc is None
    assert all_known.auprc is None
    assert all_known.zero_day_recall is None
    assert all_known.zero_day_precision is None
    assert "auroc" in all_known.undefined_reasons

    with pytest.raises(AppException) as exc_empty:
        compute_classification_metrics([], [])
    assert exc_empty.value.error_code == "EMPTY_EVALUATION_QUERIES"

@pytest.mark.parametrize("protocol", ["strict_unseen", "unlabeled_exposure"])
def test_two_stage_isolation_end_to_end_and_protocol_semantics(
    tmp_path: Path,
    protocol: str,
) -> None:
    graph_dir, labels_path = _write_two_stage_graph(tmp_path)
    artifacts = load_graph_artifacts(graph_dir)
    edge_labels = load_edge_labels(labels_path, artifacts.edge_traceability)

    split = generate_two_stage_zero_day_splits(
        edge_labels,
        withheld_classes=("ZeroDayA", "ZeroDayRare"),
        protocol=protocol,
        min_k_shot=2,
        support_per_class=4,
        seed=42,
    )

    partition_sets = [
        set(split.train_flow_ids.tolist()),
        set(split.val_flow_ids.tolist()),
        set(split.known_test_flow_ids.tolist()),
        set(split.zero_day_eval_flow_ids.tolist()),
        set(split.novel_adaptation_pool_flow_ids.tolist()),
        set(split.novel_query_flow_ids.tolist()),
    ]
    for i in range(len(partition_sets)):
        for j in range(i + 1, len(partition_sets)):
            assert partition_sets[i].isdisjoint(partition_sets[j])

    assert len(split.skipped_stage_b_classes) == 1
    assert split.skipped_stage_b_classes[0].class_name == "ZeroDayRare"

    all_withheld_fids = (
        set(split.zero_day_eval_flow_ids.tolist())
        | set(split.novel_adaptation_pool_flow_ids.tolist())
        | set(split.novel_query_flow_ids.tolist())
    )
    if protocol == "strict_unseen":
        assert set(split.pretrain_flow_ids.tolist()).isdisjoint(all_withheld_fids)
    else:
        assert all_withheld_fids.issubset(set(split.pretrain_flow_ids.tolist()))

    views = build_two_stage_protocol_graph_views(artifacts, split)
    assert views.train_view is not None
    assert views.val_view is not None
    assert views.known_test_view is not None
    assert views.zero_day_eval_view is not None
    assert views.novel_adaptation_pool_view is not None
    assert views.novel_query_view is not None

    preprocessor = fit_graph_preprocessor(views.train_view)
    torch.manual_seed(42)
    encoder = GraphTransformerEncoder(
        GraphTransformerConfig(
            node_dim=len(preprocessor.node_feature_names),
            edge_dim=len(preprocessor.edge_feature_names),
        )
    )
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    init_weights = {k: v.clone() for k, v in encoder.state_dict().items()}

    train_embs = extract_partition_embeddings(partition_view=views.train_view, preprocessor=preprocessor, encoder=encoder)
    val_embs = extract_partition_embeddings(partition_view=views.val_view, preprocessor=preprocessor, encoder=encoder)
    known_test_embs = extract_partition_embeddings(partition_view=views.known_test_view, preprocessor=preprocessor, encoder=encoder)
    zd_eval_embs = extract_partition_embeddings(partition_view=views.zero_day_eval_view, preprocessor=preprocessor, encoder=encoder)
    adapt_pool_embs = extract_partition_embeddings(partition_view=views.novel_adaptation_pool_view, preprocessor=preprocessor, encoder=encoder)
    novel_q_embs = extract_partition_embeddings(partition_view=views.novel_query_view, preprocessor=preprocessor, encoder=encoder)

    sup_idx = [int(np.where(train_embs.flow_ids == fid)[0][0]) for fid in split.support_flow_ids.tolist()]
    known_support_embs = ExtractedEmbeddings(
        embeddings=train_embs.embeddings[sup_idx],
        flow_ids=train_embs.flow_ids[sup_idx],
        edge_traceability=train_embs.edge_traceability.iloc[sup_idx].reset_index(drop=True),
        metadata={},
    )

    eval_cfg = EvaluationConfig(
        normal_labels=NormalLabelConfig(normal_labels=("Benign",)),
        target_false_rejection_rate=0.05,
        k_shots=(1, 2),
        seeds=(11, 22),
    )

    stage_a_res = evaluate_stage_a_discovery(
        protocol=split.protocol,
        known_support_embeddings=known_support_embs,
        val_embeddings=val_embs,
        known_test_embeddings=known_test_embs,
        zero_day_eval_embeddings=zd_eval_embs,
        edge_labels=edge_labels,
        config=eval_cfg,
        withheld_classes=split.withheld_classes,
    )
    assert stage_a_res.stage == "stage_a_discovery"
    assert stage_a_res.unknown_detection.num_unknown_queries == len(split.zero_day_eval_flow_ids)

    known_bank = build_known_prototype_bank(
        known_support_embs,
        [edge_labels.raw_labels[int(np.where(edge_labels.flow_ids == fid)[0][0])] for fid in known_support_embs.flow_ids.tolist()],
        withheld_classes=split.withheld_classes,
    )
    rep_a = run_repeated_stage_b_episodes(
        split_result=split,
        known_bank=known_bank,
        threshold=stage_a_res.calibration.threshold,
        novel_adaptation_embeddings=adapt_pool_embs,
        known_query_embeddings=known_test_embs,
        novel_query_embeddings=novel_q_embs,
        edge_labels=edge_labels,
        config=eval_cfg,
    )
    rep_b = run_repeated_stage_b_episodes(
        split_result=split,
        known_bank=known_bank,
        threshold=stage_a_res.calibration.threshold,
        novel_adaptation_embeddings=adapt_pool_embs,
        known_query_embeddings=known_test_embs,
        novel_query_embeddings=novel_q_embs,
        edge_labels=edge_labels,
        config=eval_cfg,
    )
    assert rep_a.status == "COMPLETED"
    assert rep_a.num_episodes_succeeded == 4
    assert rep_a.aggregated_metrics == rep_b.aggregated_metrics

    registry = ExperimentRegistry(base_dir=tmp_path / "experiments")
    exp_id = registry.create_experiment(
        ExperimentConfig(
            experiment_name=f"eval_{protocol}",
            seed=42,
            dataset_id=1,
            graph_id=1,
            zero_day_protocol=protocol,
            withheld_attack_classes=list(split.withheld_classes),
        )
    )
    report_path = record_evaluation_to_registry(
        registry,
        exp_id,
        stage_a_res,
        stage_name="stage_a",
        scalar_metrics={"balanced_accuracy": stage_a_res.known_classification.balanced_accuracy or 0.0},
    )
    assert report_path.exists()
    loaded_json = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded_json["protocol"] == protocol
    assert math.isfinite(loaded_json["calibration"]["threshold"])
    assert len(registry.read_metrics(exp_id)) == 1

    for k, v in encoder.state_dict().items():
        assert torch.equal(v, init_weights[k])

def test_cross_dataset_paired_comparison_identical_queries_and_no_refit(tmp_path: Path) -> None:
    src_dir, src_labels_path = _write_two_stage_graph(tmp_path, name="source")
    tgt_dir, tgt_labels_path = _write_two_stage_graph(tmp_path, name="target")

    tgt_df = pd.read_parquet(tgt_labels_path)
    tgt_df.loc[tgt_df["label"] == "ZeroDayA", "label"] = "TargetZeroDay"
    tgt_df.to_parquet(tgt_labels_path, index=False)

    src_prepared, tgt_prepared, preprocessor = prepare_cross_dataset_pair(src_dir, tgt_dir)
    src_labels = load_edge_labels(src_labels_path, src_prepared.edge_traceability)
    tgt_labels = load_edge_labels(tgt_labels_path, tgt_prepared.edge_traceability)

    torch.manual_seed(7)
    encoder = GraphTransformerEncoder(
        GraphTransformerConfig(
            node_dim=len(preprocessor.node_feature_names),
            edge_dim=len(preprocessor.edge_feature_names),
        )
    )
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    from app.ml.embedding_extractor import extract_edge_embeddings

    src_embs = extract_edge_embeddings(encoder, prepare_pyg_bundle(src_prepared))
    tgt_embs = extract_edge_embeddings(encoder, prepare_pyg_bundle(tgt_prepared))

    src_known_mask = [lbl in {"Benign", "KnownAttack"} for lbl in src_labels.raw_labels]
    src_known_indices = [i for i, ok in enumerate(src_known_mask) if ok]
    src_known_embs = ExtractedEmbeddings(
        embeddings=src_embs.embeddings[src_known_indices[:10]],
        flow_ids=src_embs.flow_ids[src_known_indices[:10]],
        edge_traceability=src_embs.edge_traceability.iloc[src_known_indices[:10]].reset_index(drop=True),
        metadata={},
    )
    src_known_labels = [str(src_labels.raw_labels[i]) for i in src_known_indices[:10]]
    src_bank = build_known_prototype_bank(src_known_embs, src_known_labels)
    cal = calibrate_rejection_threshold(src_bank, src_embs.embeddings[src_known_indices[10:20]])

    paired = evaluate_cross_dataset_comparison(
        source_dataset_id=1,
        target_dataset_id=2,
        source_known_bank=src_bank,
        source_threshold=cal.threshold,
        target_embeddings=tgt_embs,
        target_labels=tgt_labels,
        normal_label_config=NormalLabelConfig(normal_labels=("Benign",)),
        k_shot=2,
        seed=42,
    )

    assert paired.zero_shot.mode == "cross_dataset_zero_shot"
    assert paired.few_shot.mode == "cross_dataset_few_shot"
    assert paired.zero_shot.target_query_flow_ids == paired.few_shot.target_query_flow_ids
    assert paired.target_query_flow_ids == paired.zero_shot.target_query_flow_ids
    assert set(paired.few_shot.target_support_flow_ids).isdisjoint(set(paired.target_query_flow_ids))
    assert paired.few_shot.target_known_classification is not None
    assert paired.few_shot.target_novel_classification is not None

def test_repeated_episodes_zero_successful_episodes(tmp_path: Path) -> None:
    graph_dir, labels_path = _write_two_stage_graph(tmp_path)
    artifacts = load_graph_artifacts(graph_dir)
    edge_labels = load_edge_labels(labels_path, artifacts.edge_traceability)

    split = generate_two_stage_zero_day_splits(
        edge_labels,
        withheld_classes=("ZeroDayRare",),
        protocol="strict_unseen",
        min_k_shot=1,
        seed=42,
    )
    views = build_two_stage_protocol_graph_views(artifacts, split)
    assert views.train_view is not None and views.known_test_view is not None
    preprocessor = fit_graph_preprocessor(views.train_view)
    encoder = GraphTransformerEncoder(
        GraphTransformerConfig(
            node_dim=len(preprocessor.node_feature_names),
            edge_dim=len(preprocessor.edge_feature_names),
        )
    )
    encoder.eval()
    train_embs = extract_partition_embeddings(partition_view=views.train_view, preprocessor=preprocessor, encoder=encoder)
    known_test_embs = extract_partition_embeddings(partition_view=views.known_test_view, preprocessor=preprocessor, encoder=encoder)
    known_bank = build_known_prototype_bank(
        train_embs.embeddings[:4],
        [str(edge_labels.raw_labels[int(np.where(edge_labels.flow_ids == fid)[0][0])]) for fid in train_embs.flow_ids[:4].tolist()],
    )
    empty_adapt = ExtractedEmbeddings(
        embeddings=torch.empty((0, 64)),
        flow_ids=np.empty((0,), dtype=np.int64),
        edge_traceability=pd.DataFrame({"flow_id": []}),
        metadata={},
    )

    summary = run_repeated_stage_b_episodes(
        split_result=split,
        known_bank=known_bank,
        threshold=0.5,
        novel_adaptation_embeddings=empty_adapt,
        known_query_embeddings=known_test_embs,
        novel_query_embeddings=empty_adapt,
        edge_labels=edge_labels,
        config=EvaluationConfig(
            normal_labels=NormalLabelConfig(normal_labels=("Benign",)),
            k_shots=(1, 5),
            seeds=(1, 2),
        ),
    )
    assert summary.status == "NO_SUCCESSFUL_EPISODES"
    assert summary.num_episodes_succeeded == 0
    assert summary.num_episodes_skipped == 4
    assert summary.aggregated_metrics == {}
