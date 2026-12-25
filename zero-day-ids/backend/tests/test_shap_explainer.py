
from __future__ import annotations

import copy
import time
import tracemalloc
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from app.core.exceptions import AppException
from app.ml import graph_dataset as graph_dataset_mod
from app.ml.continual_contracts import ClassAdaptationRequest, ReviewedSupportExample
from app.ml.embedding_extractor import extract_partition_embeddings
from app.ml.few_shot_episodes import NormalLabelConfig
from app.ml.graph_dataset import (
    LoadedGraphArtifacts,
    fit_graph_preprocessor,
    transform_graph_features,
)
from app.ml.graph_transformer import GraphTransformerConfig, GraphTransformerEncoder
from app.ml.incremental_adapter import (
    add_confirmed_attack_class,
    initialize_class_registry,
)
from app.ml.prototype_classifier import (
    build_known_prototype_bank,
    classify_with_prototypes,
)
from app.ml.shap_explainer import (
    NUM_EXPLAINED_GROUPS,
    LocalShapConfig,
    _encode_target_coalition_vector,
    _make_batched_subgraph_predictor,
    build_shap_background,
    explain_flow_prediction,
    extract_complete_l_hop_subgraph,
    validate_subgraph_parity,
)
from app.services.graph_builder import TrafficGraphBuilder


def _build_artifacts_from_records(records: list[dict[str, Any]]) -> LoadedGraphArtifacts:
    built = TrafficGraphBuilder().build_from_records(records)
    nodes_df = (
        pd.DataFrame(built.node_records)
        .sort_values("node_id", kind="mergesort")
        .reset_index(drop=True)
    )
    edges_df = pd.DataFrame(built.edge_records).reset_index(drop=True)
    edge_index = np.vstack(
        [
            edges_df["src_node_id"].astype(np.int64).to_numpy(),
            edges_df["dst_node_id"].astype(np.int64).to_numpy(),
        ]
    ).astype(np.int64)
    return LoadedGraphArtifacts(
        nodes_df=nodes_df,
        edges_df=edges_df,
        metadata={
            "node_count": len(nodes_df),
            "edge_count": len(edges_df),
            "self_loop_count": built.self_loop_count,
        },
        edge_index=edge_index,
        node_traceability=nodes_df[["node_id", "ip"]].copy(),
        edge_traceability=edges_df[
            ["edge_id", "flow_id", "source_row_index", "src_node_id", "dst_node_id"]
        ].copy(),
    )

def _flow_record(
    *,
    flow_id: int,
    src_ip: str,
    dst_ip: str,
    protocol: str = "TCP",
    src_port: int = 41000,
    dst_port: int = 80,
    duration: float = 0.5,
    fwd_pkts: int = 4,
    bwd_pkts: int = 4,
    fwd_bytes: int = 400,
    bwd_bytes: int = 400,
    pkt_mean: float = 100.0,
    iat_mean: float = 0.05,
    syn_count: int = 0,
    ack_count: int = 1,
    rst_count: int = 0,
) -> dict[str, Any]:
    return {
        "flow_id": flow_id,
        "source_row_index": flow_id,
        "src_ip": src_ip,
        "dst_ip": dst_ip,
        "src_port": src_port,
        "dst_port": dst_port,
        "protocol": protocol,
        "flow_start_ts": float(1_700_000_000 + flow_id),
        "flow_end_ts": float(1_700_000_000 + flow_id) + duration,
        "flow_duration_sec": duration,
        "fwd_packets": fwd_pkts,
        "bwd_packets": bwd_pkts,
        "fwd_bytes": fwd_bytes,
        "bwd_bytes": bwd_bytes,
        "total_packets": fwd_pkts + bwd_pkts,
        "total_bytes": fwd_bytes + bwd_bytes,
        "pkt_len_min": max(20.0, pkt_mean * 0.5),
        "pkt_len_max": pkt_mean * 1.5,
        "pkt_len_mean": pkt_mean,
        "pkt_len_std": max(1.0, pkt_mean * 0.15),
        "iat_min": max(0.0001, iat_mean * 0.2),
        "iat_max": iat_mean * 2.0,
        "iat_mean": iat_mean,
        "iat_std": max(0.0001, iat_mean * 0.25),
        "syn_count": syn_count,
        "ack_count": ack_count,
        "fin_count": 1,
        "rst_count": rst_count,
        "psh_count": 1,
        "urg_count": 0,
    }

def _make_encoder(preprocessor: Any, *, seed: int = 7) -> GraphTransformerEncoder:
    torch.manual_seed(seed)
    cfg = GraphTransformerConfig(
        node_dim=len(preprocessor.node_feature_names),
        edge_dim=len(preprocessor.edge_feature_names),
        hidden_dim=64,
        edge_hidden_dim=64,
        embedding_dim=64,
        proj_dim=64,
        num_layers=2,
        heads=4,
        dropout=0.0,
        attn_dropout=0.0,
    )
    enc = GraphTransformerEncoder(cfg)
    enc.eval()
    for param in enc.parameters():
        param.requires_grad_(False)
    return enc

def _build_synthetic_soc_bundle():
    records: list[dict[str, Any]] = []
    fid = 1
    for k in range(10):
        records.append(
            _flow_record(
                flow_id=fid,
                src_ip=f"192.168.1.{(k % 3) + 1}",
                dst_ip=f"172.16.0.{(k % 2) + 1}",
                protocol="UDP" if k % 3 == 0 else "TCP",
                src_port=45000 + k,
                dst_port=53 if k % 3 == 0 else 80,
                duration=0.4 + k * 0.02,
                fwd_pkts=4,
                bwd_pkts=4,
                fwd_bytes=420,
                bwd_bytes=460,
                pkt_mean=110.0,
                iat_mean=0.08,
                syn_count=0,
                ack_count=3,
            )
        )
        fid += 1

    for k in range(8):
        records.append(
            _flow_record(
                flow_id=fid,
                src_ip="10.20.0.10",
                dst_ip="10.20.99.50",
                protocol="TCP",
                src_port=50000 + k,
                dst_port=20 + k,
                duration=0.015,
                fwd_pkts=20,
                bwd_pkts=1,
                fwd_bytes=1200,
                bwd_bytes=40,
                pkt_mean=60.0,
                iat_mean=0.0008,
                syn_count=20,
                ack_count=0,
                rst_count=1,
            )
        )
        fid += 1

    for k in range(6):
        records.append(
            _flow_record(
                flow_id=fid,
                src_ip=f"10.88.0.{(k % 2) + 1}",
                dst_ip="203.0.113.77",
                protocol="TCP",
                src_port=52000 + k,
                dst_port=8443,
                duration=12.0 + k * 0.3,
                fwd_pkts=80,
                bwd_pkts=75,
                fwd_bytes=48000,
                bwd_bytes=42000,
                pkt_mean=580.0,
                iat_mean=0.075,
                syn_count=1,
                ack_count=150,
            )
        )
        fid += 1

    records.append(
        _flow_record(
            flow_id=fid,
            src_ip="127.0.0.1",
            dst_ip="127.0.0.1",
            protocol="TCP",
            src_port=60001,
            dst_port=60001,
            duration=0.25,
            fwd_pkts=3,
            bwd_pkts=3,
            fwd_bytes=300,
            bwd_bytes=300,
            pkt_mean=100.0,
            iat_mean=0.04,
            syn_count=1,
            ack_count=4,
        )
    )
    self_loop_fid = fid
    fid += 1

    records.append(
        _flow_record(
            flow_id=fid,
            src_ip="198.51.100.99",
            dst_ip="172.16.0.99",
            protocol="ICMP_EXOTIC",
            src_port=0,
            dst_port=0,
            duration=120.0,
            fwd_pkts=950,
            bwd_pkts=0,
            fwd_bytes=1_400_000,
            bwd_bytes=0,
            pkt_mean=1470.0,
            iat_mean=0.12,
            syn_count=0,
            ack_count=0,
        )
    )
    unknown_fid = fid

    artifacts = _build_artifacts_from_records(records)
    preprocessor = fit_graph_preprocessor(
        artifacts,
        train_edge_indices=list(range(18)),
        scaler_type="standard",
    )
    encoder = _make_encoder(preprocessor, seed=19)
    extracted = extract_partition_embeddings(
        partition_view=artifacts,
        preprocessor=preprocessor,
        encoder=encoder,
        device="cpu",
    )

    known_support_emb = extracted.embeddings[:18]
    known_support_labels = (["BENIGN"] * 10) + (["PortScan"] * 8)
    known_bank = build_known_prototype_bank(
        known_support_emb,
        known_support_labels,
        withheld_classes=("Infiltration",),
    )

    sims_all = classify_with_prototypes(known_bank, extracted)
    min_known_sim = float(np.min(sims_all.max_similarities[:18]))
    unknown_sim = float(sims_all.max_similarities[-1])
    assert unknown_sim < min_known_sim, "Expected exotic OOD anomaly to have lowest prototype similarity"
    threshold = 0.5 * (min_known_sim + unknown_sim)

    registry = initialize_class_registry(known_bank)
    stage_b_res = add_confirmed_attack_class(
        existing_bank=known_bank,
        request=ClassAdaptationRequest(
            class_name="Infiltration",
            support_examples=tuple(
                ReviewedSupportExample(
                    flow_id=19 + i,
                    reviewed=True,
                    approved_by="security_lead",
                    approval_timestamp="2026-12-17T12:00:00Z",
                )
                for i in range(5)
            ),
            min_support_shots=5,
            reserved_query_flow_ids=(24,),
        ),
        class_registry=registry,
        support_embeddings=extracted,
        device="cpu",
    )

    return {
        "artifacts": artifacts,
        "preprocessor": preprocessor,
        "encoder": encoder,
        "known_bank": known_bank,
        "stage_b_bank": stage_b_res.updated_bank,
        "threshold": threshold,
        "normal_cfg": NormalLabelConfig(normal_labels=("BENIGN",)),
        "benign_fid": 1,
        "portscan_fid": 11,
        "novel_fid": 24,
        "self_loop_fid": self_loop_fid,
        "unknown_fid": unknown_fid,
    }

def test_complete_l_hop_union_subgraph_parity_and_omitted_hop_failure() -> None:
    records = [
        _flow_record(
            flow_id=101,
            src_ip="10.0.0.2",
            dst_ip="10.0.0.1",
            protocol="UDP",
            duration=45.0,
            fwd_pkts=600,
            bwd_pkts=300,
            fwd_bytes=250_000,
            bwd_bytes=120_000,
            pkt_mean=420.0,
            iat_mean=0.25,
            syn_count=35,
        ),
        _flow_record(
            flow_id=102,
            src_ip="10.0.0.1",
            dst_ip="10.0.0.3",
            protocol="TCP",
            duration=2.0,
            fwd_pkts=15,
            bwd_pkts=10,
            fwd_bytes=3000,
            bwd_bytes=2200,
        ),
        _flow_record(
            flow_id=103,
            src_ip="10.0.0.1",
            dst_ip="10.0.0.3",
            protocol="TCP",
            src_port=41099,
            dst_port=443,
            duration=3.5,
            fwd_pkts=22,
            bwd_pkts=18,
            fwd_bytes=5500,
            bwd_bytes=4800,
        ),
        _flow_record(
            flow_id=104,
            src_ip="10.0.0.3",
            dst_ip="10.0.0.3",
            protocol="TCP",
            duration=0.1,
        ),
        _flow_record(
            flow_id=105,
            src_ip="10.0.0.3",
            dst_ip="10.0.0.4",
            protocol="TCP",
            duration=0.6,
            fwd_pkts=6,
            bwd_pkts=5,
            fwd_bytes=700,
            bwd_bytes=600,
        ),
        _flow_record(
            flow_id=106,
            src_ip="10.9.9.1",
            dst_ip="10.9.9.2",
            protocol="UDP",
            duration=8.0,
            fwd_bytes=9000,
        ),
    ]
    artifacts = _build_artifacts_from_records(records)
    preprocessor = fit_graph_preprocessor(artifacts, scaler_type="standard")
    encoder = _make_encoder(preprocessor, seed=11)
    prepared = transform_graph_features(artifacts, preprocessor)
    extracted = extract_partition_embeddings(
        partition_view=artifacts,
        preprocessor=preprocessor,
        encoder=encoder,
        device="cpu",
    )

    target_edge_idx = 4
    target_emb_full = extracted.embeddings[target_edge_idx]
    bank = build_known_prototype_bank(
        extracted.embeddings[[0, 1, 2, 4, 5]],
        ["ATTACK_HIGH", "BENIGN", "BENIGN", "BENIGN", "ATTACK_HIGH"],
    )
    target_sim = float(classify_with_prototypes(bank, target_emb_full.reshape(1, -1)).max_similarities[0])
    threshold = target_sim - 0.05

    subgraph = extract_complete_l_hop_subgraph(
        full_prepared=prepared,
        target_edge_idx=target_edge_idx,
        target_flow_id=105,
        num_layers=encoder.config.num_layers,
        max_subgraph_edges=100,
        max_subgraph_nodes=100,
    )
    assert subgraph.edge_indices_full.tolist() == [0, 1, 2, 3, 4]
    assert subgraph.num_edges == 5
    assert subgraph.num_nodes == 4

    report = validate_subgraph_parity(
        full_target_embedding=target_emb_full,
        subgraph=subgraph,
        encoder=encoder,
        prototype_bank=bank,
        threshold=threshold,
        normal_label_config=NormalLabelConfig(normal_labels=("BENIGN",)),
        embedding_atol=1e-5,
        similarity_atol=1e-5,
    )
    assert report.passed is True
    assert report.embedding_max_abs_diff <= 1e-5
    assert report.similarity_max_abs_diff <= 1e-5
    assert report.full_category == report.sub_category == "BENIGN" or report.full_category == "NORMAL"
    assert report.full_category == "NORMAL"
    assert report.rejected_as_unknown is False

    incomplete_edges = np.array([1, 2, 3, 4], dtype=np.int64)
    incomplete_nodes = np.asarray(
        sorted(set(prepared.edge_index[:, incomplete_edges].ravel().tolist())),
        dtype=np.int64,
    )
    u_full = int(prepared.edge_index[0, target_edge_idx])
    v_full = int(prepared.edge_index[1, target_edge_idx])
    ablated_subgraph = type(subgraph)(
        target_edge_idx_full=target_edge_idx,
        target_edge_idx_local=int(np.searchsorted(incomplete_edges, target_edge_idx)),
        target_flow_id=105,
        src_node_full=u_full,
        dst_node_full=v_full,
        src_node_local=int(np.searchsorted(incomplete_nodes, u_full)),
        dst_node_local=int(np.searchsorted(incomplete_nodes, v_full)),
        is_self_loop=False,
        node_indices_full=incomplete_nodes,
        edge_indices_full=incomplete_edges,
        edge_index_local=np.vstack(
            [
                np.searchsorted(incomplete_nodes, prepared.edge_index[0, incomplete_edges]),
                np.searchsorted(incomplete_nodes, prepared.edge_index[1, incomplete_edges]),
            ]
        ).astype(np.int64),
        node_x_sub=np.ascontiguousarray(prepared.node_x[incomplete_nodes], dtype=np.float32),
        edge_attr_sub=np.ascontiguousarray(prepared.edge_attr[incomplete_edges], dtype=np.float32),
        num_layers=2,
        num_nodes=len(incomplete_nodes),
        num_edges=len(incomplete_edges),
    )

    with pytest.raises(AppException) as fid_err:
        validate_subgraph_parity(
            full_target_embedding=target_emb_full,
            subgraph=ablated_subgraph,
            encoder=encoder,
            prototype_bank=bank,
            threshold=threshold,
            normal_label_config=NormalLabelConfig(normal_labels=("BENIGN",)),
            embedding_atol=1e-4,
            similarity_atol=1e-4,
        )
    assert fid_err.value.error_code == "EXPLANATION_SUBGRAPH_FIDELITY_MISMATCH"
    assert fid_err.value.details["embedding_max_abs_diff"] > 1e-4

def test_parity_validation_rejects_similarity_category_and_threshold_drift() -> None:
    b = _build_synthetic_soc_bundle()
    prepared = transform_graph_features(b["artifacts"], b["preprocessor"])
    extracted = extract_partition_embeddings(
        partition_view=b["artifacts"],
        preprocessor=b["preprocessor"],
        encoder=b["encoder"],
        device="cpu",
    )
    target_idx = 0
    sub = extract_complete_l_hop_subgraph(
        full_prepared=prepared,
        target_edge_idx=target_idx,
        target_flow_id=1,
        num_layers=2,
    )

    perturbed_emb = extracted.embeddings[target_idx].clone()
    perturbed_emb[0] += 0.25

    with pytest.raises(AppException) as sim_err:
        validate_subgraph_parity(
            full_target_embedding=perturbed_emb,
            subgraph=sub,
            encoder=b["encoder"],
            prototype_bank=b["known_bank"],
            threshold=b["threshold"],
            normal_label_config=b["normal_cfg"],
            embedding_atol=10.0,
            similarity_atol=1e-5,
        )
    assert sim_err.value.error_code == "EXPLANATION_SUBGRAPH_FIDELITY_MISMATCH"

    with pytest.raises(AppException) as cat_err:
        validate_subgraph_parity(
            full_target_embedding=extracted.embeddings[target_idx],
            subgraph=sub,
            encoder=b["encoder"],
            prototype_bank=b["known_bank"],
            threshold=b["threshold"],
            normal_label_config=b["normal_cfg"],
            expected_category="UNKNOWN",
            expected_predicted_class=None,
        )
    assert cat_err.value.error_code == "EXPLANATION_SUBGRAPH_FIDELITY_MISMATCH"

def test_oversized_subgraph_fails_closed_without_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    b = _build_synthetic_soc_bundle()

    def _forbid_kernel(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("KernelExplainer must not be invoked when subgraph exceeds limits.")

    monkeypatch.setattr("app.ml.shap_explainer.shap.KernelExplainer", _forbid_kernel)

    with pytest.raises(AppException) as edge_cap_err:
        explain_flow_prediction(
            artifacts=b["artifacts"],
            target_flow_id=b["benign_fid"],
            preprocessor=b["preprocessor"],
            encoder=b["encoder"],
            prototype_bank=b["known_bank"],
            threshold=b["threshold"],
            normal_label_config=b["normal_cfg"],
            config=LocalShapConfig(max_subgraph_edges=2, max_subgraph_nodes=500),
        )
    assert edge_cap_err.value.status_code == 422
    assert edge_cap_err.value.error_code == "EXPLANATION_SUBGRAPH_TOO_LARGE"
    assert edge_cap_err.value.details["max_subgraph_edges"] == 2
    assert edge_cap_err.value.details["subgraph_edges"] > 2

    with pytest.raises(AppException) as node_cap_err:
        explain_flow_prediction(
            artifacts=b["artifacts"],
            target_flow_id=b["benign_fid"],
            preprocessor=b["preprocessor"],
            encoder=b["encoder"],
            prototype_bank=b["known_bank"],
            threshold=b["threshold"],
            normal_label_config=b["normal_cfg"],
            config=LocalShapConfig(max_subgraph_edges=500, max_subgraph_nodes=2),
        )
    assert node_cap_err.value.status_code == 422
    assert node_cap_err.value.error_code == "EXPLANATION_SUBGRAPH_TOO_LARGE"

def test_background_selection_synthetic_and_target_excluded_empirical(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b = _build_synthetic_soc_bundle()
    prepared = transform_graph_features(b["artifacts"], b["preprocessor"])

    def _forbid_label_read(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("labels.parquet must never be accessed during SHAP explanation or background prep.")

    monkeypatch.setattr(graph_dataset_mod, "load_edge_labels", _forbid_label_read)

    bg_synth = build_shap_background(
        background_mode="train_preprocessor_baseline",
        preprocessor=b["preprocessor"],
        target_flow_id=b["benign_fid"],
        is_self_loop=False,
        max_background_samples=16,
        seed=42,
    )
    assert bg_synth.is_synthetic_baseline is True
    assert "not an actual benign traffic capture" in bg_synth.description.lower()
    assert bg_synth.coalition_bg.shape[1] == NUM_EXPLAINED_GROUPS

    single_art = _build_artifacts_from_records([_flow_record(flow_id=1, src_ip="10.0.0.1", dst_ip="10.0.0.2")])
    single_prep = transform_graph_features(single_art, b["preprocessor"])
    with pytest.raises(AppException) as insuff_err:
        build_shap_background(
            background_mode="detection_run_reference",
            preprocessor=b["preprocessor"],
            target_flow_id=1,
            is_self_loop=False,
            max_background_samples=8,
            seed=42,
            run_prepared=single_prep,
        )
    assert insuff_err.value.status_code == 422
    assert insuff_err.value.error_code == "INSUFFICIENT_BACKGROUND_SAMPLES"

    two_art = _build_artifacts_from_records(
        [
            _flow_record(flow_id=1, src_ip="10.0.0.1", dst_ip="10.0.0.2", fwd_bytes=100),
            _flow_record(flow_id=2, src_ip="10.0.0.3", dst_ip="10.0.0.4", fwd_bytes=99999),
        ]
    )
    two_prep = transform_graph_features(two_art, b["preprocessor"])
    bg_two = build_shap_background(
        background_mode="detection_run_reference",
        preprocessor=b["preprocessor"],
        target_flow_id=1,
        is_self_loop=False,
        max_background_samples=8,
        seed=42,
        run_prepared=two_prep,
    )
    assert bg_two.is_synthetic_baseline is False
    assert bg_two.excluded_target_flow_id == 1
    assert bg_two.source_sample_count == 1
    assert np.allclose(bg_two.coalition_bg[0, 1:22], two_prep.edge_attr[1, len(b["preprocessor"].protocol_categories) :])

    bg_emp_a = build_shap_background(
        background_mode="detection_run_reference",
        preprocessor=b["preprocessor"],
        target_flow_id=b["portscan_fid"],
        is_self_loop=False,
        max_background_samples=8,
        seed=123,
        run_prepared=prepared,
    )
    bg_emp_b = build_shap_background(
        background_mode="detection_run_reference",
        preprocessor=b["preprocessor"],
        target_flow_id=b["portscan_fid"],
        is_self_loop=False,
        max_background_samples=8,
        seed=123,
        run_prepared=prepared,
    )
    assert np.array_equal(bg_emp_a.coalition_bg, bg_emp_b.coalition_bg)

def test_protocol_grouping_self_loop_immutability_and_stage_a_b_unknown() -> None:
    b = _build_synthetic_soc_bundle()
    enc = b["encoder"]
    bank_a = b["known_bank"]
    bank_b = b["stage_b_bank"]
    prep = b["preprocessor"]

    enc_before = {k: v.clone() for k, v in enc.state_dict().items()}
    protos_a_before = bank_a.prototypes.clone()
    protos_b_before = bank_b.prototypes.clone()
    mean_before = copy.deepcopy(prep.edge_scaler.mean_)

    res_norm_1 = explain_flow_prediction(
        artifacts=b["artifacts"],
        target_flow_id=b["benign_fid"],
        preprocessor=prep,
        encoder=enc,
        prototype_bank=bank_a,
        threshold=b["threshold"],
        normal_label_config=b["normal_cfg"],
        config=LocalShapConfig(nsamples=128, seed=77),
    )
    res_norm_2 = explain_flow_prediction(
        artifacts=b["artifacts"],
        target_flow_id=b["benign_fid"],
        preprocessor=prep,
        encoder=enc,
        prototype_bank=bank_a,
        threshold=b["threshold"],
        normal_label_config=b["normal_cfg"],
        config=LocalShapConfig(nsamples=128, seed=77),
    )
    assert res_norm_1.category == "NORMAL"
    assert res_norm_1.explained_target == "predicted_similarity"
    assert len(res_norm_1.attributions) == NUM_EXPLAINED_GROUPS == 39
    assert [a.shap_value for a in res_norm_1.attributions] == pytest.approx(
        [a.shap_value for a in res_norm_2.attributions], abs=1e-9
    )
    assert any("edge_index" in msg.lower() and "fixed" in msg.lower() for msg in res_norm_1.limitations)
    assert any("synthetic" in msg.lower() for msg in res_norm_1.limitations)

    res_atk = explain_flow_prediction(
        artifacts=b["artifacts"],
        target_flow_id=b["portscan_fid"],
        preprocessor=prep,
        encoder=enc,
        prototype_bank=bank_a,
        threshold=b["threshold"],
        normal_label_config=b["normal_cfg"],
        config=LocalShapConfig(target_mode="attack_vs_normal_margin", nsamples=128, seed=42),
    )
    assert res_atk.category == "KNOWN_ATTACK"
    assert res_atk.predicted_class == "PortScan"
    assert res_atk.explained_target == "attack_vs_normal_margin"

    with pytest.raises(AppException) as bad_tgt:
        explain_flow_prediction(
            artifacts=b["artifacts"],
            target_flow_id=b["unknown_fid"],
            preprocessor=prep,
            encoder=enc,
            prototype_bank=bank_a,
            threshold=b["threshold"],
            normal_label_config=b["normal_cfg"],
            config=LocalShapConfig(target_mode="predicted_similarity"),
        )
    assert bad_tgt.value.error_code == "INVALID_EXPLANATION_TARGET"

    res_unk = explain_flow_prediction(
        artifacts=b["artifacts"],
        target_flow_id=b["unknown_fid"],
        preprocessor=prep,
        encoder=enc,
        prototype_bank=bank_a,
        threshold=b["threshold"],
        normal_label_config=b["normal_cfg"],
        config=LocalShapConfig(target_mode="auto", nsamples=128, seed=42),
    )
    assert res_unk.category == "UNKNOWN"
    assert res_unk.predicted_class is None
    assert res_unk.nearest_rejected_prototype is not None
    assert res_unk.explained_target == "unknown_rejection_deficit"
    assert res_unk.explained_score > 0.0
    assert res_unk.decision_margin < 0.0

    res_loop = explain_flow_prediction(
        artifacts=b["artifacts"],
        target_flow_id=b["self_loop_fid"],
        preprocessor=prep,
        encoder=enc,
        prototype_bank=bank_a,
        threshold=b["threshold"],
        normal_label_config=b["normal_cfg"],
        config=LocalShapConfig(nsamples=128, seed=42),
    )
    assert res_loop.is_self_loop is True
    assert res_loop.parity_report.passed is True
    by_name = {a.feature_name: a.shap_value for a in res_loop.attributions}
    for col in prep.node_feature_names:
        assert by_name[f"src_host.{col}"] == pytest.approx(by_name[f"dst_host.{col}"], abs=1e-6)

    num_protos = len(prep.protocol_categories)
    full_prep_novel = transform_graph_features(b["artifacts"], prep)
    novel_edge_idx = int(
        (b["artifacts"].edge_traceability["flow_id"].astype(np.int64) == b["novel_fid"])
        .to_numpy()
        .nonzero()[0][0]
    )
    sub_novel = extract_complete_l_hop_subgraph(
        full_prepared=full_prep_novel,
        target_edge_idx=novel_edge_idx,
        target_flow_id=b["novel_fid"],
        num_layers=enc.config.num_layers,
        max_subgraph_nodes=200,
        max_subgraph_edges=200,
    )
    orig_forward = enc.forward
    orig_layerwise = enc.forward_target_edges_layerwise
    observed_target_protos: list[torch.Tensor] = []

    def _spy_forward(*args: Any, **kwargs: Any) -> Any:
        data_arg = kwargs["data"] if "data" in kwargs else args[0]
        ea = data_arg.edge_attr
        n_rows = int(ea.shape[0])
        if n_rows == len(b["artifacts"].edges_df):
            target_rows = torch.tensor([sub_novel.target_edge_idx_full], dtype=torch.long)
        else:
            assert n_rows % sub_novel.num_edges == 0
            bsz = n_rows // sub_novel.num_edges
            target_rows = torch.arange(bsz, dtype=torch.long) * sub_novel.num_edges + sub_novel.target_edge_idx_local
        observed_target_protos.append(ea[target_rows, :num_protos].detach().clone())
        return orig_forward(*args, **kwargs)

    def _spy_layerwise(*args: Any, **kwargs: Any) -> Any:
        ea = kwargs["edge_attr"]
        target_e = kwargs["target_edge_indices"]
        observed_target_protos.append(ea[target_e, :num_protos].detach().clone())
        return orig_layerwise(*args, **kwargs)

    enc.forward = _spy_forward
    enc.forward_target_edges_layerwise = _spy_layerwise
    try:
        res_novel = explain_flow_prediction(
            artifacts=b["artifacts"],
            target_flow_id=b["novel_fid"],
            preprocessor=prep,
            encoder=enc,
            prototype_bank=bank_b,
            threshold=b["threshold"],
            normal_label_config=b["normal_cfg"],
            config=LocalShapConfig(
                background_mode="detection_run_reference",
                max_background_samples=8,
                nsamples=128,
                seed=42,
            ),
        )
    finally:
        enc.forward = orig_forward
        enc.forward_target_edges_layerwise = orig_layerwise

    assert len(observed_target_protos) > 1
    all_target_protos = torch.cat(observed_target_protos, dim=0)
    assert torch.all((all_target_protos == 0.0) | (all_target_protos == 1.0))
    assert torch.allclose(all_target_protos.sum(dim=1), torch.ones(all_target_protos.shape[0]))
    assert len(torch.unique(torch.argmax(all_target_protos, dim=1))) >= 2
    assert res_novel.category == "NOVEL_ATTACK"
    assert res_novel.predicted_class == "Infiltration"
    assert res_novel.target_class == "Infiltration"
    assert res_novel.is_synthetic_baseline is False

    assert enc.training is False
    assert all(not p.requires_grad for p in enc.parameters())
    for k, orig in enc_before.items():
        assert torch.equal(enc.state_dict()[k], orig)
    assert torch.equal(bank_a.prototypes, protos_a_before)
    assert torch.equal(bank_b.prototypes, protos_b_before)
    assert np.allclose(prep.edge_scaler.mean_, mean_before)

def test_synthetic_planted_drivers_and_additivity_residuals_across_sample_budgets() -> None:
    b = _build_synthetic_soc_bundle()

    targets = [
        ("NORMAL", b["benign_fid"], b["known_bank"]),
        ("KNOWN_ATTACK", b["portscan_fid"], b["known_bank"]),
        ("UNKNOWN", b["unknown_fid"], b["known_bank"]),
        ("NOVEL_ATTACK", b["novel_fid"], b["stage_b_bank"]),
    ]

    metrics_log: list[tuple[str, int, float, float]] = []
    for label_name, fid, bank in targets:
        for nsamples in (128, 256, 512):
            res = explain_flow_prediction(
                artifacts=b["artifacts"],
                target_flow_id=fid,
                preprocessor=b["preprocessor"],
                encoder=b["encoder"],
                prototype_bank=bank,
                threshold=b["threshold"],
                normal_label_config=b["normal_cfg"],
                config=LocalShapConfig(nsamples=nsamples, seed=42),
            )
            assert res.category == label_name
            assert res.parity_report.passed is True
            assert np.isfinite(res.reconstruction_error)
            assert np.isfinite(res.base_value)
            assert np.isfinite(res.explained_score)
            metrics_log.append((label_name, nsamples, res.reconstruction_error, res.duration_ms))

        if label_name in {"KNOWN_ATTACK", "UNKNOWN", "NOVEL_ATTACK"}:
            res_256 = explain_flow_prediction(
                artifacts=b["artifacts"],
                target_flow_id=fid,
                preprocessor=b["preprocessor"],
                encoder=b["encoder"],
                prototype_bank=bank,
                threshold=b["threshold"],
                normal_label_config=b["normal_cfg"],
                config=LocalShapConfig(nsamples=256, seed=42),
            )
            top_positive = [a for a in res_256.attributions if a.shap_value > 0]
            assert len(top_positive) >= 1

    max_err = max(err for _, _, err, _ in metrics_log)
    assert max_err < 1e-4, f"Unexpectedly high KernelSHAP additivity residual: {metrics_log}"

def test_option_e_layerwise_pruning_and_adaptive_batching_exact_parity() -> None:
    b = _build_synthetic_soc_bundle()
    encoder: GraphTransformerEncoder = b["encoder"]
    encoder.eval()
    assert not encoder.training

    prepared = transform_graph_features(b["artifacts"], b["preprocessor"])
    num_protos = len(b["preprocessor"].protocol_categories)
    rng = np.random.default_rng(12345)

    for fid in (b["benign_fid"], b["portscan_fid"], b["unknown_fid"], b["self_loop_fid"]):
        target_idx = int(
            np.flatnonzero(prepared.edge_traceability["flow_id"].astype(np.int64).to_numpy() == fid)[0]
        )
        subgraph = extract_complete_l_hop_subgraph(
            full_prepared=prepared,
            target_edge_idx=target_idx,
            target_flow_id=fid,
            num_layers=int(encoder.config.num_layers),
            max_subgraph_edges=2000,
            max_subgraph_nodes=2000,
        )
        bg = build_shap_background(
            background_mode="train_preprocessor_baseline",
            preprocessor=b["preprocessor"],
            target_flow_id=fid,
            is_self_loop=subgraph.is_self_loop,
            max_background_samples=8,
            seed=42,
        )

        x_t = torch.from_numpy(subgraph.node_x_sub).to(dtype=torch.float32)
        ea_t = torch.from_numpy(subgraph.edge_attr_sub).to(dtype=torch.float32)
        ei_t = torch.from_numpy(subgraph.edge_index_local).to(dtype=torch.long)
        hop1_t = torch.from_numpy(subgraph.hop1_edge_indices_local).to(dtype=torch.long)
        with torch.inference_mode():
            from torch_geometric.data import Data

            full_out = encoder(
                Data(x=x_t, edge_index=ei_t, edge_attr=ea_t, num_nodes=subgraph.num_nodes),
                return_projection=False,
            )
            emb_full = full_out.edge_embeddings[subgraph.target_edge_idx_local]
            emb_opt = encoder.forward_target_edges_layerwise(
                x=x_t,
                edge_attr=ea_t,
                layer_edge_indices=(ei_t, ei_t[:, hop1_t]),
                layer_edge_attr_indices=(torch.arange(subgraph.num_edges, dtype=torch.long), hop1_t),
                target_src_nodes=torch.tensor([subgraph.src_node_local], dtype=torch.long),
                target_dst_nodes=torch.tensor([subgraph.dst_node_local], dtype=torch.long),
                target_edge_indices=torch.tensor([subgraph.target_edge_idx_local], dtype=torch.long),
            )[0]
        assert float(torch.max(torch.abs(emb_full - emb_opt)).item()) <= 1e-4

        x_target = _encode_target_coalition_vector(subgraph=subgraph, num_protos=num_protos)[0]
        masks = [x_target.copy()]
        for alpha in (0.0, 0.5, 1.0):
            m = x_target.copy()
            m[1:22] = rng.normal(0.0, 0.5, size=21)
            m[22:38] = rng.normal(0.0, 0.5, size=16)
            m[38] = alpha
            masks.append(m)
        coalition_arr = np.vstack(masks)

        pred_ref = _make_batched_subgraph_predictor(
            subgraph=subgraph,
            background=bg,
            num_protos=num_protos,
            encoder=encoder,
            prototype_bank=b["known_bank"],
            threshold=b["threshold"],
            resolved_target="predicted_similarity" if fid != b["unknown_fid"] else "unknown_rejection_deficit",
            target_cls_idx=0 if fid != b["unknown_fid"] else None,
            normal_indices=(0,),
            eval_batch_size=64,
            batch_edge_budget=65536,
            use_layerwise_pruning=False,
        )(coalition_arr)

        for bsz in (1, 5, 64):
            pred_opt = _make_batched_subgraph_predictor(
                subgraph=subgraph,
                background=bg,
                num_protos=num_protos,
                encoder=encoder,
                prototype_bank=b["known_bank"],
                threshold=b["threshold"],
                resolved_target="predicted_similarity" if fid != b["unknown_fid"] else "unknown_rejection_deficit",
                target_cls_idx=0 if fid != b["unknown_fid"] else None,
                normal_indices=(0,),
                eval_batch_size=bsz,
                batch_edge_budget=max(1024, bsz * subgraph.num_edges),
                use_layerwise_pruning=True,
            )(coalition_arr)
            assert float(np.max(np.abs(pred_ref - pred_opt))) <= 1e-4

        res_ref = explain_flow_prediction(
            artifacts=b["artifacts"],
            target_flow_id=fid,
            preprocessor=b["preprocessor"],
            encoder=encoder,
            prototype_bank=b["known_bank"],
            threshold=b["threshold"],
            normal_label_config=b["normal_cfg"],
            config=LocalShapConfig(nsamples=128, seed=42, eval_batch_size=64, use_layerwise_pruning=False),
        )
        res_opt = explain_flow_prediction(
            artifacts=b["artifacts"],
            target_flow_id=fid,
            preprocessor=b["preprocessor"],
            encoder=encoder,
            prototype_bank=b["known_bank"],
            threshold=b["threshold"],
            normal_label_config=b["normal_cfg"],
            config=LocalShapConfig(nsamples=128, seed=42, eval_batch_size=5, use_layerwise_pruning=True),
        )
        assert res_opt.category == res_ref.category
        assert res_opt.predicted_class == res_ref.predicted_class
        assert abs(res_opt.explained_score - res_ref.explained_score) <= 1e-4
        assert abs(res_opt.base_value - res_ref.base_value) <= 1e-4
        shap_diffs = [
            abs(a.shap_value - r.shap_value)
            for a, r in zip(res_opt.attributions, res_ref.attributions, strict=True)
        ]
        assert max(shap_diffs) <= 1e-4

def test_option_e_edge_ordering_and_dense_hub_cpu_benchmark() -> None:
    b = _build_synthetic_soc_bundle()
    encoder: GraphTransformerEncoder = b["encoder"]
    encoder.eval()

    art = b["artifacts"]
    base_records = art.edges_df.to_dict(orient="records")
    rng_perm = np.random.default_rng(77)
    perm_idx = rng_perm.permutation(len(base_records))
    permuted_records = [base_records[int(i)] for i in perm_idx]
    permuted_art = _build_artifacts_from_records(permuted_records)
    res_orig = explain_flow_prediction(
        artifacts=art,
        target_flow_id=b["portscan_fid"],
        preprocessor=b["preprocessor"],
        encoder=encoder,
        prototype_bank=b["known_bank"],
        threshold=b["threshold"],
        normal_label_config=b["normal_cfg"],
        config=LocalShapConfig(nsamples=128, seed=42, use_layerwise_pruning=True),
    )
    res_perm = explain_flow_prediction(
        artifacts=permuted_art,
        target_flow_id=b["portscan_fid"],
        preprocessor=b["preprocessor"],
        encoder=encoder,
        prototype_bank=b["known_bank"],
        threshold=b["threshold"],
        normal_label_config=b["normal_cfg"],
        config=LocalShapConfig(nsamples=128, seed=42, use_layerwise_pruning=True),
    )
    assert res_perm.category == res_orig.category
    assert res_perm.predicted_class == res_orig.predicted_class
    assert abs(res_perm.explained_score - res_orig.explained_score) <= 1e-4
    assert max(
        abs(a.shap_value - r.shap_value)
        for a, r in zip(res_perm.attributions, res_orig.attributions, strict=True)
    ) <= 1e-4

    target_src_ip = str(
        art.edges_df.loc[art.edges_df["flow_id"] == b["portscan_fid"], "src_ip"].iloc[0]
    )
    dense_records = list(base_records)
    next_fid = 1000
    for idx in range(1450):
        src_octet = 10 + (idx % 120)
        dense_records.append(
            {
                "flow_id": next_fid + idx,
                "src_ip": f"10.10.{src_octet // 25}.{src_octet % 250}",
                "dst_ip": target_src_ip,
                "src_port": 30000 + idx,
                "dst_port": 443,
                "protocol": "TCP",
                "flow_start_ts": 1700000100.0 + idx * 0.01,
                "flow_duration_sec": 0.2,
                "tot_fwd_pkts": 6.0,
                "tot_bwd_pkts": 4.0,
                "totlen_fwd_pkts": 480.0,
                "totlen_bwd_pkts": 320.0,
                "pkt_len_mean": 80.0,
                "pkt_len_std": 12.0,
                "flow_bytes_s": 4000.0,
                "flow_pkts_s": 50.0,
                "iat_mean": 0.02,
                "iat_std": 0.01,
                "iat_max": 0.05,
                "iat_min": 0.005,
                "syn_count": 1.0,
                "ack_count": 5.0,
                "fin_count": 1.0,
                "rst_count": 0.0,
                "psh_count": 2.0,
                "urg_count": 0.0,
                "fwd_pkts_s": 30.0,
                "bwd_pkts_s": 20.0,
            }
        )
    dense_art = _build_artifacts_from_records(dense_records)

    tracemalloc.start()
    t0 = time.perf_counter()
    res_dense_ref = explain_flow_prediction(
        artifacts=dense_art,
        target_flow_id=b["portscan_fid"],
        preprocessor=b["preprocessor"],
        encoder=encoder,
        prototype_bank=b["known_bank"],
        threshold=b["threshold"],
        normal_label_config=b["normal_cfg"],
        config=LocalShapConfig(nsamples=128, seed=42, eval_batch_size=64, use_layerwise_pruning=False),
    )
    t_ref = time.perf_counter() - t0
    _, peak_ref = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    tracemalloc.start()
    t1 = time.perf_counter()
    res_dense_opt = explain_flow_prediction(
        artifacts=dense_art,
        target_flow_id=b["portscan_fid"],
        preprocessor=b["preprocessor"],
        encoder=encoder,
        prototype_bank=b["known_bank"],
        threshold=b["threshold"],
        normal_label_config=b["normal_cfg"],
        config=LocalShapConfig(
            nsamples=128,
            seed=42,
            eval_batch_size=64,
            batch_edge_budget=4096,
            use_layerwise_pruning=True,
        ),
    )
    t_opt = time.perf_counter() - t1
    _, peak_opt = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert res_dense_opt.subgraph_edges > 1000
    assert res_dense_opt.category == res_dense_ref.category
    assert res_dense_opt.predicted_class == res_dense_ref.predicted_class
    assert abs(res_dense_opt.explained_score - res_dense_ref.explained_score) <= 1e-4
    assert max(
        abs(a.shap_value - r.shap_value)
        for a, r in zip(res_dense_opt.attributions, res_dense_ref.attributions, strict=True)
    ) <= 1e-4
    assert t_ref > 0 and t_opt > 0 and peak_ref > 0 and peak_opt > 0
    print(
        f"[OptionE dense hub edges={res_dense_opt.subgraph_edges}] "
        f"ref_s={t_ref:.3f} ref_peak_mb={peak_ref / (1024 * 1024):.2f} "
        f"opt_s={t_opt:.3f} opt_peak_mb={peak_opt / (1024 * 1024):.2f}"
    )

def test_milestone2_expanded_limits_2776_hub_parity_and_boundary() -> None:
    default_cfg = LocalShapConfig()
    assert default_cfg.max_subgraph_edges == 20000
    assert default_cfg.max_subgraph_nodes == 40000
    assert default_cfg.batch_edge_budget == 65536
    assert default_cfg.max_wall_time_sec == 105.0

    b = _build_synthetic_soc_bundle()
    encoder: GraphTransformerEncoder = b["encoder"]
    encoder.eval()
    art = b["artifacts"]
    base_records = art.edges_df.to_dict(orient="records")
    target_src_ip = str(
        art.edges_df.loc[art.edges_df["flow_id"] == b["portscan_fid"], "src_ip"].iloc[0]
    )

    dense_records = list(base_records)
    next_fid = 2000
    for idx in range(2770):
        src_octet = 10 + (idx % 120)
        dense_records.append(
            {
                "flow_id": next_fid + idx,
                "src_ip": f"10.11.{src_octet // 25}.{src_octet % 250}",
                "dst_ip": target_src_ip,
                "src_port": 31000 + idx,
                "dst_port": 443,
                "protocol": "TCP",
                "flow_start_ts": 1700000100.0 + idx * 0.01,
                "flow_duration_sec": 0.2,
                "tot_fwd_pkts": 6.0,
                "tot_bwd_pkts": 4.0,
                "totlen_fwd_pkts": 480.0,
                "totlen_bwd_pkts": 320.0,
                "pkt_len_mean": 80.0,
                "pkt_len_std": 12.0,
                "flow_bytes_s": 4000.0,
                "flow_pkts_s": 50.0,
                "iat_mean": 0.02,
                "iat_std": 0.01,
                "iat_max": 0.05,
                "iat_min": 0.005,
                "syn_count": 1.0,
                "ack_count": 5.0,
                "fin_count": 1.0,
                "rst_count": 0.0,
                "psh_count": 2.0,
                "urg_count": 0.0,
                "fwd_pkts_s": 30.0,
                "bwd_pkts_s": 20.0,
            }
        )
    dense_art = _build_artifacts_from_records(dense_records)

    with pytest.raises(AppException) as legacy_exc:
        explain_flow_prediction(
            artifacts=dense_art,
            target_flow_id=b["portscan_fid"],
            preprocessor=b["preprocessor"],
            encoder=encoder,
            prototype_bank=b["known_bank"],
            threshold=b["threshold"],
            normal_label_config=b["normal_cfg"],
            config=LocalShapConfig(max_subgraph_edges=2000, max_subgraph_nodes=2000),
        )
    assert legacy_exc.value.error_code == "EXPLANATION_SUBGRAPH_TOO_LARGE"
    assert legacy_exc.value.details["subgraph_edges"] > 2700

    res_ref = explain_flow_prediction(
        artifacts=dense_art,
        target_flow_id=b["portscan_fid"],
        preprocessor=b["preprocessor"],
        encoder=encoder,
        prototype_bank=b["known_bank"],
        threshold=b["threshold"],
        normal_label_config=b["normal_cfg"],
        config=LocalShapConfig(nsamples=128, seed=42, eval_batch_size=64, use_layerwise_pruning=False),
    )
    res_opt = explain_flow_prediction(
        artifacts=dense_art,
        target_flow_id=b["portscan_fid"],
        preprocessor=b["preprocessor"],
        encoder=encoder,
        prototype_bank=b["known_bank"],
        threshold=b["threshold"],
        normal_label_config=b["normal_cfg"],
        config=LocalShapConfig(nsamples=128, seed=42, eval_batch_size=64, use_layerwise_pruning=True),
    )
    assert res_opt.subgraph_edges >= 2770
    assert res_opt.category == res_ref.category
    assert res_opt.predicted_class == res_ref.predicted_class
    assert abs(res_opt.explained_score - res_ref.explained_score) <= 1e-4
    assert max(
        abs(a.shap_value - r.shap_value)
        for a, r in zip(res_opt.attributions, res_ref.attributions, strict=True)
    ) <= 1e-4

def test_milestone2_cooperative_timeout_raises_504() -> None:
    b = _build_synthetic_soc_bundle()
    encoder: GraphTransformerEncoder = b["encoder"]
    encoder.eval()
    with pytest.raises(AppException) as timeout_exc:
        explain_flow_prediction(
            artifacts=b["artifacts"],
            target_flow_id=b["portscan_fid"],
            preprocessor=b["preprocessor"],
            encoder=encoder,
            prototype_bank=b["known_bank"],
            threshold=b["threshold"],
            normal_label_config=b["normal_cfg"],
            config=LocalShapConfig(nsamples=128, seed=42, eval_batch_size=1, max_wall_time_sec=1e-6),
        )
    assert timeout_exc.value.status_code == 504
    assert timeout_exc.value.error_code == "EXPLANATION_TIMEOUT"

def test_milestone2_cooperative_timeout_stops_between_chunks_and_tracks_start_perf() -> None:
    b = _build_synthetic_soc_bundle()
    encoder: GraphTransformerEncoder = b["encoder"]
    encoder.eval()
    prepared = transform_graph_features(b["artifacts"], b["preprocessor"])
    fid = b["portscan_fid"]
    target_idx = int(
        np.flatnonzero(prepared.edge_traceability["flow_id"].astype(np.int64).to_numpy() == fid)[0]
    )
    subgraph = extract_complete_l_hop_subgraph(
        full_prepared=prepared,
        target_edge_idx=target_idx,
        target_flow_id=fid,
        num_layers=int(encoder.config.num_layers),
        max_subgraph_edges=20000,
        max_subgraph_nodes=40000,
    )
    bg = build_shap_background(
        background_mode="train_preprocessor_baseline",
        preprocessor=b["preprocessor"],
        target_flow_id=fid,
        is_self_loop=subgraph.is_self_loop,
        max_background_samples=8,
        seed=42,
    )
    num_protos = len(b["preprocessor"].protocol_categories)
    x_target = _encode_target_coalition_vector(subgraph=subgraph, num_protos=num_protos)
    x_three = np.vstack([x_target, x_target, x_target])

    predict_fn = _make_batched_subgraph_predictor(
        subgraph=subgraph,
        background=bg,
        num_protos=num_protos,
        encoder=encoder,
        prototype_bank=b["known_bank"],
        threshold=b["threshold"],
        resolved_target="predicted_similarity",
        target_cls_idx=0,
        normal_indices=(0,),
        eval_batch_size=1,
        batch_edge_budget=65536,
        use_layerwise_pruning=True,
        max_wall_time_sec=0.05,
        deadline_start_perf=time.perf_counter() - 1.0,
    )
    with pytest.raises(AppException) as exc:
        predict_fn(x_three)
    assert exc.value.status_code == 504
    assert exc.value.error_code == "EXPLANATION_TIMEOUT"
    assert exc.value.details["max_wall_time_sec"] == 0.05
    assert not encoder.training

