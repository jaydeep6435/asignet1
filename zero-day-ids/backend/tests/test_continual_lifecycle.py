
from __future__ import annotations

import json
import math
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from app.ml.checkpoint_manager import CheckpointCompatibilitySpec, CheckpointManager
from app.ml.continual_contracts import (
    ApprovalMetadata,
    ClassAdaptationRequest,
    EncoderCompatibilityMetadata,
    ModelLineageMetadata,
    PromotionApprovalRecord,
    RecoveryAuthorizationRecord,
    RegisteredClassEntry,
    RegressionEvaluationReference,
    RegressionGateConfig,
    ReviewedSupportExample,
    RollbackAuditRecord,
    RollbackAuthorizationRecord,
    VersionMetadata,
)
from app.ml.continual_lifecycle import (
    ContinualStepSpec,
    run_continual_adaptation_lifecycle,
    run_repeated_continual_lifecycle,
)
from app.ml.embedding_extractor import (
    ExtractedEmbeddings,
    extract_partition_embeddings,
    load_frozen_encoder,
)
from app.ml.experiment_registry import (
    ExperimentConfig,
    ExperimentRegistry,
    FeatureSchemaMetadata,
    set_global_seed,
)
from app.ml.few_shot_episodes import NormalLabelConfig
from app.ml.graph_dataset import (
    NODE_FEATURE_COLUMNS,
    EdgeLabels,
    GraphFeaturePreprocessor,
    build_partition_graph_view,
    fit_graph_preprocessor,
    load_edge_labels,
    load_graph_artifacts,
)
from app.ml.graph_transformer import GraphTransformerConfig, GraphTransformerEncoder
from app.ml.model_promoter import (
    PROMOTION_LOCK_FILENAME,
    load_active_manifest,
    promote_staged_candidate,
)
from app.ml.model_rollback import (
    activate_recovered_version,
    audit_inactive_versions,
)
from app.ml.model_version_store import (
    PROTOTYPE_BANK_FILENAME,
    ModelVersionStore,
    compute_file_sha256,
)
from app.ml.prototype_classifier import PrototypeBank, build_known_prototype_bank
from app.ml.zero_day_detector import calibrate_rejection_threshold
from app.services.graph_builder import EDGES_ARROW_SCHEMA, NODES_ARROW_SCHEMA
from app.services.preprocessing_service import NUMERIC_FEATURE_COLUMNS


def _iso_now() -> str:
    return datetime.now(UTC).isoformat()

def _reviewed(fids: list[int], *, reviewed: bool = True, reviewer: str = "soc_lead") -> tuple[ReviewedSupportExample, ...]:
    return tuple(
        ReviewedSupportExample(
            flow_id=fid,
            reviewed=reviewed,
            approved_by=reviewer if reviewed else "",
            approval_timestamp=_iso_now() if reviewed else "",
        )
        for fid in fids
    )

def _unit_vec(primary_idx: int, second_idx: int = 15, cos_primary: float = 1.0, dim: int = 64) -> torch.Tensor:
    v = torch.zeros(dim, dtype=torch.float32)
    v[primary_idx] = float(cos_primary)
    v[second_idx] = math.sqrt(max(0.0, 1.0 - cos_primary * cos_primary))
    return v

def _make_extracted(vecs: list[torch.Tensor], fids: list[int]) -> ExtractedEmbeddings:
    return ExtractedEmbeddings(
        embeddings=torch.stack(vecs, dim=0),
        flow_ids=np.array(fids, dtype=np.int64),
        edge_traceability=pd.DataFrame({"flow_id": fids}),
        metadata={},
    )

def _make_labels(pairs: list[tuple[int, str]]) -> EdgeLabels:
    fids = np.array([fid for fid, _ in pairs], dtype=np.int64)
    raw = tuple(lbl for _, lbl in pairs)
    mapping = {lbl: i for i, lbl in enumerate(sorted(set(raw)))}
    y_ids = np.array([mapping[lbl] for lbl in raw], dtype=np.int64)
    return EdgeLabels(
        label_column="label",
        raw_labels=raw,
        y_ids=y_ids,
        labeled_mask=np.ones(len(pairs), dtype=bool),
        label_to_id=mapping,
        id_to_label={v: k for k, v in mapping.items()},
        flow_ids=fids,
    )

def _build_synthetic_graph_environment(
    tmp_path: Path,
    *,
    lineage_id: str = "lin_e2e",
) -> dict[str, Any]:
    set_global_seed(1234)
    graph_dir = tmp_path / "graph"
    graph_dir.mkdir(parents=True, exist_ok=True)
    labels_path = tmp_path / "labels.parquet"

    ips = ["10.0.0.1", "10.0.0.2", "10.0.0.3", "10.0.0.4", "10.0.0.5", "10.0.0.6"]
    specs: list[tuple[int, int, str, str, int, int, int]] = []
    for i in range(6):
        specs.append((0, 1, "TCP", "Benign", 100 + i, 1, 0))
    for i in range(6):
        specs.append((2, 3, "TCP", "DoS", 50_000 + i * 10, 40, 0))
    for i in range(2):
        specs.append((0, 1, "TCP", "Benign", 105 + i, 1, 0))
    for i in range(2):
        specs.append((2, 3, "TCP", "DoS", 50_050 + i * 10, 40, 0))
    for i in range(5):
        specs.append((4, 5, "UDP", "Botnet", 5_000_000 + i * 100, 0, 25))
    for i in range(2):
        specs.append((0, 1, "TCP", "Benign", 108 + i, 1, 0))
    for i in range(2):
        specs.append((2, 3, "TCP", "DoS", 50_080 + i * 10, 40, 0))
    for i in range(2):
        specs.append((4, 5, "UDP", "Botnet", 5_000_600 + i * 100, 0, 25))

    n = len(ips)
    out_c, in_c = [0] * n, [0] * n
    out_b, in_b = [0] * n, [0] * n
    out_p, in_p = [0] * n, [0] * n
    dst_p: list[set[int]] = [set() for _ in range(n)]
    src_p: list[set[int]] = [set() for _ in range(n)]
    edge_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []

    for eid, (src, dst, proto, lbl, fwd_b, syn_c, urg_c) in enumerate(specs):
        bwd_b = 100 if lbl == "Benign" else (1_000 if lbl == "DoS" else 200_000)
        sport = 20000 + eid
        dport = 443 if lbl == "Benign" else (80 if lbl == "DoS" else 9999)
        pkts = 2 if lbl == "Benign" else (60 if lbl == "DoS" else 500)
        pkt_len = 50.0 if lbl == "Benign" else (800.0 if lbl == "DoS" else 1400.0)
        dur = 1.0 if lbl == "Benign" else (0.05 if lbl == "DoS" else 30.0)
        out_c[src] += 1
        in_c[dst] += 1
        out_b[src] += fwd_b
        in_b[dst] += bwd_b
        out_p[src] += pkts
        in_p[dst] += 1
        dst_p[src].add(dport)
        src_p[dst].add(sport)
        edge_rows.append(
            {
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
                "flow_end_ts": float(1000 + eid + dur),
                "flow_duration_sec": dur,
                "fwd_packets": pkts,
                "bwd_packets": 1,
                "fwd_bytes": fwd_b,
                "bwd_bytes": bwd_b,
                "total_packets": pkts + 1,
                "total_bytes": fwd_b + bwd_b,
                "pkt_len_min": pkt_len * 0.5,
                "pkt_len_max": pkt_len * 1.5,
                "pkt_len_mean": pkt_len,
                "pkt_len_std": 10.0,
                "iat_min": 0.01,
                "iat_max": 0.2,
                "iat_mean": 0.05,
                "iat_std": 0.02,
                "syn_count": syn_c,
                "ack_count": 2 if proto == "TCP" else 0,
                "fin_count": 0,
                "rst_count": 0,
                "psh_count": 0,
                "urg_count": urg_c,
            }
        )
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

    artifacts = load_graph_artifacts(graph_dir)
    all_labels = load_edge_labels(labels_path, artifacts.edge_traceability)

    train_view = build_partition_graph_view(artifacts, list(range(12)), view_name="train_known")
    val_view = build_partition_graph_view(artifacts, list(range(12, 16)), view_name="val_known")
    support_view = build_partition_graph_view(artifacts, list(range(16, 21)), view_name="botnet_support")
    eval_view = build_partition_graph_view(artifacts, list(range(21, 27)), view_name="eval_queries")

    preprocessor: GraphFeaturePreprocessor = fit_graph_preprocessor(artifacts, train_edge_indices=list(range(12)))

    exp_reg = ExperimentRegistry(base_dir=tmp_path / "experiments")
    exp_cfg = ExperimentConfig(
        experiment_name="m345_continual_eval",
        seed=1234,
        dataset_id=1,
        graph_id=1,
        zero_day_protocol="strict_unseen",
        split_seed=1234,
        withheld_attack_classes=["Botnet"],
    )
    schema = FeatureSchemaMetadata.from_preprocessor(preprocessor)
    exp_id = exp_reg.create_experiment(exp_cfg, feature_schema=schema, experiment_id="exp_m345_01")

    model_cfg = GraphTransformerConfig(
        node_dim=len(preprocessor.node_feature_names),
        edge_dim=len(preprocessor.edge_feature_names),
        hidden_dim=64,
        edge_hidden_dim=64,
        embedding_dim=64,
        proj_dim=64,
        num_layers=2,
        heads=4,
    )
    ckpt_mgr = CheckpointManager(base_dir=tmp_path / "checkpoints")
    init_encoder = GraphTransformerEncoder(model_cfg)
    ckpt_path = ckpt_mgr.save_checkpoint(
        experiment_id=exp_id,
        filename="best.pt",
        config=exp_cfg,
        feature_schema=schema,
        epoch=5,
        global_step=25,
        model_state_dict=init_encoder.state_dict(),
    )
    spec = CheckpointCompatibilitySpec(
        node_feature_names=preprocessor.node_feature_names,
        edge_feature_names=preprocessor.edge_feature_names,
        zero_day_protocol="strict_unseen",
        withheld_attack_classes=("Botnet",),
        experiment_id=exp_id,
    )
    frozen_encoder, payload = load_frozen_encoder(
        checkpoint_manager=ckpt_mgr,
        experiment_id=exp_id,
        filename="best.pt",
        model_config=model_cfg,
        compatibility=spec,
    )
    ckpt_sha, _ = compute_file_sha256(ckpt_path)
    enc_compat = EncoderCompatibilityMetadata.from_checkpoint_payload(
        checkpoint_filename="best.pt",
        payload=payload,
        model_config=model_cfg,
        checkpoint_sha256=ckpt_sha,
    )

    train_embs = extract_partition_embeddings(
        partition_view=train_view,
        preprocessor=preprocessor,
        encoder=frozen_encoder,
        checkpoint_metadata=payload,
    )
    val_embs = extract_partition_embeddings(
        partition_view=val_view,
        preprocessor=preprocessor,
        encoder=frozen_encoder,
        checkpoint_metadata=payload,
    )
    known_bank = build_known_prototype_bank(
        train_embs,
        [str(all_labels.raw_labels[i]) for i in range(12)],
    )
    calib = calibrate_rejection_threshold(
        known_bank,
        val_embs,
        val_labels=[str(all_labels.raw_labels[i]) for i in range(12, 16)],
        target_false_rejection_rate=0.05,
    )

    store = ModelVersionStore(base_dir=tmp_path / "versions")
    ts = _iso_now()
    sid1, _, _ = store.prepare_staged_candidate(
        lineage=ModelLineageMetadata(
            lineage_id=lineage_id,
            base_experiment_id=exp_id,
            zero_day_protocol="strict_unseen",
            dataset_id=1,
            created_at=ts,
        ),
        version=VersionMetadata(
            version_id="v0001",
            version_number=1,
            parent_version_id=None,
            adaptation_mode="initial_baseline",
            created_at=ts,
        ),
        encoder_compatibility=enc_compat,
        prototype_bank=known_bank,
        approval=ApprovalMetadata(
            approval_status="APPROVED",
            reviewed=True,
            approved_by="sec_architect",
            approval_timestamp=ts,
            support_flow_count=12,
        ),
        regression_evaluation=RegressionEvaluationReference(
            evaluated=False,
            decision="NOT_APPLICABLE",
            passed=True,
        ),
        staging_id="init_v1",
    )
    promo1 = promote_staged_candidate(
        store=store,
        lineage_id=lineage_id,
        staging_id=sid1,
        approval_record=PromotionApprovalRecord(
            lineage_id=lineage_id,
            version_id="v0001",
            approval_status="APPROVED",
            reviewed=True,
            approved_by="sec_architect",
            approval_timestamp=ts,
            support_flow_count=12,
        ),
        model_config=model_cfg,
        checkpoint_payload=payload,
        compatibility_spec=spec,
        checkpoint_path=ckpt_path,
    )
    assert promo1.activated is True

    return {
        "store": store,
        "lineage_id": lineage_id,
        "encoder": frozen_encoder,
        "preprocessor": preprocessor,
        "model_config": model_cfg,
        "checkpoint_payload": payload,
        "compatibility_spec": spec,
        "checkpoint_path": ckpt_path,
        "enc_compat": enc_compat,
        "registry": exp_reg,
        "experiment_id": exp_id,
        "all_labels": all_labels,
        "support_view": support_view,
        "eval_view": eval_view,
        "support_flow_ids": [int(x) for x in support_view.edge_traceability["flow_id"].tolist()],
        "eval_flow_ids": [int(x) for x in eval_view.edge_traceability["flow_id"].tolist()],
        "threshold": float(calib.threshold),
        "normal_cfg": NormalLabelConfig(normal_labels=("Benign",)),
    }

def test_scenario_1_and_10_successful_end_to_end_lifecycle_frozen_encoder_and_report(tmp_path: Path) -> None:
    env = _build_synthetic_graph_environment(tmp_path)
    ts = _iso_now()
    store: ModelVersionStore = env["store"]
    encoder: GraphTransformerEncoder = env["encoder"]
    init_weights = {k: v.clone() for k, v in encoder.state_dict().items()}

    report = run_continual_adaptation_lifecycle(
        store=store,
        lineage_id=env["lineage_id"],
        adaptation_request=ClassAdaptationRequest(
            class_name="Botnet",
            support_examples=_reviewed(env["support_flow_ids"]),
        ),
        eval_edge_labels=env["all_labels"],
        threshold=env["threshold"],
        normal_label_config=env["normal_cfg"],
        candidate_approval_metadata=ApprovalMetadata(
            approval_status="APPROVED",
            reviewed=True,
            approved_by="soc_lead",
            approval_timestamp=ts,
            support_flow_count=5,
        ),
        promotion_approval_record=PromotionApprovalRecord(
            lineage_id=env["lineage_id"],
            version_id="v0002",
            approval_status="APPROVED",
            reviewed=True,
            approved_by="soc_lead",
            approval_timestamp=ts,
            support_flow_count=5,
        ),
        encoder=encoder,
        preprocessor=env["preprocessor"],
        model_config=env["model_config"],
        checkpoint_payload=env["checkpoint_payload"],
        compatibility_spec=env["compatibility_spec"],
        checkpoint_path=env["checkpoint_path"],
        support_partition_view=env["support_view"],
        eval_partition_view=env["eval_view"],
        perform_rollback=True,
        rollback_target_version_id="v0001",
        rollback_authorization=RollbackAuthorizationRecord(
            lineage_id=env["lineage_id"],
            target_version_id="v0001",
            approval_status="APPROVED",
            reviewed=True,
            approved_by="incident_commander",
            approval_timestamp=_iso_now(),
            rollback_reason="Scheduled drill verifying rollback back to baseline v0001.",
        ),
        experiment_registry=env["registry"],
        experiment_id=env["experiment_id"],
        run_id="scn1_e2e",
    )

    assert report.overall_status == "SUCCEEDED"
    assert report.overall_passed is True
    assert report.active_version_initial == "v0001"
    assert report.candidate_version_id == "v0002"
    assert report.regression_decision == "APPROVE"
    assert report.approval_validation_status == "PASSED"
    assert report.active_version_after_promotion == "v0002"
    assert report.rollback_authorization_status == "PASSED"
    assert report.active_version_after_rollback == "v0001"

    assert report.integrity_checks.encoder_weights_unchanged is True
    assert report.integrity_checks.preprocessor_unchanged is True
    assert report.integrity_checks.baseline_bank_unchanged is True
    assert report.integrity_checks.candidate_bank_distinct is True
    assert report.integrity_checks.support_query_disjoint is True
    assert report.integrity_checks.approval_before_promotion is True
    assert report.integrity_checks.historical_versions_immutable is True
    assert report.integrity_checks.audit_consistent is True
    assert encoder.training is False
    assert all(not p.requires_grad for p in encoder.parameters())
    assert all(torch.equal(v, init_weights[k]) for k, v in encoder.state_dict().items())

    assert report.recovery_audit_report is not None
    assert "v0002" in report.recovery_audit_report.recoverable_versions
    assert load_active_manifest(store, env["lineage_id"]).active_version_id == "v0001"

    bad_cfg = GraphTransformerConfig(
        node_dim=env["model_config"].node_dim,
        edge_dim=env["model_config"].edge_dim,
        hidden_dim=32,
        heads=4,
    )
    rep_bad_enc = run_continual_adaptation_lifecycle(
        store=store,
        lineage_id=env["lineage_id"],
        adaptation_request=ClassAdaptationRequest(
            class_name="Botnet",
            support_examples=_reviewed(env["support_flow_ids"]),
        ),
        eval_edge_labels=env["all_labels"],
        threshold=env["threshold"],
        normal_label_config=env["normal_cfg"],
        candidate_approval_metadata=ApprovalMetadata(
            approval_status="APPROVED",
            reviewed=True,
            approved_by="soc_lead",
            approval_timestamp=ts,
            support_flow_count=5,
        ),
        promotion_approval_record=None,
        encoder=encoder,
        preprocessor=env["preprocessor"],
        model_config=bad_cfg,
        checkpoint_payload=env["checkpoint_payload"],
        compatibility_spec=env["compatibility_spec"],
        checkpoint_path=env["checkpoint_path"],
        support_partition_view=env["support_view"],
        eval_partition_view=env["eval_view"],
    )
    assert rep_bad_enc.overall_status == "FAILED"
    assert rep_bad_enc.error_code == "INCOMPATIBLE_ENCODER"
    assert load_active_manifest(store, env["lineage_id"]).active_version_id == "v0001"

    assert report.report_artifact_name is not None
    run_dir = env["registry"].get_run_dir(env["experiment_id"])
    persisted_path = run_dir / report.report_artifact_name
    assert persisted_path.is_file()
    persisted_data = json.loads(persisted_path.read_text(encoding="utf-8"))
    assert persisted_data["overall_status"] == "SUCCEEDED"
    assert persisted_data["report_artifact_name"] == report.report_artifact_name
    assert env["registry"].read_metrics(env["experiment_id"])

def test_scenario_2_and_3_insufficient_and_invalid_support(tmp_path: Path) -> None:
    env = _build_synthetic_graph_environment(tmp_path)
    ts = _iso_now()
    store: ModelVersionStore = env["store"]

    def _run_bad_support(fids: list[int], embs: ExtractedEmbeddings, reviewed: bool = True) -> Any:
        examples = _reviewed(fids, reviewed=reviewed)
        req = ClassAdaptationRequest(class_name="Botnet", support_examples=examples)
        return run_continual_adaptation_lifecycle(
            store=store,
            lineage_id=env["lineage_id"],
            adaptation_request=req,
            eval_edge_labels=env["all_labels"],
            threshold=env["threshold"],
            normal_label_config=env["normal_cfg"],
            candidate_approval_metadata=ApprovalMetadata(
                approval_status="APPROVED",
                reviewed=True,
                approved_by="soc_lead",
                approval_timestamp=ts,
                support_flow_count=max(len(fids), 5),
            ),
            promotion_approval_record=None,
            encoder=env["encoder"],
            preprocessor=env["preprocessor"],
            support_embeddings=embs,
            eval_partition_view=env["eval_view"],
        )

    valid_sup_embs = extract_partition_embeddings(
        partition_view=env["support_view"],
        preprocessor=env["preprocessor"],
        encoder=env["encoder"],
    )

    rep_four = _run_bad_support(env["support_flow_ids"][:4], valid_sup_embs)
    assert rep_four.overall_status == "FAILED"
    assert rep_four.error_code == "INSUFFICIENT_SUPPORT_FLOWS"
    assert rep_four.promotion_result is None
    assert load_active_manifest(store, env["lineage_id"]).active_version_id == "v0001"

    f0 = env["support_flow_ids"][0]
    rep_dup = _run_bad_support([f0, f0, env["support_flow_ids"][1], env["support_flow_ids"][2], env["support_flow_ids"][3]], valid_sup_embs)
    assert rep_dup.overall_status == "FAILED"
    assert rep_dup.error_code == "DUPLICATE_SUPPORT_FLOW_IDS"

    rep_unrev = _run_bad_support(env["support_flow_ids"], valid_sup_embs, reviewed=False)
    assert rep_unrev.overall_status == "FAILED"
    assert rep_unrev.error_code == "UNREVIEWED_SUPPORT_EXAMPLE"

    rep_missing_emb = _run_bad_support([9001, 9002, 9003, 9004, 9005], valid_sup_embs)
    assert rep_missing_emb.overall_status == "FAILED"
    assert rep_missing_emb.error_code == "MISSING_SUPPORT_EMBEDDINGS"

    zero_embs = _make_extracted([torch.zeros(64, dtype=torch.float32) for _ in range(5)], env["support_flow_ids"])
    rep_zero = _run_bad_support(env["support_flow_ids"], zero_embs)
    assert rep_zero.overall_status == "FAILED"
    assert rep_zero.error_code == "ZERO_NORM_SUPPORT_EMBEDDING"
    assert rep_zero.promotion_result is None
    assert load_active_manifest(store, env["lineage_id"]).active_version_id == "v0001"

def test_scenario_4_5_6_7_regression_approval_and_promotion_blocks(tmp_path: Path) -> None:
    store = ModelVersionStore(base_dir=tmp_path / "versions")
    ts = _iso_now()
    edges = (*NUMERIC_FEATURE_COLUMNS, "protocol_TCP", "protocol___UNKNOWN__")
    enc_compat = EncoderCompatibilityMetadata(
        encoder_experiment_id="exp_synth",
        checkpoint_filename="best.pt",
        checkpoint_sha256="a" * 64,
        embedding_dim=64,
        hidden_dim=64,
        edge_hidden_dim=64,
        proj_dim=64,
        num_layers=2,
        heads=4,
        node_feature_names=NODE_FEATURE_COLUMNS,
        edge_feature_names=edges,
        node_dim=len(NODE_FEATURE_COLUMNS),
        edge_dim=len(edges),
        zero_day_protocol="strict_unseen",
        frozen=True,
    )
    base_bank = build_known_prototype_bank(torch.stack([_unit_vec(0), _unit_vec(1)], dim=0), ["Benign", "DoS"])
    sid1, _, _ = store.prepare_staged_candidate(
        lineage=ModelLineageMetadata(
            lineage_id="lin_gate",
            base_experiment_id="exp_synth",
            zero_day_protocol="strict_unseen",
            dataset_id=1,
            created_at=ts,
        ),
        version=VersionMetadata(
            version_id="v0001",
            version_number=1,
            adaptation_mode="initial_baseline",
            created_at=ts,
        ),
        encoder_compatibility=enc_compat,
        prototype_bank=base_bank,
        approval=ApprovalMetadata(
            approval_status="APPROVED",
            reviewed=True,
            approved_by="sec_architect",
            approval_timestamp=ts,
            support_flow_count=20,
        ),
        regression_evaluation=RegressionEvaluationReference(evaluated=False, decision="NOT_APPLICABLE", passed=True),
        staging_id="v1",
    )
    assert (
        promote_staged_candidate(
            store=store,
            lineage_id="lin_gate",
            staging_id=sid1,
            approval_record=PromotionApprovalRecord(
                lineage_id="lin_gate",
                version_id="v0001",
                approval_status="APPROVED",
                reviewed=True,
                approved_by="sec_architect",
                approval_timestamp=ts,
                support_flow_count=20,
            ),
        ).activated
        is True
    )

    sup_fids = [1, 2, 3, 4, 5]
    normal_cfg = NormalLabelConfig(normal_labels=("Benign",))

    bad_sup = _make_extracted([_unit_vec(0, second_idx=5, cos_primary=0.90) for _ in range(5)], sup_fids)
    bad_eval = _make_extracted(
        [_unit_vec(0), _unit_vec(0, second_idx=5, cos_primary=0.75), _unit_vec(1), _unit_vec(9)],
        [10, 11, 12, 13],
    )
    rep_rej = run_continual_adaptation_lifecycle(
        store=store,
        lineage_id="lin_gate",
        adaptation_request=ClassAdaptationRequest(class_name="Botnet", support_examples=_reviewed(sup_fids)),
        eval_edge_labels=_make_labels([(10, "Benign"), (11, "Benign"), (12, "DoS"), (13, "Botnet")]),
        threshold=0.5,
        normal_label_config=normal_cfg,
        candidate_approval_metadata=ApprovalMetadata(
            approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
        ),
        promotion_approval_record=PromotionApprovalRecord(
            lineage_id="lin_gate", version_id="v0002", approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
        ),
        support_embeddings=bad_sup,
        evaluation_embeddings=bad_eval,
    )
    assert rep_rej.overall_status == "REJECTED"
    assert rep_rej.regression_decision == "REJECT"
    assert rep_rej.error_code == "REGRESSION_GATE_REJECTED"
    assert rep_rej.promotion_result is None
    assert load_active_manifest(store, "lin_gate").active_version_id == "v0001"

    good_sup = _make_extracted([_unit_vec(5) for _ in range(5)], sup_fids)
    inc_eval = _make_extracted([_unit_vec(0), _unit_vec(1)], [10, 11])
    rep_inc = run_continual_adaptation_lifecycle(
        store=store,
        lineage_id="lin_gate",
        adaptation_request=ClassAdaptationRequest(class_name="Botnet", support_examples=_reviewed(sup_fids)),
        eval_edge_labels=_make_labels([(10, "Benign"), (11, "DoS")]),
        threshold=0.5,
        normal_label_config=normal_cfg,
        candidate_approval_metadata=ApprovalMetadata(
            approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
        ),
        promotion_approval_record=PromotionApprovalRecord(
            lineage_id="lin_gate", version_id="v0002", approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
        ),
        support_embeddings=good_sup,
        evaluation_embeddings=inc_eval,
    )
    assert rep_inc.overall_status == "REJECTED"
    assert rep_inc.regression_decision == "INCONCLUSIVE"
    assert rep_inc.error_code == "REGRESSION_GATE_INCONCLUSIVE"
    assert rep_inc.promotion_result is None

    good_eval = _make_extracted([_unit_vec(0), _unit_vec(1), _unit_vec(5)], [10, 11, 12])
    good_labels = _make_labels([(10, "Benign"), (11, "DoS"), (12, "Botnet")])

    rep_pend = run_continual_adaptation_lifecycle(
        store=store,
        lineage_id="lin_gate",
        adaptation_request=ClassAdaptationRequest(class_name="Botnet", support_examples=_reviewed(sup_fids)),
        eval_edge_labels=good_labels,
        threshold=0.5,
        normal_label_config=normal_cfg,
        candidate_approval_metadata=ApprovalMetadata(approval_status="PENDING", reviewed=False, support_flow_count=5),
        promotion_approval_record=PromotionApprovalRecord(
            lineage_id="lin_gate", version_id="v0002", approval_status="PENDING", reviewed=False, support_flow_count=5
        ),
        support_embeddings=good_sup,
        evaluation_embeddings=good_eval,
        staging_id="scn6_pend",
    )
    assert rep_pend.overall_status == "FAILED"
    assert rep_pend.approval_validation_status == "FAILED"
    assert rep_pend.approval_error_code == "UNAPPROVED_CANDIDATE"
    assert load_active_manifest(store, "lin_gate").active_version_id == "v0001"

    rep_wrong_ver = run_continual_adaptation_lifecycle(
        store=store,
        lineage_id="lin_gate",
        adaptation_request=ClassAdaptationRequest(class_name="Botnet", support_examples=_reviewed(sup_fids)),
        eval_edge_labels=good_labels,
        threshold=0.5,
        normal_label_config=normal_cfg,
        candidate_approval_metadata=ApprovalMetadata(
            approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
        ),
        promotion_approval_record=PromotionApprovalRecord(
            lineage_id="lin_gate", version_id="v0099", approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
        ),
        support_embeddings=good_sup,
        evaluation_embeddings=good_eval,
        staging_id="scn6_wrongv",
    )
    assert rep_wrong_ver.overall_status == "FAILED"
    assert rep_wrong_ver.approval_error_code == "APPROVAL_TARGET_MISMATCH"

    orig_prepare = store.prepare_staged_candidate

    def _corrupting_prepare(*args: Any, **kwargs: Any) -> Any:
        sid, spath, man = orig_prepare(*args, **kwargs)
        pfile = spath / PROTOTYPE_BANK_FILENAME
        pfile.write_bytes(pfile.read_bytes()[:-2])
        return sid, spath, man

    store.prepare_staged_candidate = _corrupting_prepare
    try:
        rep_corrupt = run_continual_adaptation_lifecycle(
            store=store,
            lineage_id="lin_gate",
            adaptation_request=ClassAdaptationRequest(class_name="Botnet", support_examples=_reviewed(sup_fids)),
            eval_edge_labels=good_labels,
            threshold=0.5,
            normal_label_config=normal_cfg,
            candidate_approval_metadata=ApprovalMetadata(
                approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
            ),
            promotion_approval_record=PromotionApprovalRecord(
                lineage_id="lin_gate", version_id="v0002", approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
            ),
            support_embeddings=good_sup,
            evaluation_embeddings=good_eval,
            staging_id="scn7_corrupt",
        )
    finally:
        store.prepare_staged_candidate = orig_prepare

    assert rep_corrupt.overall_status == "FAILED"
    assert rep_corrupt.error_code == "ARTIFACT_INTEGRITY_MISMATCH"
    assert load_active_manifest(store, "lin_gate").active_version_id == "v0001"

    lock_file = store.resolve_lineage_dir("lin_gate") / PROMOTION_LOCK_FILENAME
    import os
    import sys

    fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if os.fstat(fd).st_size == 0:
            os.write(fd, b"0")
        os.lseek(fd, 0, os.SEEK_SET)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

        rep_locked = run_continual_adaptation_lifecycle(
            store=store,
            lineage_id="lin_gate",
            adaptation_request=ClassAdaptationRequest(class_name="Botnet", support_examples=_reviewed(sup_fids)),
            eval_edge_labels=good_labels,
            threshold=0.5,
            normal_label_config=normal_cfg,
            candidate_approval_metadata=ApprovalMetadata(
                approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
            ),
            promotion_approval_record=PromotionApprovalRecord(
                lineage_id="lin_gate", version_id="v0002", approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
            ),
            support_embeddings=good_sup,
            evaluation_embeddings=good_eval,
            staging_id="scn7_locked",
        )
    finally:
        os.lseek(fd, 0, os.SEEK_SET)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    assert rep_locked.overall_status == "FAILED"
    assert rep_locked.error_code == "PROMOTION_LOCK_CONTENTION"
    assert load_active_manifest(store, "lin_gate").active_version_id == "v0001"

    def _colliding_prepare(*args: Any, **kwargs: Any) -> Any:
        sid, spath, man = orig_prepare(*args, **kwargs)
        (store.resolve_lineage_dir("lin_gate") / "v0002").mkdir(parents=True, exist_ok=True)
        return sid, spath, man

    store.prepare_staged_candidate = _colliding_prepare
    try:
        rep_collision = run_continual_adaptation_lifecycle(
            store=store,
            lineage_id="lin_gate",
            adaptation_request=ClassAdaptationRequest(class_name="Botnet", support_examples=_reviewed(sup_fids)),
            eval_edge_labels=good_labels,
            threshold=0.5,
            normal_label_config=normal_cfg,
            candidate_approval_metadata=ApprovalMetadata(
                approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
            ),
            promotion_approval_record=PromotionApprovalRecord(
                lineage_id="lin_gate", version_id="v0002", approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
            ),
            support_embeddings=good_sup,
            evaluation_embeddings=good_eval,
            staging_id="scn7_collision",
        )
    finally:
        store.prepare_staged_candidate = orig_prepare

    assert rep_collision.overall_status == "FAILED"
    assert rep_collision.error_code == "VERSION_ALREADY_EXISTS"
    assert load_active_manifest(store, "lin_gate").active_version_id == "v0001"

def test_scenario_8_9_11_12_repeated_lifecycle_rollback_failures_recovery_and_audit(tmp_path: Path) -> None:
    store = ModelVersionStore(base_dir=tmp_path / "versions")
    exp_reg = ExperimentRegistry(base_dir=tmp_path / "experiments")
    ts = _iso_now()
    edges = (*NUMERIC_FEATURE_COLUMNS, "protocol_TCP", "protocol___UNKNOWN__")
    enc_compat = EncoderCompatibilityMetadata(
        encoder_experiment_id="exp_rep_01",
        checkpoint_filename="best.pt",
        checkpoint_sha256="a" * 64,
        embedding_dim=64,
        hidden_dim=64,
        edge_hidden_dim=64,
        proj_dim=64,
        num_layers=2,
        heads=4,
        node_feature_names=NODE_FEATURE_COLUMNS,
        edge_feature_names=edges,
        node_dim=len(NODE_FEATURE_COLUMNS),
        edge_dim=len(edges),
        zero_day_protocol="strict_unseen",
        frozen=True,
    )
    exp_cfg = ExperimentConfig(
        experiment_name="m345_repeated",
        seed=42,
        dataset_id=1,
        graph_id=1,
        zero_day_protocol="strict_unseen",
        split_seed=42,
        withheld_attack_classes=["Botnet", "Scanner"],
    )
    schema = FeatureSchemaMetadata(
        node_feature_names=list(NODE_FEATURE_COLUMNS),
        edge_feature_names=list(edges),
        node_dim=len(NODE_FEATURE_COLUMNS),
        edge_dim=len(edges),
        scaler_type="standard",
        protocol_categories=["TCP", "__UNKNOWN__"],
        fitted_edge_count=50,
        fitted_node_count=5,
    )
    exp_id = exp_reg.create_experiment(exp_cfg, feature_schema=schema, experiment_id="exp_rep_01")
    model_cfg = GraphTransformerConfig(node_dim=len(NODE_FEATURE_COLUMNS), edge_dim=len(edges))
    encoder = GraphTransformerEncoder(model_cfg)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    base_bank = build_known_prototype_bank(torch.stack([_unit_vec(0), _unit_vec(1)], dim=0), ["Benign", "DoS"])
    sid1, _, _ = store.prepare_staged_candidate(
        lineage=ModelLineageMetadata(
            lineage_id="lin_multi",
            base_experiment_id="exp_rep_01",
            zero_day_protocol="strict_unseen",
            dataset_id=1,
            created_at=ts,
        ),
        version=VersionMetadata(
            version_id="v0001",
            version_number=1,
            adaptation_mode="initial_baseline",
            created_at=ts,
        ),
        encoder_compatibility=enc_compat,
        prototype_bank=base_bank,
        approval=ApprovalMetadata(
            approval_status="APPROVED",
            reviewed=True,
            approved_by="sec_architect",
            approval_timestamp=ts,
            support_flow_count=20,
        ),
        regression_evaluation=RegressionEvaluationReference(evaluated=False, decision="NOT_APPLICABLE", passed=True),
        staging_id="init_v1",
    )
    assert (
        promote_staged_candidate(
            store=store,
            lineage_id="lin_multi",
            staging_id=sid1,
            approval_record=PromotionApprovalRecord(
                lineage_id="lin_multi",
                version_id="v0001",
                approval_status="APPROVED",
                reviewed=True,
                approved_by="sec_architect",
                approval_timestamp=ts,
                support_flow_count=20,
            ),
        ).activated
        is True
    )

    normal_cfg = NormalLabelConfig(normal_labels=("Benign",))
    step1 = ContinualStepSpec(
        adaptation_request=ClassAdaptationRequest(class_name="Botnet", support_examples=_reviewed([1, 2, 3, 4, 5])),
        support_embeddings=_make_extracted([_unit_vec(5) for _ in range(5)], [1, 2, 3, 4, 5]),
        evaluation_embeddings=_make_extracted([_unit_vec(0), _unit_vec(1), _unit_vec(5)], [100, 101, 102]),
        eval_edge_labels=_make_labels([(100, "Benign"), (101, "DoS"), (102, "Botnet")]),
        candidate_approval_metadata=ApprovalMetadata(
            approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
        ),
        promotion_approval_record=PromotionApprovalRecord(
            lineage_id="lin_multi", version_id="v0002", approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
        ),
        threshold=0.5,
        normal_label_config=normal_cfg,
    )
    step2 = ContinualStepSpec(
        adaptation_request=ClassAdaptationRequest(class_name="Scanner", support_examples=_reviewed([11, 12, 13, 14, 15])),
        support_embeddings=_make_extracted([_unit_vec(6) for _ in range(5)], [11, 12, 13, 14, 15]),
        evaluation_embeddings=_make_extracted([_unit_vec(0), _unit_vec(1), _unit_vec(6)], [200, 201, 202]),
        eval_edge_labels=_make_labels([(200, "Benign"), (201, "DoS"), (202, "Scanner")]),
        candidate_approval_metadata=ApprovalMetadata(
            approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
        ),
        promotion_approval_record=PromotionApprovalRecord(
            lineage_id="lin_multi", version_id="v0003", approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
        ),
        threshold=0.5,
        normal_label_config=normal_cfg,
        gate_config=RegressionGateConfig(allow_unadapted_unknown_queries=True),
    )

    rep_multi = run_repeated_continual_lifecycle(
        store=store,
        lineage_id="lin_multi",
        steps=(step1, step2),
        encoder=encoder,
        model_config=model_cfg,
        regression_baseline_version_id="v0001",
        rollback_target_version_id="v0002",
        rollback_authorization=RollbackAuthorizationRecord(
            lineage_id="lin_multi",
            target_version_id="v0002",
            approval_status="APPROVED",
            reviewed=True,
            approved_by="incident_commander",
            approval_timestamp=_iso_now(),
            rollback_reason="Revert Scanner addition while retaining verified Botnet class in v0002.",
        ),
        experiment_registry=exp_reg,
        experiment_id=exp_id,
        run_id="scn11_multi",
    )
    assert rep_multi.all_steps_passed is True
    assert rep_multi.added_classes == ("Botnet", "Scanner")
    assert rep_multi.active_version_after_promotions == "v0003"
    assert rep_multi.final_active_version == "v0002"
    assert rep_multi.encoder_weights_unchanged is True
    assert rep_multi.report_artifact_name is not None

    _, active_bank_v2 = store.load_verified_version("lin_multi", "v0002")
    assert active_bank_v2.class_names == ("Benign", "DoS", "Botnet")
    assert torch.equal(active_bank_v2.prototypes[:2], base_bank.prototypes)

    v4_dir = store.resolve_lineage_dir("lin_multi") / "v0004"
    shutil.copytree(store.resolve_version_dir("lin_multi", "v0003"), v4_dir)
    (v4_dir / PROTOTYPE_BANK_FILENAME).unlink()

    v5_bank = PrototypeBank(
        class_names=("Benign", "DoS", "Botnet", "Scanner", "Phish"),
        prototypes=torch.eye(64, dtype=torch.float32)[:5],
        support_counts={"Benign": 10, "DoS": 10, "Botnet": 5, "Scanner": 5, "Phish": 5},
        known_classes=("Benign", "DoS"),
        novel_classes=("Botnet", "Scanner", "Phish"),
        embedding_dim=64,
    )
    store.create_immutable_version(
        lineage=ModelLineageMetadata(
            lineage_id="lin_multi", base_experiment_id="exp_rep_01", zero_day_protocol="strict_unseen", dataset_id=1, created_at=ts
        ),
        version=VersionMetadata(
            version_id="v0005", version_number=5, parent_version_id="v0004", adaptation_mode="incremental_prototype", added_class_name="Phish", added_class_id=4, created_at=ts
        ),
        encoder_compatibility=enc_compat,
        prototype_bank=v5_bank,
        class_registry=(
            RegisteredClassEntry(0, "Benign", "benign", "known", 10, 0),
            RegisteredClassEntry(1, "DoS", "dos", "known", 10, 1),
            RegisteredClassEntry(2, "Botnet", "botnet", "novel", 5, 2, (1, 2, 3, 4, 5)),
            RegisteredClassEntry(3, "Scanner", "scanner", "novel", 5, 3, (11, 12, 13, 14, 15)),
            RegisteredClassEntry(4, "Phish", "phish", "novel", 5, 4, (21, 22, 23, 24, 25)),
        ),
        approval=ApprovalMetadata(approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5),
        regression_evaluation=RegressionEvaluationReference(evaluated=True, decision="APPROVE", passed=True),
        regression_report_payload={"decision": "APPROVE", "passed": True, "new_class_name": "Phish"},
    )

    rec_audit = audit_inactive_versions(store=store, lineage_id="lin_multi")
    by_id = {item.version_id: item for item in rec_audit.inactive_versions}
    assert by_id["v0001"].classification == "historical_inactive"
    assert by_id["v0003"].classification == "interrupted_promotion_candidate"
    assert by_id["v0004"].classification == "corrupt_unrecoverable"
    assert by_id["v0005"].classification == "uncertain_provenance"
    assert load_active_manifest(store, "lin_multi").active_version_id == "v0002"

    step3_fids = [31, 32, 33, 34, 35]
    assert store.next_version_id("lin_multi") == "v0006"

    rep_rb_fail = run_continual_adaptation_lifecycle(
        store=store,
        lineage_id="lin_multi",
        adaptation_request=ClassAdaptationRequest(class_name="Exfil", support_examples=_reviewed(step3_fids)),
        eval_edge_labels=_make_labels([(300, "Benign"), (301, "DoS"), (302, "Exfil")]),
        threshold=0.5,
        normal_label_config=normal_cfg,
        candidate_approval_metadata=ApprovalMetadata(
            approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
        ),
        promotion_approval_record=PromotionApprovalRecord(
            lineage_id="lin_multi", version_id="v0006", approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
        ),
        support_embeddings=_make_extracted([_unit_vec(7) for _ in range(5)], step3_fids),
        evaluation_embeddings=_make_extracted([_unit_vec(0), _unit_vec(1), _unit_vec(7)], [300, 301, 302]),
        regression_baseline_version_id="v0001",
        perform_rollback=True,
        rollback_target_version_id="v0002",
        rollback_authorization=RollbackAuthorizationRecord(
            lineage_id="lin_multi",
            target_version_id="v0002",
            approval_status="PENDING",
            reviewed=False,
            approved_by="",
            approval_timestamp="",
            rollback_reason="",
        ),
    )
    assert rep_rb_fail.overall_status == "FAILED"
    assert rep_rb_fail.error_code == "ROLLBACK_UNAUTHORIZED"
    assert rep_rb_fail.active_version_after_promotion == "v0006"
    assert rep_rb_fail.active_version_after_rollback == "v0006"
    assert rep_rb_fail.audit_consistency_verified is True

    import app.ml.model_rollback as rb_mod

    orig_audit = rb_mod._append_audit_record_atomically

    def _fail_audit_write(lp: Path, rec: RollbackAuditRecord) -> tuple[bool, str | None, str | None]:
        return False, "AUDIT_WRITE_FAILED", "Simulated disk full on audit write"

    rb_mod._append_audit_record_atomically = _fail_audit_write
    try:
        step4_fids = [41, 42, 43, 44, 45]
        rep_audit_fail = run_continual_adaptation_lifecycle(
            store=store,
            lineage_id="lin_multi",
            adaptation_request=ClassAdaptationRequest(class_name="Backdoor", support_examples=_reviewed(step4_fids)),
            eval_edge_labels=_make_labels([(400, "Benign"), (401, "DoS"), (402, "Backdoor")]),
            threshold=0.5,
            normal_label_config=normal_cfg,
            candidate_approval_metadata=ApprovalMetadata(
                approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
            ),
            promotion_approval_record=PromotionApprovalRecord(
                lineage_id="lin_multi", version_id="v0007", approval_status="APPROVED", reviewed=True, approved_by="soc_lead", approval_timestamp=ts, support_flow_count=5
            ),
            support_embeddings=_make_extracted([_unit_vec(8) for _ in range(5)], step4_fids),
            evaluation_embeddings=_make_extracted([_unit_vec(0), _unit_vec(1), _unit_vec(8)], [400, 401, 402]),
            regression_baseline_version_id="v0001",
            perform_rollback=True,
            rollback_target_version_id="v0006",
            rollback_authorization=RollbackAuthorizationRecord(
                lineage_id="lin_multi",
                target_version_id="v0006",
                approval_status="APPROVED",
                reviewed=True,
                approved_by="incident_commander",
                approval_timestamp=_iso_now(),
                rollback_reason="Rollback to v0006 while testing audit failure isolation.",
            ),
        )
    finally:
        rb_mod._append_audit_record_atomically = orig_audit

    assert rep_audit_fail.rollback_result is not None
    assert rep_audit_fail.rollback_result.restored is True
    assert rep_audit_fail.active_version_after_rollback == "v0006"
    assert rep_audit_fail.audit_consistency_verified is False
    assert rep_audit_fail.overall_passed is False
    assert rep_audit_fail.error_code == "AUDIT_WRITE_FAILED"
    assert load_active_manifest(store, "lin_multi").active_version_id == "v0006"

    res_rec = activate_recovered_version(
        store=store,
        lineage_id="lin_multi",
        target_version_id="v0007",
        authorization=RecoveryAuthorizationRecord(
            lineage_id="lin_multi",
            target_version_id="v0007",
            approval_status="APPROVED",
            reviewed=True,
            approved_by="sec_architect",
            approval_timestamp=_iso_now(),
            recovery_reason="Re-activate verified v0007 after audit test.",
        ),
    )
    assert res_rec.restored is True
    assert load_active_manifest(store, "lin_multi").active_version_id == "v0007"
