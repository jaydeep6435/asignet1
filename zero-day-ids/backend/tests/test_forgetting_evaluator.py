
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch

from app.core.exceptions import AppException
from app.ml.continual_contracts import (
    ClassAdaptationRequest,
    RegressionGateConfig,
    ReviewedSupportExample,
)
from app.ml.embedding_extractor import ExtractedEmbeddings, extract_edge_embeddings
from app.ml.few_shot_episodes import NormalLabelConfig
from app.ml.forgetting_evaluator import evaluate_forgetting_and_regression
from app.ml.graph_dataset import NODE_FEATURE_COLUMNS, EdgeLabels, PreparedGraphDataset
from app.ml.graph_transformer import GraphTransformerConfig, GraphTransformerEncoder
from app.ml.incremental_adapter import (
    add_confirmed_attack_class,
    initialize_class_registry,
)
from app.ml.prototype_classifier import build_known_prototype_bank
from app.ml.pyg_adapter import prepare_pyg_bundle
from app.services.preprocessing_service import NUMERIC_FEATURE_COLUMNS


def _vec(primary_idx: int, second_idx: int = 10, cos_primary: float = 1.0, dim: int = 64) -> torch.Tensor:
    v = torch.zeros(dim, dtype=torch.float32)
    v[primary_idx] = float(cos_primary)
    v[second_idx] = math.sqrt(max(0.0, 1.0 - cos_primary * cos_primary))
    return v

def _reviewed(fids: list[int]) -> tuple[ReviewedSupportExample, ...]:
    return tuple(
        ReviewedSupportExample(flow_id=fid, reviewed=True, approved_by="soc_lead")
        for fid in fids
    )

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

def test_regression_gates_pass_determinism_identity_and_immutability() -> None:
    base_bank = build_known_prototype_bank(
        torch.stack([_vec(0), _vec(1)], dim=0),
        ["Benign", "DoS"],
    )
    base_protos_before = base_bank.prototypes.clone()

    support_embs = _make_extracted([_vec(5) for _ in range(5)], [1, 2, 3, 4, 5])
    req = ClassAdaptationRequest(class_name="NewWorm", support_examples=_reviewed([1, 2, 3, 4, 5]))
    update_res = add_confirmed_attack_class(
        existing_bank=base_bank,
        request=req,
        support_embeddings=support_embs,
    )
    cand_bank = update_res.updated_bank
    cand_protos_before = cand_bank.prototypes.clone()

    eval_pairs = [
        (100, "Benign"),
        (101, "Benign"),
        (102, "Benign"),
        (103, "DoS"),
        (104, "DoS"),
        (105, "DoS"),
        (106, "NewWorm"),
        (107, "NewWorm"),
    ]
    eval_embs = _make_extracted(
        [_vec(0), _vec(0), _vec(0), _vec(1), _vec(1), _vec(1), _vec(5), _vec(5)],
        [fid for fid, _ in eval_pairs],
    )
    labels = _make_labels(eval_pairs)
    normal_cfg = NormalLabelConfig(normal_labels=("Benign",))

    rep_a = evaluate_forgetting_and_regression(
        baseline_bank=base_bank,
        candidate_bank=cand_bank,
        new_class_name="NewWorm",
        evaluation_embeddings=eval_embs,
        edge_labels=labels,
        threshold=0.5,
        normal_label_config=normal_cfg,
        update_result=update_res,
    )
    rep_b = evaluate_forgetting_and_regression(
        baseline_bank=base_bank,
        candidate_bank=cand_bank,
        new_class_name="NewWorm",
        evaluation_embeddings=eval_embs,
        edge_labels=labels,
        threshold=0.5,
        normal_label_config=normal_cfg,
        update_result=update_res,
    )

    assert rep_a == rep_b
    assert rep_a.decision == "APPROVE"
    assert rep_a.passed is True
    assert rep_a.failure_reasons == ()
    assert rep_a.evaluation_flow_ids == (100, 101, 102, 103, 104, 105, 106, 107)
    assert rep_a.metric_deltas["old_macro_f1_drop"] == pytest.approx(0.0)
    assert rep_a.metric_deltas["benign_attack_increase"] == pytest.approx(0.0)
    assert rep_a.metric_deltas["new_class_recall"] == pytest.approx(1.0)
    assert rep_a.forgetting_analysis.recall_decreased_classes == ()
    assert rep_a.forgetting_analysis.normal_traffic_regressed is False

    assert torch.equal(base_bank.prototypes, base_protos_before)
    assert torch.equal(cand_bank.prototypes, cand_protos_before)

def test_old_macro_f1_drop_benign_attack_increase_and_forgetting_analysis() -> None:
    base_bank = build_known_prototype_bank(
        torch.stack([_vec(0), _vec(1)], dim=0),
        ["Benign", "DoS"],
    )
    cand_proto_vec = _vec(0, second_idx=5, cos_primary=0.90)
    cand_embs = _make_extracted([cand_proto_vec for _ in range(5)], [1, 2, 3, 4, 5])
    cand_update = add_confirmed_attack_class(
        existing_bank=base_bank,
        request=ClassAdaptationRequest(class_name="Botnet", support_examples=_reviewed([1, 2, 3, 4, 5])),
        support_embeddings=cand_embs,
    )
    cand_bank = cand_update.updated_bank

    borderline_benign = _vec(0, second_idx=5, cos_primary=0.75)
    eval_pairs = [
        (10, "Benign"),
        (11, "Benign"),
        (12, "DoS"),
        (13, "DoS"),
        (14, "Botnet"),
    ]
    eval_embs = _make_extracted(
        [_vec(0), borderline_benign, _vec(1), _vec(1), _vec(9)],
        [fid for fid, _ in eval_pairs],
    )
    labels = _make_labels(eval_pairs)

    report = evaluate_forgetting_and_regression(
        baseline_bank=base_bank,
        candidate_bank=cand_bank,
        new_class_name="Botnet",
        evaluation_embeddings=eval_embs,
        edge_labels=labels,
        threshold=0.5,
        normal_label_config=NormalLabelConfig(normal_labels=("Benign",)),
        update_result=cand_update,
    )

    assert report.decision == "REJECT"
    assert report.passed is False
    assert len(report.gate_results) == 3
    assert all(g.status == "FAIL" for g in report.gate_results)
    assert len(report.failure_reasons) == 3
    assert report.metric_deltas["old_macro_f1_drop"] > 0.02
    assert report.metric_deltas["benign_attack_increase"] > 0.01
    assert report.candidate_metrics.new_class_recall == pytest.approx(0.0)

    assert "Benign" in report.forgetting_analysis.recall_decreased_classes
    assert "Benign" in report.forgetting_analysis.f1_decreased_classes
    assert report.forgetting_analysis.normal_traffic_regressed is True

def test_single_gate_failures_new_class_recall_only_and_benign_only() -> None:
    base_bank = build_known_prototype_bank(
        torch.stack([_vec(0), _vec(1)], dim=0),
        ["Benign", "DoS"],
    )
    cand_update = add_confirmed_attack_class(
        existing_bank=base_bank,
        request=ClassAdaptationRequest(class_name="Scanner", support_examples=_reviewed([1, 2, 3, 4, 5])),
        support_embeddings=_make_extracted([_vec(5) for _ in range(5)], [1, 2, 3, 4, 5]),
    )
    cand_bank = cand_update.updated_bank

    eval_pairs = [
        (10, "Benign"),
        (11, "DoS"),
        (12, "Scanner"),
        (13, "Scanner"),
        (14, "Scanner"),
    ]
    eval_embs = _make_extracted(
        [_vec(0), _vec(1), _vec(5), _vec(9), _vec(9)],
        [fid for fid, _ in eval_pairs],
    )
    report = evaluate_forgetting_and_regression(
        baseline_bank=base_bank,
        candidate_bank=cand_bank,
        new_class_name="Scanner",
        evaluation_embeddings=eval_embs,
        edge_labels=_make_labels(eval_pairs),
        threshold=0.5,
        normal_label_config=NormalLabelConfig(normal_labels=("Benign",)),
        update_result=cand_update,
    )
    assert report.decision == "REJECT"
    statuses = {g.gate_name: g.status for g in report.gate_results}
    assert statuses["old_macro_f1_retention"] == "PASS"
    assert statuses["benign_as_attack_control"] == "PASS"
    assert statuses["new_class_recognition"] == "FAIL"

def test_undefined_required_metrics_and_single_class_return_inconclusive() -> None:
    base_bank = build_known_prototype_bank(
        torch.stack([_vec(0), _vec(1)], dim=0),
        ["Benign", "DoS"],
    )
    cand_update = add_confirmed_attack_class(
        existing_bank=base_bank,
        request=ClassAdaptationRequest(class_name="NewAttack", support_examples=_reviewed([1, 2, 3, 4, 5])),
        support_embeddings=_make_extracted([_vec(5) for _ in range(5)], [1, 2, 3, 4, 5]),
    )
    cand_bank = cand_update.updated_bank

    eval_embs = _make_extracted([_vec(0), _vec(0)], [10, 11])
    labels = _make_labels([(10, "Benign"), (11, "Benign")])

    report = evaluate_forgetting_and_regression(
        baseline_bank=base_bank,
        candidate_bank=cand_bank,
        new_class_name="NewAttack",
        evaluation_embeddings=eval_embs,
        edge_labels=labels,
        threshold=0.5,
        normal_label_config=NormalLabelConfig(normal_labels=("Benign",)),
        update_result=cand_update,
    )
    assert report.decision == "INCONCLUSIVE"
    assert report.passed is False
    assert report.candidate_metrics.new_class_recall is None
    assert "candidate.new_class_recall" in report.undefined_reasons
    assert any(g.status == "INCONCLUSIVE" for g in report.gate_results)

def test_overlap_incompatible_mappings_and_frozen_encoder_unchanged() -> None:
    base_bank = build_known_prototype_bank(
        torch.stack([_vec(0), _vec(1)], dim=0),
        ["Benign", "DoS"],
    )
    cand_update = add_confirmed_attack_class(
        existing_bank=base_bank,
        request=ClassAdaptationRequest(class_name="NewAttack", support_examples=_reviewed([1, 2, 3, 4, 5])),
        support_embeddings=_make_extracted([_vec(5) for _ in range(5)], [1, 2, 3, 4, 5]),
    )
    cand_bank = cand_update.updated_bank

    eval_overlap = _make_extracted([_vec(0), _vec(5)], [5, 100])
    with pytest.raises(AppException) as exc_ov:
        evaluate_forgetting_and_regression(
            baseline_bank=base_bank,
            candidate_bank=cand_bank,
            new_class_name="NewAttack",
            evaluation_embeddings=eval_overlap,
            edge_labels=_make_labels([(5, "Benign"), (100, "NewAttack")]),
            threshold=0.5,
            normal_label_config=NormalLabelConfig(normal_labels=("Benign",)),
            support_flow_ids=(1, 2, 3, 4, 5),
            update_result=cand_update,
        )
    assert exc_ov.value.error_code == "SUPPORT_QUERY_OVERLAP"

    eval_clean = _make_extracted([_vec(0), _vec(5)], [100, 101])
    with pytest.raises(AppException) as exc_map:
        evaluate_forgetting_and_regression(
            baseline_bank=base_bank,
            candidate_bank=cand_bank,
            new_class_name="NewAttack",
            evaluation_embeddings=eval_clean,
            edge_labels=_make_labels([(100, "Benign"), (101, "UnknownMappingClass")]),
            threshold=0.5,
            normal_label_config=NormalLabelConfig(normal_labels=("Benign",)),
            update_result=cand_update,
        )
    assert exc_map.value.error_code == "INCOMPATIBLE_CLASS_MAPPING"

    bad_base = build_known_prototype_bank(
        torch.stack([_vec(9), _vec(1)], dim=0),
        ["Benign", "DoS"],
    )
    bad_update = add_confirmed_attack_class(
        existing_bank=bad_base,
        request=ClassAdaptationRequest(class_name="NewAttack", support_examples=_reviewed([1, 2, 3, 4, 5])),
        support_embeddings=_make_extracted([_vec(5) for _ in range(5)], [1, 2, 3, 4, 5]),
    )
    with pytest.raises(AppException) as exc_bank:
        evaluate_forgetting_and_regression(
            baseline_bank=base_bank,
            candidate_bank=bad_update.updated_bank,
            new_class_name="NewAttack",
            evaluation_embeddings=eval_clean,
            edge_labels=_make_labels([(100, "Benign"), (101, "NewAttack")]),
            threshold=0.5,
            normal_label_config=NormalLabelConfig(normal_labels=("Benign",)),
            update_result=bad_update,
        )
    assert exc_bank.value.error_code == "INCOMPATIBLE_PROTOTYPE_BANKS"

    edge_names = (*NUMERIC_FEATURE_COLUMNS, "protocol_TCP", "protocol___UNKNOWN__")
    encoder = GraphTransformerEncoder(
        GraphTransformerConfig(node_dim=len(NODE_FEATURE_COLUMNS), edge_dim=len(edge_names))
    )
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    init_weights = {k: v.clone() for k, v in encoder.state_dict().items()}

    prepared = PreparedGraphDataset(
        node_x=np.ones((3, len(NODE_FEATURE_COLUMNS)), dtype=np.float64),
        edge_index=np.array([[0, 1, 2], [1, 2, 0]], dtype=np.int64),
        edge_attr=np.ones((3, len(edge_names)), dtype=np.float64),
        node_feature_names=NODE_FEATURE_COLUMNS,
        edge_feature_names=edge_names,
        node_traceability=pd.DataFrame({"node_id": [0, 1, 2], "ip": ["10.0.0.1", "10.0.0.2", "10.0.0.3"]}),
        edge_traceability=pd.DataFrame(
            {
                "edge_id": [0, 1, 2],
                "flow_id": [200, 201, 202],
                "source_row_index": [0, 1, 2],
                "src_ip": ["10.0.0.1", "10.0.0.2", "10.0.0.3"],
                "dst_ip": ["10.0.0.2", "10.0.0.3", "10.0.0.1"],
            }
        ),
        metadata={},
    )
    ext_eval = extract_edge_embeddings(encoder, prepare_pyg_bundle(prepared))
    b_bank = build_known_prototype_bank(ext_eval.embeddings[:2], ["Benign", "DoS"])
    c_update = add_confirmed_attack_class(
        existing_bank=b_bank,
        request=ClassAdaptationRequest(class_name="NewAttack", support_examples=_reviewed([1, 2, 3, 4, 5])),
        support_embeddings=_make_extracted([ext_eval.embeddings[2]] * 5, [1, 2, 3, 4, 5]),
    )
    _ = evaluate_forgetting_and_regression(
        baseline_bank=b_bank,
        candidate_bank=c_update.updated_bank,
        new_class_name="NewAttack",
        evaluation_embeddings=ext_eval,
        edge_labels=_make_labels([(200, "Benign"), (201, "DoS"), (202, "NewAttack")]),
        threshold=0.5,
        normal_label_config=NormalLabelConfig(normal_labels=("Benign",)),
        gate_config=RegressionGateConfig(),
        support_flow_ids=(1, 2, 3, 4, 5),
        update_result=c_update,
    )
    for k, v in encoder.state_dict().items():
        assert torch.equal(v, init_weights[k])

def test_old_class_metric_labels_remain_comparable_with_new_class_and_unknown_predictions() -> None:
    base_bank = build_known_prototype_bank(
        torch.stack([_vec(0), _vec(1)], dim=0),
        ["Benign", "DoS"],
    )
    cand_proto_vec = _vec(0, second_idx=5, cos_primary=0.90)
    cand_update = add_confirmed_attack_class(
        existing_bank=base_bank,
        request=ClassAdaptationRequest(class_name="Botnet", support_examples=_reviewed([1, 2, 3, 4, 5])),
        support_embeddings=_make_extracted([cand_proto_vec for _ in range(5)], [1, 2, 3, 4, 5]),
    )

    borderline_benign = _vec(0, second_idx=5, cos_primary=0.75)
    low_sim_dos = _vec(8)
    eval_pairs = [
        (10, "Benign"),
        (11, "Benign"),
        (12, "DoS"),
        (13, "DoS"),
        (14, "Botnet"),
    ]
    eval_embs = _make_extracted(
        [_vec(0), borderline_benign, low_sim_dos, _vec(1), _vec(5)],
        [fid for fid, _ in eval_pairs],
    )
    report = evaluate_forgetting_and_regression(
        baseline_bank=base_bank,
        candidate_bank=cand_update.updated_bank,
        new_class_name="Botnet",
        evaluation_embeddings=eval_embs,
        edge_labels=_make_labels(eval_pairs),
        threshold=0.5,
        normal_label_config=NormalLabelConfig(normal_labels=("Benign",)),
        update_result=cand_update,
    )

    base_old = report.baseline_metrics.old_class_metrics
    cand_old = report.candidate_metrics.old_class_metrics
    assert base_old.labels == ("Benign", "DoS")
    assert cand_old.labels == ("Benign", "DoS")
    assert len(base_old.confusion_matrix) == 2
    assert all(len(row) == 2 for row in base_old.confusion_matrix)
    assert len(cand_old.confusion_matrix) == 2
    assert all(len(row) == 2 for row in cand_old.confusion_matrix)
    assert tuple(cand_old.per_class.keys()) == ("Benign", "DoS")
    assert "Botnet" not in cand_old.per_class
    assert "UNKNOWN" not in cand_old.per_class
    assert base_old.per_class["Benign"]["recall"] == pytest.approx(1.0)
    assert cand_old.per_class["Benign"]["recall"] == pytest.approx(0.5)
    assert cand_old.per_class["DoS"]["recall"] == pytest.approx(0.5)
    assert cand_old.macro_f1 < base_old.macro_f1

def test_support_flow_provenance_cannot_be_bypassed() -> None:
    base_bank = build_known_prototype_bank(
        torch.stack([_vec(0), _vec(1)], dim=0),
        ["Benign", "DoS"],
    )
    cand_update = add_confirmed_attack_class(
        existing_bank=base_bank,
        request=ClassAdaptationRequest(class_name="Botnet", support_examples=_reviewed([1, 2, 3, 4, 5])),
        support_embeddings=_make_extracted([_vec(5) for _ in range(5)], [1, 2, 3, 4, 5]),
    )
    other_update = add_confirmed_attack_class(
        existing_bank=base_bank,
        request=ClassAdaptationRequest(class_name="Scanner", support_examples=_reviewed([11, 12, 13, 14, 15])),
        support_embeddings=_make_extracted([_vec(6) for _ in range(5)], [11, 12, 13, 14, 15]),
    )

    clean_eval = _make_extracted([_vec(0), _vec(1), _vec(5)], [100, 101, 102])
    clean_labels = _make_labels([(100, "Benign"), (101, "DoS"), (102, "Botnet")])

    with pytest.raises(AppException) as exc_missing:
        evaluate_forgetting_and_regression(
            baseline_bank=base_bank,
            candidate_bank=cand_update.updated_bank,
            new_class_name="Botnet",
            evaluation_embeddings=clean_eval,
            edge_labels=clean_labels,
            threshold=0.5,
            normal_label_config=NormalLabelConfig(normal_labels=("Benign",)),
            support_flow_ids=(999,),
        )
    assert exc_missing.value.error_code == "MISSING_PROVENANCE"

    with pytest.raises(AppException) as exc_wrong_class:
        evaluate_forgetting_and_regression(
            baseline_bank=base_bank,
            candidate_bank=cand_update.updated_bank,
            new_class_name="Botnet",
            evaluation_embeddings=clean_eval,
            edge_labels=clean_labels,
            threshold=0.5,
            normal_label_config=NormalLabelConfig(normal_labels=("Benign",)),
            update_result=other_update,
        )
    assert exc_wrong_class.value.error_code == "PROVENANCE_MISMATCH"

    alt_botnet_update = add_confirmed_attack_class(
        existing_bank=base_bank,
        request=ClassAdaptationRequest(class_name="Botnet", support_examples=_reviewed([21, 22, 23, 24, 25])),
        support_embeddings=_make_extracted([_vec(6) for _ in range(5)], [21, 22, 23, 24, 25]),
    )
    with pytest.raises(AppException) as exc_bank_mismatch:
        evaluate_forgetting_and_regression(
            baseline_bank=base_bank,
            candidate_bank=cand_update.updated_bank,
            new_class_name="Botnet",
            evaluation_embeddings=clean_eval,
            edge_labels=clean_labels,
            threshold=0.5,
            normal_label_config=NormalLabelConfig(normal_labels=("Benign",)),
            update_result=alt_botnet_update,
        )
    assert exc_bank_mismatch.value.error_code == "PROVENANCE_MISMATCH"

    overlap_eval = _make_extracted([_vec(0), _vec(1), _vec(5)], [5, 101, 102])
    with pytest.raises(AppException) as exc_bypass:
        evaluate_forgetting_and_regression(
            baseline_bank=base_bank,
            candidate_bank=cand_update.updated_bank,
            new_class_name="Botnet",
            evaluation_embeddings=overlap_eval,
            edge_labels=_make_labels([(5, "Benign"), (101, "DoS"), (102, "Botnet")]),
            threshold=0.5,
            normal_label_config=NormalLabelConfig(normal_labels=("Benign",)),
            support_flow_ids=(999,),
            update_result=cand_update,
        )
    assert exc_bypass.value.error_code == "SUPPORT_QUERY_OVERLAP"

    base_reg = initialize_class_registry(base_bank)
    reg_update = add_confirmed_attack_class(
        existing_bank=base_bank,
        request=ClassAdaptationRequest(class_name="Botnet", support_examples=_reviewed([1, 2, 3, 4, 5])),
        class_registry=base_reg,
        support_embeddings=_make_extracted([_vec(5) for _ in range(5)], [1, 2, 3, 4, 5]),
    )
    with pytest.raises(AppException) as exc_reg_ov:
        evaluate_forgetting_and_regression(
            baseline_bank=base_bank,
            candidate_bank=reg_update.updated_bank,
            new_class_name="Botnet",
            evaluation_embeddings=overlap_eval,
            edge_labels=_make_labels([(5, "Benign"), (101, "DoS"), (102, "Botnet")]),
            threshold=0.5,
            normal_label_config=NormalLabelConfig(normal_labels=("Benign",)),
            class_registry=reg_update.updated_registry,
        )
    assert exc_reg_ov.value.error_code == "SUPPORT_QUERY_OVERLAP"

def test_benign_predicted_as_unknown_increments_unknown_rate_not_attack_rate() -> None:
    base_bank = build_known_prototype_bank(
        torch.stack([_vec(0), _vec(1)], dim=0),
        ["Benign", "DoS"],
    )
    cand_update = add_confirmed_attack_class(
        existing_bank=base_bank,
        request=ClassAdaptationRequest(class_name="Botnet", support_examples=_reviewed([1, 2, 3, 4, 5])),
        support_embeddings=_make_extracted([_vec(5) for _ in range(5)], [1, 2, 3, 4, 5]),
    )

    eval_pairs = [
        (10, "Benign"),
        (11, "Benign"),
        (12, "DoS"),
        (13, "Botnet"),
    ]
    eval_embs = _make_extracted(
        [_vec(0), _vec(8), _vec(1), _vec(5)],
        [fid for fid, _ in eval_pairs],
    )
    report = evaluate_forgetting_and_regression(
        baseline_bank=base_bank,
        candidate_bank=cand_update.updated_bank,
        new_class_name="Botnet",
        evaluation_embeddings=eval_embs,
        edge_labels=_make_labels(eval_pairs),
        threshold=0.5,
        normal_label_config=NormalLabelConfig(normal_labels=("Benign",)),
        update_result=cand_update,
    )

    assert report.baseline_metrics.benign_attack_rate == pytest.approx(0.0)
    assert report.candidate_metrics.benign_attack_rate == pytest.approx(0.0)
    assert report.baseline_metrics.benign_unknown_rate == pytest.approx(0.5)
    assert report.candidate_metrics.benign_unknown_rate == pytest.approx(0.5)
    assert report.metric_deltas["benign_attack_increase"] == pytest.approx(0.0)
    statuses = {g.gate_name: g.status for g in report.gate_results}
    assert statuses["benign_as_attack_control"] == "PASS"

def test_candidate_bank_without_newly_added_class_is_rejected() -> None:
    base_bank = build_known_prototype_bank(
        torch.stack([_vec(0), _vec(1)], dim=0),
        ["Benign", "DoS"],
    )
    base_reg = initialize_class_registry(base_bank)
    eval_embs = _make_extracted([_vec(0), _vec(1)], [100, 101])
    eval_labels = _make_labels([(100, "Benign"), (101, "DoS")])

    with pytest.raises(AppException) as exc_info:
        evaluate_forgetting_and_regression(
            baseline_bank=base_bank,
            candidate_bank=base_bank,
            new_class_name="Botnet",
            evaluation_embeddings=eval_embs,
            edge_labels=eval_labels,
            threshold=0.5,
            normal_label_config=NormalLabelConfig(normal_labels=("Benign",)),
            class_registry=base_reg,
        )
    assert exc_info.value.error_code == "INCOMPATIBLE_PROTOTYPE_BANKS"
