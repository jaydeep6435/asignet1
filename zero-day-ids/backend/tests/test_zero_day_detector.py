
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch

from app.core.exceptions import AppException
from app.ml.embedding_extractor import ExtractedEmbeddings, extract_edge_embeddings
from app.ml.few_shot_episodes import AdaptationEpisodeContract, NormalLabelConfig
from app.ml.graph_dataset import NODE_FEATURE_COLUMNS, EdgeLabels, PreparedGraphDataset
from app.ml.graph_transformer import GraphTransformerConfig, GraphTransformerEncoder
from app.ml.prototype_classifier import (
    build_known_prototype_bank,
    build_stage_b_prototype_bank,
)
from app.ml.pyg_adapter import prepare_pyg_bundle
from app.ml.zero_day_detector import (
    calibrate_rejection_threshold,
    predict_stage_a,
    predict_stage_b,
)
from app.services.preprocessing_service import NUMERIC_FEATURE_COLUMNS


def _vec_with_cos(cos_target: float, base_idx: int = 0, ortho_idx: int = 10, dim: int = 64) -> torch.Tensor:
    vec = torch.zeros(dim, dtype=torch.float32)
    vec[base_idx] = float(cos_target)
    vec[ortho_idx] = math.sqrt(max(0.0, 1.0 - cos_target * cos_target))
    return vec

def test_threshold_calibration_frr_ties_small_sets_and_leakage_guards() -> None:
    known_bank = build_known_prototype_bank(
        torch.stack([_vec_with_cos(1.0, base_idx=0), _vec_with_cos(1.0, base_idx=1)], dim=0),
        ["Benign", "DoS"],
    )

    sims = [0.50 + 0.02 * i for i in range(20)]
    val_vecs = torch.stack([_vec_with_cos(s, base_idx=0) for s in sims], dim=0)
    val_labels = ["Benign"] * 20

    cal_5 = calibrate_rejection_threshold(
        known_bank,
        val_vecs,
        val_labels=val_labels,
        target_false_rejection_rate=0.05,
        withheld_classes=("ZeroDayX",),
    )
    assert cal_5.num_calibration_samples == 20
    assert cal_5.calibration_classes == ("Benign",)
    assert cal_5.inequality == "max_similarity < threshold"
    assert cal_5.threshold == pytest.approx(0.52, abs=1e-5)
    assert cal_5.actual_val_false_rejection_rate == pytest.approx(0.05, abs=1e-6)

    cal_10 = calibrate_rejection_threshold(
        known_bank,
        val_vecs,
        val_labels=val_labels,
        target_false_rejection_rate=0.10,
    )
    assert cal_10.threshold == pytest.approx(0.54, abs=1e-5)
    assert cal_10.actual_val_false_rejection_rate == pytest.approx(0.10, abs=1e-6)

    tied_vecs = torch.stack([_vec_with_cos(s, base_idx=0) for s in (0.6, 0.6, 0.6, 0.9)], dim=0)
    cal_tied = calibrate_rejection_threshold(known_bank, tied_vecs, target_false_rejection_rate=0.25)
    assert cal_tied.threshold == pytest.approx(0.6, abs=1e-5)
    assert cal_tied.actual_val_false_rejection_rate == 0.0

    small_vecs = torch.stack([_vec_with_cos(s, base_idx=0) for s in (0.7, 0.8, 0.9)], dim=0)
    cal_small = calibrate_rejection_threshold(known_bank, small_vecs, target_false_rejection_rate=0.05)
    assert cal_small.threshold == pytest.approx(0.7, abs=1e-5)
    assert cal_small.actual_val_false_rejection_rate == 0.0

    with pytest.raises(AppException) as exc_empty:
        calibrate_rejection_threshold(known_bank, torch.empty((0, 64)))
    assert exc_empty.value.error_code == "EMPTY_CALIBRATION_DATA"

    with pytest.raises(AppException) as exc_zd:
        calibrate_rejection_threshold(
            known_bank,
            small_vecs,
            val_labels=["Benign", "DoS", "ZeroDayX"],
            withheld_classes=("ZeroDayX",),
        )
    assert exc_zd.value.error_code == "WITHHELD_CLASS_IN_CALIBRATION"

def test_stage_a_discovery_and_stage_b_adaptation_predictions() -> None:
    normal_cfg = NormalLabelConfig(normal_labels=("Benign",))
    known_bank = build_known_prototype_bank(
        torch.stack([_vec_with_cos(1.0, base_idx=0), _vec_with_cos(1.0, base_idx=1)], dim=0),
        ["Benign", "DoS"],
    )
    threshold = 0.75

    queries = ExtractedEmbeddings(
        embeddings=torch.stack(
            [
                _vec_with_cos(1.0, base_idx=0),
                _vec_with_cos(1.0, base_idx=1),
                _vec_with_cos(1.0, base_idx=5),
                _vec_with_cos(1.0, base_idx=9),
            ],
            dim=0,
        ),
        flow_ids=np.array([100, 101, 102, 103], dtype=np.int64),
        edge_traceability=pd.DataFrame({"flow_id": [100, 101, 102, 103]}),
        metadata={},
    )

    stage_a_out = predict_stage_a(
        known_bank,
        queries,
        threshold=threshold,
        normal_label_config=normal_cfg,
    )
    assert stage_a_out.mode == "stage_a"
    assert [p.category for p in stage_a_out.predictions] == ["NORMAL", "KNOWN_ATTACK", "UNKNOWN", "UNKNOWN"]
    assert [p.predicted_class for p in stage_a_out.predictions] == ["Benign", "DoS", None, None]
    assert [p.flow_id for p in stage_a_out.predictions] == [100, 101, 102, 103]

    novel_support = ExtractedEmbeddings(
        embeddings=torch.stack([_vec_with_cos(1.0, base_idx=5), _vec_with_cos(1.0, base_idx=5)], dim=0),
        flow_ids=np.array([500, 501], dtype=np.int64),
        edge_traceability=pd.DataFrame({"flow_id": [500, 501]}),
        metadata={},
    )
    edge_labels = EdgeLabels(
        label_column="label",
        raw_labels=("ZeroDayNew", "ZeroDayNew"),
        y_ids=np.array([0, 0], dtype=np.int64),
        labeled_mask=np.ones(2, dtype=bool),
        label_to_id={"ZeroDayNew": 0},
        id_to_label={0: "ZeroDayNew"},
        flow_ids=np.array([500, 501], dtype=np.int64),
    )
    episode = AdaptationEpisodeContract(
        episode_id="ep_1",
        seed=1,
        k_shot=2,
        known_support_flow_ids=np.array([1, 2], dtype=np.int64),
        novel_support_flow_ids=np.array([500, 501], dtype=np.int64),
        known_query_flow_ids=np.array([100, 101], dtype=np.int64),
        novel_query_flow_ids=np.array([102, 103], dtype=np.int64),
        eligible_novel_classes=("ZeroDayNew",),
        skipped_novel_classes=(),
    )

    stage_b_bank = build_stage_b_prototype_bank(known_bank, novel_support, edge_labels, episode)

    with pytest.raises(AppException) as exc_stage_a:
        predict_stage_a(
            stage_b_bank,
            queries,
            threshold=threshold,
            normal_label_config=normal_cfg,
        )
    assert exc_stage_a.value.error_code == "STAGE_A_CONTAINS_NOVEL_CLASSES"

    stage_b_out = predict_stage_b(
        stage_b_bank,
        queries,
        threshold=threshold,
        normal_label_config=normal_cfg,
    )
    assert stage_b_out.mode == "stage_b"
    assert [p.category for p in stage_b_out.predictions] == [
        "NORMAL",
        "KNOWN_ATTACK",
        "NOVEL_ATTACK",
        "UNKNOWN",
    ]
    assert [p.predicted_class for p in stage_b_out.predictions] == [
        "Benign",
        "DoS",
        "ZeroDayNew",
        None,
    ]

def test_stage_b_does_not_modify_frozen_encoder_weights() -> None:
    edge_names = (*NUMERIC_FEATURE_COLUMNS, "protocol_TCP", "protocol___UNKNOWN__")
    encoder = GraphTransformerEncoder(
        GraphTransformerConfig(node_dim=len(NODE_FEATURE_COLUMNS), edge_dim=len(edge_names))
    )
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad_(False)
    initial_weights = {k: v.clone() for k, v in encoder.state_dict().items()}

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
                "flow_id": [10, 11, 12],
                "source_row_index": [0, 1, 2],
                "src_ip": ["10.0.0.1", "10.0.0.2", "10.0.0.3"],
                "dst_ip": ["10.0.0.2", "10.0.0.3", "10.0.0.1"],
            }
        ),
        metadata={},
    )
    extracted = extract_edge_embeddings(encoder, prepare_pyg_bundle(prepared))
    known_bank = build_known_prototype_bank(extracted.embeddings[:2], ["Benign", "DoS"])
    cal = calibrate_rejection_threshold(known_bank, extracted.embeddings[:2])
    _ = predict_stage_a(
        known_bank,
        extracted,
        threshold=cal.threshold,
        normal_label_config=NormalLabelConfig(normal_labels=("Benign",)),
    )

    for k, v in encoder.state_dict().items():
        assert torch.equal(v, initial_weights[k])

def test_calibration_single_sample_invalid_rates_and_novel_bank() -> None:
    known_bank = build_known_prototype_bank(
        torch.stack([_vec_with_cos(1.0, base_idx=0), _vec_with_cos(1.0, base_idx=1)], dim=0),
        ["Benign", "DoS"],
    )

    single_val = _vec_with_cos(0.85, base_idx=0).unsqueeze(0)
    cal_single = calibrate_rejection_threshold(
        known_bank,
        single_val,
        val_labels=["Benign"],
        target_false_rejection_rate=0.05,
    )
    assert cal_single.num_calibration_samples == 1
    assert cal_single.threshold == pytest.approx(0.85, abs=1e-5)
    assert cal_single.actual_val_false_rejection_rate == 0.0
    assert cal_single.actual_val_false_rejection_rate <= cal_single.target_false_rejection_rate

    for bad_rate in (-0.01, 1.0, 1.5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(AppException) as exc_rate:
            calibrate_rejection_threshold(
                known_bank,
                single_val,
                target_false_rejection_rate=bad_rate,
            )
        assert exc_rate.value.error_code == "INVALID_CALIBRATION_RATE"

    novel_embs = ExtractedEmbeddings(
        embeddings=_vec_with_cos(1.0, base_idx=5).unsqueeze(0),
        flow_ids=np.array([500], dtype=np.int64),
        edge_traceability=pd.DataFrame({"flow_id": [500]}),
        metadata={},
    )
    edge_labels = EdgeLabels(
        label_column="label",
        raw_labels=("ZeroDayNew",),
        y_ids=np.array([0], dtype=np.int64),
        labeled_mask=np.ones(1, dtype=bool),
        label_to_id={"ZeroDayNew": 0},
        id_to_label={0: "ZeroDayNew"},
        flow_ids=np.array([500], dtype=np.int64),
    )
    episode = AdaptationEpisodeContract(
        episode_id="ep_cal_bad",
        seed=1,
        k_shot=1,
        known_support_flow_ids=np.array([1, 2], dtype=np.int64),
        novel_support_flow_ids=np.array([500], dtype=np.int64),
        known_query_flow_ids=np.array([10], dtype=np.int64),
        novel_query_flow_ids=np.array([501], dtype=np.int64),
        eligible_novel_classes=("ZeroDayNew",),
        skipped_novel_classes=(),
    )
    stage_b_bank = build_stage_b_prototype_bank(known_bank, novel_embs, edge_labels, episode)

    with pytest.raises(AppException) as exc_bank:
        calibrate_rejection_threshold(stage_b_bank, single_val)
    assert exc_bank.value.error_code == "NOVEL_CLASSES_IN_CALIBRATION_BANK"
