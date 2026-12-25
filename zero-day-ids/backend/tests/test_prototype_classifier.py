
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch

from app.core.exceptions import AppException
from app.ml.embedding_extractor import ExtractedEmbeddings
from app.ml.few_shot_episodes import AdaptationEpisodeContract
from app.ml.graph_dataset import EdgeLabels
from app.ml.prototype_classifier import (
    build_known_prototype_bank,
    build_stage_b_prototype_bank,
    classify_with_prototypes,
    l2_normalize_embeddings,
)


def _basis_vec(index: int, dim: int = 64, scale: float = 1.0) -> torch.Tensor:
    vec = torch.zeros(dim, dtype=torch.float32)
    vec[index] = float(scale)
    return vec

def test_l2_normalization_prototype_mean_and_cosine_similarity() -> None:
    s_benign_1 = _basis_vec(0, scale=10.0)
    s_benign_2 = _basis_vec(1, scale=2.0)
    s_attack_1 = _basis_vec(2, scale=5.0)

    support = torch.stack([s_benign_1, s_benign_2, s_attack_1], dim=0)
    bank = build_known_prototype_bank(support, ["Benign", "Benign", "DoS"])

    assert bank.class_names == ("Benign", "DoS")
    assert bank.known_classes == ("Benign", "DoS")
    assert bank.novel_classes == ()
    assert bank.support_counts == {"Benign": 2, "DoS": 1}

    norms = torch.linalg.vector_norm(bank.prototypes, dim=-1)
    assert torch.allclose(norms, torch.ones(2, dtype=torch.float32), atol=1e-6)

    expected_benign = l2_normalize_embeddings((_basis_vec(0) + _basis_vec(1)).unsqueeze(0)).squeeze(0)
    assert torch.allclose(bank.prototypes[0], expected_benign, atol=1e-6)
    assert torch.allclose(bank.prototypes[1], _basis_vec(2), atol=1e-6)

    q1 = _basis_vec(0, scale=7.0)
    q2 = _basis_vec(2, scale=3.0)
    res_a = classify_with_prototypes(bank, torch.stack([q1, q2], dim=0))
    res_b = classify_with_prototypes(bank, torch.stack([q1, q2], dim=0))

    assert res_a.predicted_classes == ("Benign", "DoS")
    assert res_a.predicted_classes == res_b.predicted_classes
    assert np.allclose(res_a.max_similarities, [1.0 / math.sqrt(2.0), 1.0], atol=1e-5)
    assert np.allclose(res_a.similarity_matrix, res_b.similarity_matrix)

def test_prototype_validation_errors_and_withheld_rejection() -> None:
    with pytest.raises(AppException) as exc_dim:
        build_known_prototype_bank(torch.ones((2, 32)), ["Benign", "DoS"])
    assert exc_dim.value.error_code == "INVALID_EMBEDDING_DIM"

    bad_nan = torch.ones((2, 64))
    bad_nan[0, 0] = float("nan")
    with pytest.raises(AppException) as exc_nan:
        build_known_prototype_bank(bad_nan, ["Benign", "DoS"])
    assert exc_nan.value.error_code == "NON_FINITE_EMBEDDINGS"

    with pytest.raises(AppException) as exc_empty:
        build_known_prototype_bank(torch.empty((0, 64)), [])
    assert exc_empty.value.error_code == "EMPTY_SUPPORT_SET"

    with pytest.raises(AppException) as exc_len:
        build_known_prototype_bank(torch.ones((2, 64)), ["Benign"])
    assert exc_len.value.error_code == "LABEL_EMBEDDING_MISMATCH"

    with pytest.raises(AppException) as exc_zd:
        build_known_prototype_bank(
            torch.ones((2, 64)),
            ["Benign", "ZeroDayX"],
            withheld_classes=("ZeroDayX",),
        )
    assert exc_zd.value.error_code == "WITHHELD_CLASS_IN_STAGE_A_SUPPORT"

def test_stage_b_prototype_bank_preserves_known_bank_and_uses_adaptation_support() -> None:
    known_bank = build_known_prototype_bank(
        torch.stack([_basis_vec(0), _basis_vec(1)], dim=0),
        ["Benign", "KnownAttack"],
    )
    known_protos_before = known_bank.prototypes.clone()

    novel_embs = ExtractedEmbeddings(
        embeddings=torch.stack([_basis_vec(5), _basis_vec(5), _basis_vec(6)], dim=0),
        flow_ids=np.array([500, 501, 502], dtype=np.int64),
        edge_traceability=pd.DataFrame({"flow_id": [500, 501, 502]}),
        metadata={},
    )
    edge_labels = EdgeLabels(
        label_column="label",
        raw_labels=("ZeroDayNew", "ZeroDayNew", "ZeroDayNew"),
        y_ids=np.array([0, 0, 0], dtype=np.int64),
        labeled_mask=np.ones(3, dtype=bool),
        label_to_id={"ZeroDayNew": 0},
        id_to_label={0: "ZeroDayNew"},
        flow_ids=np.array([500, 501, 502], dtype=np.int64),
    )
    episode = AdaptationEpisodeContract(
        episode_id="ep_stage_b",
        seed=42,
        k_shot=2,
        known_support_flow_ids=np.array([1, 2], dtype=np.int64),
        novel_support_flow_ids=np.array([500, 501], dtype=np.int64),
        known_query_flow_ids=np.array([10], dtype=np.int64),
        novel_query_flow_ids=np.array([502], dtype=np.int64),
        eligible_novel_classes=("ZeroDayNew",),
        skipped_novel_classes=(),
    )

    stage_b_bank = build_stage_b_prototype_bank(known_bank, novel_embs, edge_labels, episode)

    assert known_bank.novel_classes == ()
    assert known_bank.class_names == ("Benign", "KnownAttack")
    assert torch.equal(known_bank.prototypes, known_protos_before)

    assert stage_b_bank.known_classes == ("Benign", "KnownAttack")
    assert stage_b_bank.novel_classes == ("ZeroDayNew",)
    assert stage_b_bank.class_names == ("Benign", "KnownAttack", "ZeroDayNew")
    assert stage_b_bank.support_counts == {"Benign": 1, "KnownAttack": 1, "ZeroDayNew": 2}
    assert torch.allclose(stage_b_bank.prototypes[2], _basis_vec(5), atol=1e-6)

def test_zero_norm_support_and_query_embeddings_and_empty_query() -> None:
    zero_vec = torch.zeros(64, dtype=torch.float32)
    bank = build_known_prototype_bank(
        torch.stack([zero_vec, _basis_vec(1)], dim=0),
        ["Benign", "DoS"],
    )
    assert torch.isfinite(bank.prototypes).all()
    assert torch.equal(bank.prototypes[0], zero_vec)
    assert torch.allclose(bank.prototypes[1], _basis_vec(1), atol=1e-6)

    res_zero_a = classify_with_prototypes(bank, zero_vec.unsqueeze(0))
    res_zero_b = classify_with_prototypes(bank, zero_vec.unsqueeze(0))
    assert np.isfinite(res_zero_a.similarity_matrix).all()
    assert np.allclose(res_zero_a.similarity_matrix, [[0.0, 0.0]])
    assert res_zero_a.predicted_classes == res_zero_b.predicted_classes == ("Benign",)

    empty_res = classify_with_prototypes(bank, torch.empty((0, 64), dtype=torch.float32))
    assert empty_res.predicted_classes == ()
    assert empty_res.max_similarities.shape == (0,)
    assert empty_res.similarity_matrix.shape == (0, 2)
    assert empty_res.class_names == ("Benign", "DoS")

def test_stage_b_missing_support_flow_ids_and_novel_class_collision() -> None:
    known_bank = build_known_prototype_bank(
        torch.stack([_basis_vec(0), _basis_vec(1)], dim=0),
        ["Benign", "KnownAttack"],
    )
    novel_embs = ExtractedEmbeddings(
        embeddings=torch.stack([_basis_vec(5)], dim=0),
        flow_ids=np.array([500], dtype=np.int64),
        edge_traceability=pd.DataFrame({"flow_id": [500]}),
        metadata={},
    )
    edge_labels = EdgeLabels(
        label_column="label",
        raw_labels=("ZeroDayNew", "KnownAttack"),
        y_ids=np.array([0, 1], dtype=np.int64),
        labeled_mask=np.ones(2, dtype=bool),
        label_to_id={"ZeroDayNew": 0, "KnownAttack": 1},
        id_to_label={0: "ZeroDayNew", 1: "KnownAttack"},
        flow_ids=np.array([500, 501], dtype=np.int64),
    )

    ep_missing = AdaptationEpisodeContract(
        episode_id="ep_missing",
        seed=1,
        k_shot=2,
        known_support_flow_ids=np.array([1, 2], dtype=np.int64),
        novel_support_flow_ids=np.array([500, 501], dtype=np.int64),
        known_query_flow_ids=np.array([10], dtype=np.int64),
        novel_query_flow_ids=np.array([502], dtype=np.int64),
        eligible_novel_classes=("ZeroDayNew",),
        skipped_novel_classes=(),
    )
    with pytest.raises(AppException) as exc_missing:
        build_stage_b_prototype_bank(known_bank, novel_embs, edge_labels, ep_missing)
    assert exc_missing.value.error_code == "MISSING_SUPPORT_FLOW_IDS"

    both_embs = ExtractedEmbeddings(
        embeddings=torch.stack([_basis_vec(5), _basis_vec(1)], dim=0),
        flow_ids=np.array([500, 501], dtype=np.int64),
        edge_traceability=pd.DataFrame({"flow_id": [500, 501]}),
        metadata={},
    )
    ep_collision = AdaptationEpisodeContract(
        episode_id="ep_collision",
        seed=1,
        k_shot=1,
        known_support_flow_ids=np.array([1, 2], dtype=np.int64),
        novel_support_flow_ids=np.array([501], dtype=np.int64),
        known_query_flow_ids=np.array([10], dtype=np.int64),
        novel_query_flow_ids=np.array([502], dtype=np.int64),
        eligible_novel_classes=("KnownAttack",),
        skipped_novel_classes=(),
    )
    with pytest.raises(AppException) as exc_collision:
        build_stage_b_prototype_bank(known_bank, both_embs, edge_labels, ep_collision)
    assert exc_collision.value.error_code == "NOVEL_CLASS_COLLISION"
