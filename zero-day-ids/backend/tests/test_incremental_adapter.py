
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from pydantic import ValidationError

from app.core.exceptions import AppException
from app.ml.continual_contracts import ClassAdaptationRequest, ReviewedSupportExample
from app.ml.embedding_extractor import ExtractedEmbeddings
from app.ml.few_shot_episodes import NormalLabelConfig
from app.ml.graph_dataset import NODE_FEATURE_COLUMNS, PreparedGraphDataset
from app.ml.graph_transformer import GraphTransformerConfig, GraphTransformerEncoder
from app.ml.incremental_adapter import (
    add_confirmed_attack_class,
    initialize_class_registry,
)
from app.ml.prototype_classifier import (
    build_known_prototype_bank,
    l2_normalize_embeddings,
)
from app.ml.pyg_adapter import prepare_pyg_bundle
from app.ml.zero_day_detector import predict_stage_b
from app.services.preprocessing_service import NUMERIC_FEATURE_COLUMNS


def _basis_vec(index: int, scale: float = 1.0, dim: int = 64) -> torch.Tensor:
    vec = torch.zeros(dim, dtype=torch.float32)
    vec[index] = float(scale)
    return vec

def _make_base_bank():
    support = torch.stack([_basis_vec(0, 2.0), _basis_vec(1, 3.0)], dim=0)
    return build_known_prototype_bank(support, ["Benign", "DoS"])

def _reviewed_examples(flow_ids: list[int], *, reviewed: bool = True, approved_by: str = "soc_analyst") -> tuple[ReviewedSupportExample, ...]:
    return tuple(
        ReviewedSupportExample(
            flow_id=fid,
            reviewed=reviewed,
            approved_by=approved_by,
            approval_timestamp="2026-12-15T18:00:00Z",
        )
        for fid in flow_ids
    )

def _make_extracted(embeddings: torch.Tensor, flow_ids: list[int]) -> ExtractedEmbeddings:
    return ExtractedEmbeddings(
        embeddings=embeddings,
        flow_ids=np.array(flow_ids, dtype=np.int64),
        edge_traceability=pd.DataFrame({"flow_id": flow_ids}),
        metadata={},
    )

def test_successful_new_class_registration_five_shots_prototype_math_and_preserves_existing() -> None:
    base_bank = _make_base_bank()
    base_protos_snapshot = base_bank.prototypes.clone()
    base_registry = initialize_class_registry(base_bank)

    vecs = torch.stack(
        [
            _basis_vec(5, 10.0),
            _basis_vec(5, 2.0),
            _basis_vec(5, 4.0),
            _basis_vec(5, 8.0),
            _basis_vec(6, 5.0),
        ],
        dim=0,
    )
    extracted = _make_extracted(vecs, [101, 102, 103, 104, 105])
    req = ClassAdaptationRequest(
        class_name="ZeroDayRansom",
        support_examples=_reviewed_examples([101, 102, 103, 104, 105]),
        reserved_query_flow_ids=(900, 901),
    )

    res_a = add_confirmed_attack_class(
        existing_bank=base_bank,
        class_registry=base_registry,
        request=req,
        support_embeddings=extracted,
    )
    res_b = add_confirmed_attack_class(
        existing_bank=base_bank,
        class_registry=base_registry,
        request=req,
        support_embeddings=extracted,
    )

    assert res_a.success is True
    assert res_a.added_class_name == "ZeroDayRansom"
    assert res_a.added_class_id == 2
    assert res_a.support_count == 5
    assert res_a.support_flow_ids == (101, 102, 103, 104, 105)
    assert res_a.prototype_norm == pytest.approx(1.0, abs=1e-5)

    assert torch.equal(res_a.updated_bank.prototypes, res_b.updated_bank.prototypes)
    assert res_a.updated_registry == res_b.updated_registry

    expected_proto = l2_normalize_embeddings(l2_normalize_embeddings(vecs).mean(dim=0, keepdim=True)).squeeze(0)
    assert torch.allclose(res_a.updated_bank.prototypes[2], expected_proto, atol=1e-6)

    assert torch.equal(res_a.updated_bank.prototypes[:2], base_protos_snapshot)
    assert base_bank.class_names == ("Benign", "DoS")
    assert base_bank.novel_classes == ()
    assert len(base_registry) == 2

    queries = _make_extracted(torch.stack([expected_proto], dim=0), [900])
    stage_b_preds = predict_stage_b(
        res_a.updated_bank,
        queries,
        threshold=0.5,
        normal_label_config=NormalLabelConfig(normal_labels=("Benign",)),
    )
    assert stage_b_preds.predictions[0].category == "NOVEL_ATTACK"
    assert stage_b_preds.predictions[0].predicted_class == "ZeroDayRansom"

def test_support_validation_rejections_and_atomic_non_mutation() -> None:
    base_bank = _make_base_bank()
    base_protos_snapshot = base_bank.prototypes.clone()
    vecs = torch.stack([_basis_vec(5) for _ in range(5)], dim=0)
    extracted = _make_extracted(vecs, [101, 102, 103, 104, 105])

    with pytest.raises(ValidationError):
        ClassAdaptationRequest(
            class_name="TooFewShotsConfig",
            support_examples=_reviewed_examples([101, 102]),
            min_support_shots=2,
        )

    req_4 = ClassAdaptationRequest(
        class_name="FourShots",
        support_examples=_reviewed_examples([101, 102, 103, 104]),
    )
    with pytest.raises(AppException) as exc_few:
        add_confirmed_attack_class(existing_bank=base_bank, request=req_4, support_embeddings=extracted)
    assert exc_few.value.error_code == "INSUFFICIENT_SUPPORT_FLOWS"

    req_dup = ClassAdaptationRequest(
        class_name="DupFlows",
        support_examples=_reviewed_examples([101, 101, 102, 103, 104]),
    )
    with pytest.raises(AppException) as exc_dup:
        add_confirmed_attack_class(existing_bank=base_bank, request=req_dup, support_embeddings=extracted)
    assert exc_dup.value.error_code == "DUPLICATE_SUPPORT_FLOW_IDS"

    req_unrev = ClassAdaptationRequest(
        class_name="Unreviewed",
        support_examples=_reviewed_examples([101, 102, 103, 104], reviewed=True)
        + _reviewed_examples([105], reviewed=False),
    )
    with pytest.raises(AppException) as exc_unrev:
        add_confirmed_attack_class(existing_bank=base_bank, request=req_unrev, support_embeddings=extracted)
    assert exc_unrev.value.error_code == "UNREVIEWED_SUPPORT_EXAMPLE"

    req_overlap = ClassAdaptationRequest(
        class_name="OverlapClass",
        support_examples=_reviewed_examples([101, 102, 103, 104, 105]),
        reserved_query_flow_ids=(105, 999),
    )
    with pytest.raises(AppException) as exc_ov:
        add_confirmed_attack_class(existing_bank=base_bank, request=req_overlap, support_embeddings=extracted)
    assert exc_ov.value.error_code == "SUPPORT_QUERY_OVERLAP"

    assert base_bank.class_names == ("Benign", "DoS")
    assert torch.equal(base_bank.prototypes, base_protos_snapshot)

def test_class_name_and_class_id_conflict_rejections() -> None:
    base_bank = _make_base_bank()
    base_registry = initialize_class_registry(base_bank)
    vecs = torch.stack([_basis_vec(5) for _ in range(5)], dim=0)
    extracted = _make_extracted(vecs, [101, 102, 103, 104, 105])

    req_dup_name = ClassAdaptationRequest(
        class_name="  benign ",
        support_examples=_reviewed_examples([101, 102, 103, 104, 105]),
    )
    with pytest.raises(AppException) as exc_name:
        add_confirmed_attack_class(
            existing_bank=base_bank,
            class_registry=base_registry,
            request=req_dup_name,
            support_embeddings=extracted,
        )
    assert exc_name.value.error_code == "CLASS_NAME_CONFLICT"

    req_dup_id = ClassAdaptationRequest(
        class_name="BrandNewAttack",
        class_id=0,
        support_examples=_reviewed_examples([101, 102, 103, 104, 105]),
    )
    with pytest.raises(AppException) as exc_id:
        add_confirmed_attack_class(
            existing_bank=base_bank,
            class_registry=base_registry,
            request=req_dup_id,
            support_embeddings=extracted,
        )
    assert exc_id.value.error_code == "CLASS_ID_CONFLICT"

def test_embedding_validation_rejects_bad_dim_nan_inf_and_zero_norm() -> None:
    base_bank = _make_base_bank()
    req = ClassAdaptationRequest(
        class_name="NovelBadEmbs",
        support_examples=_reviewed_examples([101, 102, 103, 104, 105]),
    )

    with pytest.raises(AppException) as exc_dim:
        add_confirmed_attack_class(
            existing_bank=base_bank,
            request=req,
            support_embeddings=_make_extracted(torch.ones((5, 32)), [101, 102, 103, 104, 105]),
        )
    assert exc_dim.value.error_code == "INVALID_EMBEDDING_DIM"

    nan_vecs = torch.stack([_basis_vec(5) for _ in range(5)], dim=0)
    nan_vecs[2, 0] = float("nan")
    with pytest.raises(AppException) as exc_nan:
        add_confirmed_attack_class(
            existing_bank=base_bank,
            request=req,
            support_embeddings=_make_extracted(nan_vecs, [101, 102, 103, 104, 105]),
        )
    assert exc_nan.value.error_code == "NON_FINITE_EMBEDDINGS"

    inf_vecs = torch.stack([_basis_vec(5) for _ in range(5)], dim=0)
    inf_vecs[1, 3] = float("inf")
    with pytest.raises(AppException) as exc_inf:
        add_confirmed_attack_class(
            existing_bank=base_bank,
            request=req,
            support_embeddings=_make_extracted(inf_vecs, [101, 102, 103, 104, 105]),
        )
    assert exc_inf.value.error_code == "NON_FINITE_EMBEDDINGS"

    zero_vecs = torch.stack([_basis_vec(5) for _ in range(5)], dim=0)
    zero_vecs[4] = torch.zeros(64, dtype=torch.float32)
    with pytest.raises(AppException) as exc_zero:
        add_confirmed_attack_class(
            existing_bank=base_bank,
            request=req,
            support_embeddings=_make_extracted(zero_vecs, [101, 102, 103, 104, 105]),
        )
    assert exc_zero.value.error_code == "ZERO_NORM_SUPPORT_EMBEDDING"

def test_incremental_adaptation_with_frozen_encoder_leaves_weights_unchanged() -> None:
    edge_names = (*NUMERIC_FEATURE_COLUMNS, "protocol_TCP", "protocol___UNKNOWN__")
    encoder = GraphTransformerEncoder(
        GraphTransformerConfig(node_dim=len(NODE_FEATURE_COLUMNS), edge_dim=len(edge_names))
    )
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad_(False)
    init_weights = {k: v.clone() for k, v in encoder.state_dict().items()}

    prepared = PreparedGraphDataset(
        node_x=np.ones((5, len(NODE_FEATURE_COLUMNS)), dtype=np.float64),
        edge_index=np.array([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0]], dtype=np.int64),
        edge_attr=np.arange(5 * len(edge_names), dtype=np.float64).reshape(5, len(edge_names)),
        node_feature_names=NODE_FEATURE_COLUMNS,
        edge_feature_names=edge_names,
        node_traceability=pd.DataFrame({"node_id": list(range(5)), "ip": [f"10.0.0.{i+1}" for i in range(5)]}),
        edge_traceability=pd.DataFrame(
            {
                "edge_id": list(range(5)),
                "flow_id": [501, 502, 503, 504, 505],
                "source_row_index": list(range(5)),
                "src_ip": [f"10.0.0.{i+1}" for i in range(5)],
                "dst_ip": [f"10.0.0.{((i+1)%5)+1}" for i in range(5)],
            }
        ),
        metadata={},
    )
    bundle = prepare_pyg_bundle(prepared)
    base_bank = _make_base_bank()

    req = ClassAdaptationRequest(
        class_name="FrozenVerifiedAttack",
        support_examples=_reviewed_examples([501, 502, 503, 504, 505]),
    )
    res = add_confirmed_attack_class(
        existing_bank=base_bank,
        request=req,
        encoder=encoder,
        bundle=bundle,
    )

    assert res.success is True
    assert res.added_class_name == "FrozenVerifiedAttack"
    assert res.updated_bank.prototypes.shape == (3, 64)
    assert encoder.training is False
    for k, v in encoder.state_dict().items():
        assert torch.equal(v, init_weights[k])

def test_missing_support_embeddings_and_cancelling_zero_norm_prototype() -> None:
    base_bank = _make_base_bank()
    req = ClassAdaptationRequest(
        class_name="ZeroMeanClass",
        support_examples=_reviewed_examples([101, 102, 103, 104, 105]),
    )

    partial_vecs = torch.stack([_basis_vec(5) for _ in range(4)], dim=0)
    with pytest.raises(AppException) as exc_missing:
        add_confirmed_attack_class(
            existing_bank=base_bank,
            request=req,
            support_embeddings=_make_extracted(partial_vecs, [101, 102, 103, 104]),
        )
    assert exc_missing.value.error_code == "MISSING_SUPPORT_EMBEDDINGS"

    v_pos = _basis_vec(5, scale=1.0)
    v_neg = _basis_vec(5, scale=-1.0)
    req_6 = ClassAdaptationRequest(
        class_name="CancellingClass",
        support_examples=_reviewed_examples([101, 102, 103, 104, 105, 106]),
    )
    cancel_vecs = torch.stack([v_pos, v_neg, v_pos, v_neg, v_pos, v_neg], dim=0)
    with pytest.raises(AppException) as exc_cancel:
        add_confirmed_attack_class(
            existing_bank=base_bank,
            request=req_6,
            support_embeddings=_make_extracted(cancel_vecs, [101, 102, 103, 104, 105, 106]),
        )
    assert exc_cancel.value.error_code == "ZERO_NORM_PROTOTYPE"
