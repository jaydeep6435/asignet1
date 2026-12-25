
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from app.core.exceptions import AppException
from app.ml.contrastive_loss import EdgeContrastiveLoss
from app.ml.pair_builder import EdgeContrastivePairBatch, EdgePairProvenance


def _make_dummy_batch(
    *,
    pos_v1: list[int],
    pos_v2: list[int],
    neg_idx: list[list[int]],
    total_edges: int = 4,
) -> EdgeContrastivePairBatch:
    dummy_view = Data(
        x=torch.ones((2, 8), dtype=torch.float32),
        edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.int64),
        edge_attr=torch.ones((2, 4), dtype=torch.float32),
        num_nodes=2,
    )
    neg_tensor = (
        torch.tensor(neg_idx, dtype=torch.int64)
        if len(neg_idx) > 0 and len(neg_idx[0]) > 0
        else torch.empty((len(pos_v1), 0), dtype=torch.int64)
    )
    return EdgeContrastivePairBatch(
        view_1=dummy_view,
        view_2=dummy_view,
        positive_view_1_indices=torch.tensor(pos_v1, dtype=torch.int64),
        positive_view_2_indices=torch.tensor(pos_v2, dtype=torch.int64),
        negative_pair_indices=neg_tensor,
        provenance=EdgePairProvenance(
            total_pretrain_edges=total_edges,
            view_1_surviving_edge_indices=torch.arange(total_edges, dtype=torch.int64),
            view_2_surviving_edge_indices=torch.arange(total_edges, dtype=torch.int64),
            anchor_original_edge_indices=torch.tensor(pos_v1, dtype=torch.int64),
        ),
    )

def test_contrastive_loss_anchor_relative_alignment_and_symmetry() -> None:
    criterion = EdgeContrastiveLoss(temperature=0.2)

    proj_1 = torch.tensor(
        [
            [99.0, 99.0],
            [1.0, 0.0],
            [99.0, 99.0],
            [0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    proj_2 = torch.tensor(
        [
            [0.0, 1.0],
            [99.0, 99.0],
            [1.0, 0.0],
            [99.0, 99.0],
        ],
        dtype=torch.float32,
    )

    batch = _make_dummy_batch(pos_v1=[1, 3], pos_v2=[2, 0], neg_idx=[[1], [0]])
    result = criterion(proj_1, proj_2, batch)

    assert result.skipped is False
    assert result.skip_reason is None
    assert result.loss is not None
    assert result.num_positive_pairs == 2
    assert result.num_negatives_per_anchor == 1

    expected = float(F.cross_entropy(torch.tensor([[5.0, 0.0], [5.0, 0.0]]), torch.tensor([0, 0])).item())
    assert math.isclose(float(result.loss.item()), expected, rel_tol=1e-5, abs_tol=1e-5)

    swapped = _make_dummy_batch(pos_v1=[2, 0], pos_v2=[1, 3], neg_idx=[[1], [0]])
    res_swapped = criterion(proj_2, proj_1, swapped)
    assert res_swapped.loss is not None
    assert math.isclose(float(result.loss.item()), float(res_swapped.loss.item()), rel_tol=1e-6)

def test_contrastive_loss_insufficient_negatives_skips_safely() -> None:
    criterion = EdgeContrastiveLoss(temperature=0.2)
    proj = torch.randn((3, 16), dtype=torch.float32)

    res_zero = criterion(proj, proj, _make_dummy_batch(pos_v1=[], pos_v2=[], neg_idx=[]))
    assert res_zero.skipped is True
    assert res_zero.skip_reason == "NO_SURVIVING_ANCHORS"
    assert res_zero.loss is None

    res_one = criterion(proj, proj, _make_dummy_batch(pos_v1=[0], pos_v2=[0], neg_idx=[[]]))
    assert res_one.skipped is True
    assert res_one.skip_reason == "SINGLE_ANCHOR_NO_NEGATIVES"
    assert res_one.loss is None

    res_no_neg = criterion(proj, proj, _make_dummy_batch(pos_v1=[0, 1], pos_v2=[0, 1], neg_idx=[[], []]))
    assert res_no_neg.skipped is True
    assert res_no_neg.skip_reason == "INSUFFICIENT_NEGATIVES"
    assert res_no_neg.loss is None

def test_contrastive_loss_numerical_stability_and_validation() -> None:
    with pytest.raises(AppException) as exc_temp:
        EdgeContrastiveLoss(temperature=0.0)
    assert exc_temp.value.error_code == "INVALID_TEMPERATURE"

    with pytest.raises(AppException) as exc_nan:
        EdgeContrastiveLoss(temperature=float("nan"))
    assert exc_nan.value.error_code == "INVALID_TEMPERATURE"

    criterion = EdgeContrastiveLoss(temperature=0.05)
    proj_1 = torch.tensor([[0.0, 0.0], [1e4, -1e4]], dtype=torch.float32)
    proj_2 = torch.tensor([[0.0, 0.0], [1e4, -1e4]], dtype=torch.float32)
    batch = _make_dummy_batch(pos_v1=[0, 1], pos_v2=[0, 1], neg_idx=[[1], [0]], total_edges=2)

    res = criterion(proj_1, proj_2, batch)
    assert res.loss is not None
    assert torch.isfinite(res.loss)

    bad_batch = _make_dummy_batch(pos_v1=[0, 1], pos_v2=[0, 1], neg_idx=[[2], [0]], total_edges=2)
    with pytest.raises(AppException) as exc_oob:
        criterion(proj_1, proj_2, bad_batch)
    assert exc_oob.value.error_code == "NEGATIVE_INDEX_OUT_OF_BOUNDS"
