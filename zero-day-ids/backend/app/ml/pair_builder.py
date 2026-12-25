
from __future__ import annotations

from dataclasses import dataclass

import torch
from fastapi import status
from torch_geometric.data import Data

from app.core.exceptions import AppException
from app.ml.augmentations import AugmentationConfig, apply_augmentations
from app.ml.pyg_adapter import PyGGraphBundle


@dataclass(frozen=True)
class EdgePairProvenance:

    total_pretrain_edges: int
    view_1_surviving_edge_indices: torch.Tensor
    view_2_surviving_edge_indices: torch.Tensor
    anchor_original_edge_indices: torch.Tensor

@dataclass(frozen=True)
class EdgeContrastivePairBatch:

    view_1: Data
    view_2: Data
    positive_view_1_indices: torch.Tensor
    positive_view_2_indices: torch.Tensor
    negative_pair_indices: torch.Tensor
    provenance: EdgePairProvenance

    @property
    def num_positive_pairs(self) -> int:
        return int(self.positive_view_1_indices.shape[0])

def _align_surviving_edges(
    view_1_surviving: torch.Tensor,
    view_2_surviving: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    v1_list = view_1_surviving.tolist()
    v2_list = view_2_surviving.tolist()
    v2_pos_by_orig: dict[int, int] = {orig_idx: pos for pos, orig_idx in enumerate(v2_list)}

    aligned_v1: list[int] = []
    aligned_v2: list[int] = []
    aligned_orig: list[int] = []

    for v1_pos, orig_idx in enumerate(v1_list):
        v2_pos = v2_pos_by_orig.get(orig_idx)
        if v2_pos is not None:
            aligned_v1.append(v1_pos)
            aligned_v2.append(v2_pos)
            aligned_orig.append(orig_idx)

    return (
        torch.tensor(aligned_v1, dtype=torch.int64),
        torch.tensor(aligned_v2, dtype=torch.int64),
        torch.tensor(aligned_orig, dtype=torch.int64),
    )

def _build_in_batch_negatives(
    num_anchors: int,
    *,
    max_negatives: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if num_anchors <= 1:
        return torch.empty((num_anchors, 0), dtype=torch.int64)

    all_indices = torch.arange(num_anchors, dtype=torch.int64)
    if max_negatives is None or max_negatives >= num_anchors - 1:
        rows = [all_indices[all_indices != i] for i in range(num_anchors)]
        return torch.stack(rows, dim=0)

    if max_negatives <= 0:
        return torch.empty((num_anchors, 0), dtype=torch.int64)

    rows = []
    for i in range(num_anchors):
        candidates = all_indices[all_indices != i]
        perm = torch.randperm(candidates.numel(), generator=generator)[:max_negatives]
        rows.append(candidates[perm])
    return torch.stack(rows, dim=0)

def build_edge_contrastive_pairs(
    bundle_or_data: PyGGraphBundle | Data,
    config: AugmentationConfig,
    *,
    seed_view_1: int,
    seed_view_2: int,
    continuous_edge_feature_indices: tuple[int, ...] | list[int] | None = None,
    edge_feature_names: tuple[str, ...] | list[str] | None = None,
    max_negatives: int | None = None,
    negative_seed: int | None = None,
) -> EdgeContrastivePairBatch:
    if seed_view_1 == seed_view_2:
        raise AppException(
            message="seed_view_1 and seed_view_2 must differ to generate distinct augmented views.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="IDENTICAL_VIEW_SEEDS",
        )

    if isinstance(bundle_or_data, PyGGraphBundle):
        source_data = bundle_or_data.data
        resolved_cont = (
            continuous_edge_feature_indices
            if continuous_edge_feature_indices is not None
            else bundle_or_data.continuous_edge_feature_indices
        )
        resolved_names = (
            edge_feature_names
            if edge_feature_names is not None
            else bundle_or_data.edge_feature_names
        )
    else:
        source_data = bundle_or_data
        resolved_cont = continuous_edge_feature_indices
        resolved_names = edge_feature_names

    if source_data.edge_index is None:
        raise AppException(
            message="Input PyG Data must define edge_index.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_GRAPH_TENSORS",
        )

    total_edges = int(source_data.edge_index.shape[1])

    aug_1 = apply_augmentations(
        source_data,
        config,
        seed=seed_view_1,
        continuous_edge_feature_indices=resolved_cont,
        edge_feature_names=resolved_names,
    )
    aug_2 = apply_augmentations(
        source_data,
        config,
        seed=seed_view_2,
        continuous_edge_feature_indices=resolved_cont,
        edge_feature_names=resolved_names,
    )

    pos_v1, pos_v2, anchor_orig = _align_surviving_edges(
        aug_1.surviving_edge_indices,
        aug_2.surviving_edge_indices,
    )

    neg_gen = None
    if max_negatives is not None:
        neg_gen = torch.Generator(device="cpu")
        neg_gen.manual_seed(int(negative_seed if negative_seed is not None else seed_view_1 + seed_view_2))

    negatives = _build_in_batch_negatives(
        int(anchor_orig.shape[0]),
        max_negatives=max_negatives,
        generator=neg_gen,
    )

    provenance = EdgePairProvenance(
        total_pretrain_edges=total_edges,
        view_1_surviving_edge_indices=aug_1.surviving_edge_indices,
        view_2_surviving_edge_indices=aug_2.surviving_edge_indices,
        anchor_original_edge_indices=anchor_orig,
    )

    return EdgeContrastivePairBatch(
        view_1=aug_1.data,
        view_2=aug_2.data,
        positive_view_1_indices=pos_v1,
        positive_view_2_indices=pos_v2,
        negative_pair_indices=negatives,
        provenance=provenance,
    )
