
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from fastapi import status
from torch import Tensor, nn

from app.core.exceptions import AppException
from app.ml.pair_builder import EdgeContrastivePairBatch

MIN_TEMPERATURE = 1e-4

@dataclass(frozen=True)
class ContrastiveLossResult:

    loss: Tensor | None
    skipped: bool
    skip_reason: str | None
    num_positive_pairs: int
    num_negatives_per_anchor: int

class EdgeContrastiveLoss(nn.Module):

    def __init__(self, *, temperature: float = 0.2) -> None:
        super().__init__()
        if not math.isfinite(temperature) or temperature < MIN_TEMPERATURE:
            raise AppException(
                message=f"temperature must be finite and >= {MIN_TEMPERATURE}, got {temperature}.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_TEMPERATURE",
            )
        self.temperature = float(temperature)

    def forward(
        self,
        proj_1: Tensor,
        proj_2: Tensor,
        batch: EdgeContrastivePairBatch,
    ) -> ContrastiveLossResult:
        if proj_1.ndim != 2 or proj_2.ndim != 2 or proj_1.shape[1] != proj_2.shape[1]:
            raise AppException(
                message="proj_1 and proj_2 must be 2D tensors with matching embedding width.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_PROJECTION_TENSORS",
            )

        num_anchors = int(batch.positive_view_1_indices.shape[0])
        num_negatives = (
            int(batch.negative_pair_indices.shape[1])
            if batch.negative_pair_indices.ndim == 2
            else 0
        )

        if num_anchors == 0:
            return ContrastiveLossResult(
                loss=None,
                skipped=True,
                skip_reason="NO_SURVIVING_ANCHORS",
                num_positive_pairs=0,
                num_negatives_per_anchor=0,
            )
        if num_anchors == 1:
            return ContrastiveLossResult(
                loss=None,
                skipped=True,
                skip_reason="SINGLE_ANCHOR_NO_NEGATIVES",
                num_positive_pairs=1,
                num_negatives_per_anchor=0,
            )
        if num_negatives == 0:
            return ContrastiveLossResult(
                loss=None,
                skipped=True,
                skip_reason="INSUFFICIENT_NEGATIVES",
                num_positive_pairs=num_anchors,
                num_negatives_per_anchor=0,
            )

        if int(batch.positive_view_2_indices.shape[0]) != num_anchors:
            raise AppException(
                message="positive_view_1_indices and positive_view_2_indices lengths must match.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_POSITIVE_PAIR_INDICES",
            )
        if int(batch.negative_pair_indices.shape[0]) != num_anchors:
            raise AppException(
                message="negative_pair_indices row count must match positive anchor count.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_NEGATIVE_PAIR_INDICES",
            )

        a1 = F.normalize(proj_1[batch.positive_view_1_indices], p=2, dim=-1, eps=1e-8)
        a2 = F.normalize(proj_2[batch.positive_view_2_indices], p=2, dim=-1, eps=1e-8)

        neg_idx = batch.negative_pair_indices
        if int(neg_idx.min()) < 0 or int(neg_idx.max()) >= num_anchors:
            raise AppException(
                message="negative_pair_indices must reference aligned positive anchor positions [0, P-1].",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="NEGATIVE_INDEX_OUT_OF_BOUNDS",
            )

        neg_from_v2 = a2[neg_idx]
        neg_from_v1 = a1[neg_idx]

        pos_sim = (a1 * a2).sum(dim=-1, keepdim=True)
        pos_logits = pos_sim / self.temperature

        neg_logits_12 = torch.bmm(neg_from_v2, a1.unsqueeze(-1)).squeeze(-1) / self.temperature
        neg_logits_21 = torch.bmm(neg_from_v1, a2.unsqueeze(-1)).squeeze(-1) / self.temperature

        logits_12 = torch.cat([pos_logits, neg_logits_12], dim=-1)
        logits_21 = torch.cat([pos_logits, neg_logits_21], dim=-1)

        targets = torch.zeros(num_anchors, dtype=torch.int64, device=proj_1.device)
        loss_12 = F.cross_entropy(logits_12, targets)
        loss_21 = F.cross_entropy(logits_21, targets)
        total_loss = 0.5 * (loss_12 + loss_21)

        return ContrastiveLossResult(
            loss=total_loss,
            skipped=False,
            skip_reason=None,
            num_positive_pairs=num_anchors,
            num_negatives_per_anchor=num_negatives,
        )
