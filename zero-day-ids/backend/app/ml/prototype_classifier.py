
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import status

from app.core.exceptions import AppException
from app.ml.embedding_extractor import ExtractedEmbeddings
from app.ml.few_shot_episodes import AdaptationEpisodeContract
from app.ml.graph_dataset import EdgeLabels

DEFAULT_EMBEDDING_DIM = 64
_NORM_EPS = 1e-12

@dataclass(frozen=True)
class PrototypeBank:

    class_names: tuple[str, ...]
    prototypes: torch.Tensor
    support_counts: dict[str, int]
    known_classes: tuple[str, ...]
    novel_classes: tuple[str, ...]
    embedding_dim: int

@dataclass(frozen=True)
class PrototypePredictionResult:

    predicted_classes: tuple[str, ...]
    max_similarities: np.ndarray
    similarity_matrix: np.ndarray
    class_names: tuple[str, ...]
    flow_ids: np.ndarray | None

def l2_normalize_embeddings(embeddings: torch.Tensor) -> torch.Tensor:
    return F.normalize(embeddings.to(dtype=torch.float32), p=2, dim=-1, eps=_NORM_EPS)

def _extract_tensor_and_flow_ids(
    source: ExtractedEmbeddings | torch.Tensor,
    *,
    expected_dim: int,
) -> tuple[torch.Tensor, np.ndarray | None]:
    if isinstance(source, ExtractedEmbeddings):
        tensor = source.embeddings
        flow_ids = source.flow_ids.astype(np.int64)
        if len(flow_ids) != int(tensor.shape[0]):
            raise AppException(
                message="ExtractedEmbeddings flow_ids length does not match embedding count.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="FLOW_ID_MISMATCH",
            )
    else:
        tensor = source
        flow_ids = None

    if tensor.ndim != 2 or int(tensor.shape[1]) != expected_dim:
        raise AppException(
            message=f"Expected embeddings shape [N, {expected_dim}], got {tuple(tensor.shape)}.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_EMBEDDING_DIM",
        )
    if not torch.isfinite(tensor).all():
        raise AppException(
            message="Embeddings contain NaN or Inf values.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="NON_FINITE_EMBEDDINGS",
        )
    return tensor.detach().cpu().to(dtype=torch.float32), flow_ids

def _compute_class_prototypes(
    embeddings: torch.Tensor,
    labels: Sequence[str],
    *,
    class_order: Sequence[str] | None = None,
) -> tuple[tuple[str, ...], torch.Tensor, dict[str, int]]:
    if int(embeddings.shape[0]) == 0:
        raise AppException(
            message="Cannot build prototype bank from an empty support set.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="EMPTY_SUPPORT_SET",
        )
    if len(labels) != int(embeddings.shape[0]):
        raise AppException(
            message="Support labels length must match support embeddings row count.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="LABEL_EMBEDDING_MISMATCH",
        )

    normalized = l2_normalize_embeddings(embeddings)
    grouped: dict[str, list[int]] = {}
    for idx, raw_lbl in enumerate(labels):
        if raw_lbl is None or not str(raw_lbl).strip():
            raise AppException(
                message="Support labels must be non-empty strings.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_SUPPORT_LABEL",
            )
        grouped.setdefault(str(raw_lbl), []).append(idx)

    ordered_classes = tuple(class_order) if class_order is not None else tuple(sorted(grouped.keys()))
    proto_rows: list[torch.Tensor] = []
    counts: dict[str, int] = {}

    for cls_name in ordered_classes:
        indices = grouped.get(cls_name)
        if not indices:
            raise AppException(
                message=f"No support embeddings found for class '{cls_name}'.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="EMPTY_CLASS_SUPPORT",
            )
        cls_vecs = normalized[indices]
        mean_vec = cls_vecs.mean(dim=0, keepdim=True)
        proto_rows.append(l2_normalize_embeddings(mean_vec).squeeze(0))
        counts[cls_name] = len(indices)

    prototypes = torch.stack(proto_rows, dim=0)
    return ordered_classes, prototypes, counts

def build_known_prototype_bank(
    support_embeddings: ExtractedEmbeddings | torch.Tensor,
    support_labels: Sequence[str],
    *,
    expected_dim: int = DEFAULT_EMBEDDING_DIM,
    withheld_classes: Iterable[str] = (),
) -> PrototypeBank:
    tensor, _ = _extract_tensor_and_flow_ids(support_embeddings, expected_dim=expected_dim)
    withheld_set = {str(c) for c in withheld_classes}
    if withheld_set and any(str(lbl) in withheld_set for lbl in support_labels):
        raise AppException(
            message="Withheld zero-day class detected in Stage A known support labels.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="WITHHELD_CLASS_IN_STAGE_A_SUPPORT",
        )

    class_names, prototypes, counts = _compute_class_prototypes(tensor, support_labels)
    return PrototypeBank(
        class_names=class_names,
        prototypes=prototypes,
        support_counts=counts,
        known_classes=class_names,
        novel_classes=(),
        embedding_dim=expected_dim,
    )

def build_stage_b_prototype_bank(
    known_bank: PrototypeBank,
    novel_support_embeddings: ExtractedEmbeddings,
    edge_labels: EdgeLabels,
    episode: AdaptationEpisodeContract,
) -> PrototypeBank:
    if len(episode.novel_support_flow_ids) == 0:
        raise AppException(
            message="Adaptation episode contains no novel support flow IDs.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="EMPTY_NOVEL_SUPPORT",
        )

    novel_tensor, novel_fids = _extract_tensor_and_flow_ids(
        novel_support_embeddings,
        expected_dim=known_bank.embedding_dim,
    )
    assert novel_fids is not None

    row_by_fid = {int(fid): idx for idx, fid in enumerate(novel_fids.tolist())}
    label_by_fid = {
        int(fid): lbl
        for fid, lbl in zip(edge_labels.flow_ids.tolist(), edge_labels.raw_labels, strict=True)
    }

    selected_rows: list[int] = []
    selected_labels: list[str] = []
    for fid in episode.novel_support_flow_ids.tolist():
        fid_int = int(fid)
        row_idx = row_by_fid.get(fid_int)
        if row_idx is None:
            raise AppException(
                message=f"Novel support flow_id {fid_int} not found in extracted embeddings.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="MISSING_SUPPORT_FLOW_IDS",
            )
        lbl = label_by_fid.get(fid_int)
        if lbl is None or not str(lbl).strip():
            raise AppException(
                message=f"Novel support flow_id {fid_int} has no ground-truth label.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_SUPPORT_LABEL",
            )
        if lbl in known_bank.known_classes:
            raise AppException(
                message=f"Novel support class '{lbl}' collides with an existing known class.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="NOVEL_CLASS_COLLISION",
            )
        selected_rows.append(row_idx)
        selected_labels.append(lbl)

    novel_subset = novel_tensor[selected_rows]
    novel_classes, novel_protos, novel_counts = _compute_class_prototypes(
        novel_subset,
        selected_labels,
    )

    combined_names = (*known_bank.known_classes, *novel_classes)
    combined_protos = torch.cat([known_bank.prototypes.clone(), novel_protos], dim=0)
    combined_counts = dict(known_bank.support_counts)
    combined_counts.update(novel_counts)

    return PrototypeBank(
        class_names=combined_names,
        prototypes=combined_protos,
        support_counts=combined_counts,
        known_classes=known_bank.known_classes,
        novel_classes=novel_classes,
        embedding_dim=known_bank.embedding_dim,
    )

def classify_with_prototypes(
    bank: PrototypeBank,
    query_embeddings: ExtractedEmbeddings | torch.Tensor,
    *,
    expected_dim: int | None = None,
) -> PrototypePredictionResult:
    dim = expected_dim if expected_dim is not None else bank.embedding_dim
    query_tensor, flow_ids = _extract_tensor_and_flow_ids(query_embeddings, expected_dim=dim)

    num_queries = int(query_tensor.shape[0])
    num_classes = len(bank.class_names)
    if num_queries == 0:
        return PrototypePredictionResult(
            predicted_classes=(),
            max_similarities=np.empty((0,), dtype=np.float32),
            similarity_matrix=np.empty((0, num_classes), dtype=np.float32),
            class_names=bank.class_names,
            flow_ids=flow_ids,
        )

    query_norm = l2_normalize_embeddings(query_tensor)
    sims = torch.clamp(query_norm @ bank.prototypes.T, min=-1.0, max=1.0)
    max_vals, max_indices = torch.max(sims, dim=-1)

    predicted_classes = tuple(bank.class_names[int(idx)] for idx in max_indices.tolist())
    return PrototypePredictionResult(
        predicted_classes=predicted_classes,
        max_similarities=max_vals.detach().cpu().numpy().astype(np.float32),
        similarity_matrix=sims.detach().cpu().numpy().astype(np.float32),
        class_names=bank.class_names,
        flow_ids=flow_ids,
    )
