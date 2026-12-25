
from __future__ import annotations

import math

import numpy as np
import torch
from fastapi import status

from app.core.exceptions import AppException
from app.ml.continual_contracts import (
    ClassAdaptationRequest,
    IncrementalUpdateResult,
    RegisteredClassEntry,
)
from app.ml.embedding_extractor import (
    ExtractedEmbeddings,
    extract_edge_embeddings,
    extract_partition_embeddings,
)
from app.ml.few_shot_episodes import normalize_label
from app.ml.graph_dataset import GraphFeaturePreprocessor, LoadedGraphArtifacts
from app.ml.graph_transformer import GraphTransformerEncoder
from app.ml.prototype_classifier import PrototypeBank, l2_normalize_embeddings
from app.ml.pyg_adapter import PyGGraphBundle

_ZERO_NORM_EPS = 1e-12

def initialize_class_registry(bank: PrototypeBank) -> tuple[RegisteredClassEntry, ...]:
    if len(bank.class_names) != int(bank.prototypes.shape[0]):
        raise AppException(
            message="PrototypeBank class_names count does not match prototypes row count.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_PROTOTYPE_BANK",
        )

    novel_set = set(bank.novel_classes)
    seen_norm: set[str] = set()
    entries: list[RegisteredClassEntry] = []

    for idx, cls_name in enumerate(bank.class_names):
        norm_name = normalize_label(cls_name)
        if norm_name in seen_norm:
            raise AppException(
                message=f"Duplicate normalized class name '{cls_name}' in existing PrototypeBank.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="CLASS_NAME_CONFLICT",
            )
        seen_norm.add(norm_name)
        role = "novel" if cls_name in novel_set else "known"
        entries.append(
            RegisteredClassEntry(
                class_id=idx,
                class_name=cls_name,
                normalized_name=norm_name,
                role=role,
                support_count=int(bank.support_counts.get(cls_name, 0)),
                prototype_index=idx,
            )
        )
    return tuple(entries)

def _validate_and_assign_class_identity(
    request: ClassAdaptationRequest,
    bank: PrototypeBank,
    registry: tuple[RegisteredClassEntry, ...],
) -> tuple[int, str]:
    norm_candidate = normalize_label(request.class_name)
    if norm_candidate == "unknown":
        raise AppException(
            message="Class name 'unknown' is reserved for out-of-distribution rejection.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="RESERVED_CLASS_NAME",
        )

    existing_norm_names = {normalize_label(c) for c in bank.class_names} | {
        e.normalized_name for e in registry
    }
    if norm_candidate in existing_norm_names:
        raise AppException(
            message=f"Class '{request.class_name}' conflicts with an existing registered class.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="CLASS_NAME_CONFLICT",
        )

    existing_ids = {e.class_id for e in registry}
    if request.class_id is not None:
        if request.class_id in existing_ids:
            raise AppException(
                message=f"Class ID {request.class_id} is already registered.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="CLASS_ID_CONFLICT",
            )
        assigned_id = int(request.class_id)
    else:
        assigned_id = max(existing_ids, default=-1) + 1

    return assigned_id, norm_candidate

def _validate_reviewed_support(request: ClassAdaptationRequest) -> tuple[int, ...]:
    if not request.support_examples:
        raise AppException(
            message="Support examples cannot be empty.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INSUFFICIENT_SUPPORT_FLOWS",
        )

    seen_fids: set[int] = set()
    ordered_fids: list[int] = []

    for ex in request.support_examples:
        if not ex.reviewed:
            raise AppException(
                message=f"Support flow_id {ex.flow_id} is not human-reviewed (reviewed=True required).",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="UNREVIEWED_SUPPORT_EXAMPLE",
            )
        if not ex.approved_by.strip():
            raise AppException(
                message=f"Support flow_id {ex.flow_id} is missing reviewer approval metadata (approved_by).",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="MISSING_REVIEW_METADATA",
            )
        fid = int(ex.flow_id)
        if fid in seen_fids:
            raise AppException(
                message=f"Duplicate support flow_id {fid} in ClassAdaptationRequest.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="DUPLICATE_SUPPORT_FLOW_IDS",
            )
        seen_fids.add(fid)
        ordered_fids.append(fid)

    if len(ordered_fids) < request.min_support_shots:
        raise AppException(
            message=(
                f"Received {len(ordered_fids)} distinct support flows, but "
                f"{request.min_support_shots} are required for class registration."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INSUFFICIENT_SUPPORT_FLOWS",
        )

    reserved_set = {int(fid) for fid in request.reserved_query_flow_ids}
    overlap = seen_fids & reserved_set
    if overlap:
        raise AppException(
            message=f"Support flow_ids overlap with reserved evaluation queries: {sorted(overlap)[:5]}.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="SUPPORT_QUERY_OVERLAP",
        )

    return tuple(ordered_fids)

def _select_and_validate_support_embeddings(
    extracted: ExtractedEmbeddings,
    support_flow_ids: tuple[int, ...],
    *,
    expected_dim: int,
) -> torch.Tensor:
    tensor = extracted.embeddings
    fids = extracted.flow_ids

    if tensor.ndim != 2 or int(tensor.shape[1]) != expected_dim:
        raise AppException(
            message=f"Expected embeddings shape [N, {expected_dim}], got {tuple(tensor.shape)}.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_EMBEDDING_DIM",
        )
    if len(fids) != int(tensor.shape[0]):
        raise AppException(
            message="ExtractedEmbeddings flow_ids length does not match embedding rows.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="FLOW_ID_MISMATCH",
        )
    if np.unique(fids).size != len(fids):
        raise AppException(
            message="ExtractedEmbeddings contains duplicate flow_id entries.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="AMBIGUOUS_FLOW_TRACEABILITY",
        )
    if not torch.isfinite(tensor).all():
        raise AppException(
            message="Extracted support embeddings contain NaN or Inf values.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="NON_FINITE_EMBEDDINGS",
        )

    row_by_fid = {int(fid): idx for idx, fid in enumerate(fids.tolist())}
    selected_indices: list[int] = []
    missing_fids: list[int] = []
    for fid in support_flow_ids:
        idx = row_by_fid.get(fid)
        if idx is None:
            missing_fids.append(fid)
        else:
            selected_indices.append(idx)

    if missing_fids:
        raise AppException(
            message=f"Missing embeddings for support flow_ids: {missing_fids[:5]}.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="MISSING_SUPPORT_EMBEDDINGS",
        )

    selected = tensor[selected_indices].detach().cpu().to(dtype=torch.float32)
    norms = torch.linalg.vector_norm(selected, dim=-1)
    if bool((norms <= _ZERO_NORM_EPS).any()):
        raise AppException(
            message="Zero-norm support embedding detected; cannot normalize prototype.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="ZERO_NORM_SUPPORT_EMBEDDING",
        )

    return selected

def _compute_normalized_prototype(support_tensor: torch.Tensor) -> tuple[torch.Tensor, float]:
    normalized_support = l2_normalize_embeddings(support_tensor)
    mean_vec = normalized_support.mean(dim=0, keepdim=True)
    mean_norm = float(torch.linalg.vector_norm(mean_vec, dim=-1).item())

    if not math.isfinite(mean_norm) or mean_norm <= _ZERO_NORM_EPS:
        raise AppException(
            message="Support embeddings cancel to a zero-norm class mean prototype.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="ZERO_NORM_PROTOTYPE",
        )

    final_proto = l2_normalize_embeddings(mean_vec).squeeze(0)
    final_norm = float(torch.linalg.vector_norm(final_proto).item())
    if not torch.isfinite(final_proto).all() or abs(final_norm - 1.0) > 1e-4:
        raise AppException(
            message="Normalized prototype validation failed.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="INVALID_PROTOTYPE",
        )
    return final_proto, final_norm

def add_confirmed_attack_class(
    *,
    existing_bank: PrototypeBank,
    request: ClassAdaptationRequest,
    class_registry: tuple[RegisteredClassEntry, ...] | None = None,
    support_embeddings: ExtractedEmbeddings | None = None,
    encoder: GraphTransformerEncoder | None = None,
    bundle: PyGGraphBundle | None = None,
    partition_view: LoadedGraphArtifacts | None = None,
    preprocessor: GraphFeaturePreprocessor | None = None,
    device: str = "cpu",
) -> IncrementalUpdateResult:
    registry = (
        class_registry if class_registry is not None else initialize_class_registry(existing_bank)
    )

    assigned_id, norm_name = _validate_and_assign_class_identity(request, existing_bank, registry)
    support_flow_ids = _validate_reviewed_support(request)

    if support_embeddings is not None:
        extracted = support_embeddings
    elif encoder is not None and bundle is not None:
        extracted = extract_edge_embeddings(encoder, bundle, device=device)
    elif encoder is not None and partition_view is not None and preprocessor is not None:
        extracted = extract_partition_embeddings(
            partition_view=partition_view,
            preprocessor=preprocessor,
            encoder=encoder,
            device=device,
        )
    else:
        raise AppException(
            message=(
                "Provide either pre-extracted support_embeddings or a frozen encoder with "
                "a PyGGraphBundle or partition_view+preprocessor."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="MISSING_EXTRACTION_SOURCE",
        )

    support_tensor = _select_and_validate_support_embeddings(
        extracted,
        support_flow_ids,
        expected_dim=existing_bank.embedding_dim,
    )
    new_proto, proto_norm = _compute_normalized_prototype(support_tensor)

    new_class_names = (*existing_bank.class_names, request.class_name)
    new_prototypes = torch.cat([existing_bank.prototypes.clone(), new_proto.unsqueeze(0)], dim=0)
    new_counts = dict(existing_bank.support_counts)
    new_counts[request.class_name] = len(support_flow_ids)
    new_novel_classes = (*existing_bank.novel_classes, request.class_name)

    updated_bank = PrototypeBank(
        class_names=new_class_names,
        prototypes=new_prototypes,
        support_counts=new_counts,
        known_classes=existing_bank.known_classes,
        novel_classes=new_novel_classes,
        embedding_dim=existing_bank.embedding_dim,
    )

    new_entry = RegisteredClassEntry(
        class_id=assigned_id,
        class_name=request.class_name,
        normalized_name=norm_name,
        role="novel",
        support_count=len(support_flow_ids),
        prototype_index=len(existing_bank.class_names),
        support_flow_ids=support_flow_ids,
    )
    updated_registry = (*registry, new_entry)
    class_id_by_name = {entry.class_name: entry.class_id for entry in updated_registry}

    return IncrementalUpdateResult(
        success=True,
        added_class_id=assigned_id,
        added_class_name=request.class_name,
        normalized_name=norm_name,
        support_count=len(support_flow_ids),
        support_flow_ids=support_flow_ids,
        updated_bank=updated_bank,
        updated_registry=updated_registry,
        class_id_by_name=class_id_by_name,
        prototype_norm=proto_norm,
        metadata={
            "previous_class_count": len(existing_bank.class_names),
            "new_class_count": len(new_class_names),
            "min_support_shots": request.min_support_shots,
        },
    )
