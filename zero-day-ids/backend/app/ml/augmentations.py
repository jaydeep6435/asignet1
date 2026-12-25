
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from fastapi import status
from pydantic import BaseModel, Field, field_validator
from torch_geometric.data import Data

from app.core.exceptions import AppException
from app.ml.pyg_adapter import identify_continuous_edge_indices


class AugmentationConfig(BaseModel):

    edge_dropout_p: float = Field(default=0.1, ge=0.0, lt=1.0)
    edge_feature_mask_p: float = Field(default=0.15, ge=0.0, le=1.0)
    node_feature_mask_p: float = Field(default=0.1, ge=0.0, le=1.0)
    feature_noise_std: float = Field(default=0.0, ge=0.0, le=5.0)
    enable_feature_noise: bool = Field(default=False)

    @field_validator("edge_dropout_p", "edge_feature_mask_p", "node_feature_mask_p", "feature_noise_std")
    @classmethod
    def _validate_finite(cls, value: float) -> float:
        if not torch.isfinite(torch.tensor(value, dtype=torch.float64)):
            raise ValueError("Augmentation parameter must be finite.")
        return float(value)

@dataclass(frozen=True)
class AugmentedGraphView:

    data: Data
    surviving_edge_indices: torch.Tensor

class SubgraphSamplerProtocol(Protocol):

    def sample(self, data: Data, *, seed: int) -> AugmentedGraphView:
        ...

def make_torch_generator(seed: int) -> torch.Generator:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    return generator

def _clone_data(data: Data) -> Data:
    if data.x is None or data.edge_index is None or data.edge_attr is None:
        raise AppException(
            message="PyG Data must define x, edge_index, and edge_attr.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_GRAPH_TENSORS",
        )
    return Data(
        x=data.x.clone(),
        edge_index=data.edge_index.clone(),
        edge_attr=data.edge_attr.clone(),
        num_nodes=int(data.x.shape[0]),
    )

def _default_surviving_indices(num_edges: int) -> torch.Tensor:
    return torch.arange(num_edges, dtype=torch.int64)

def mask_edge_features(
    data: Data,
    *,
    p: float,
    generator: torch.Generator,
    surviving_edge_indices: torch.Tensor | None = None,
) -> AugmentedGraphView:
    if not (0.0 <= p <= 1.0):
        raise AppException(
            message="edge_feature_mask_p must be in [0.0, 1.0].",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_AUGMENTATION_CONFIG",
        )
    cloned = _clone_data(data)
    num_edges = int(cloned.edge_index.shape[1])
    provenance = (
        surviving_edge_indices.clone()
        if surviving_edge_indices is not None
        else _default_surviving_indices(num_edges)
    )

    if p > 0.0 and cloned.edge_attr.numel() > 0:
        keep_mask = torch.rand(
            cloned.edge_attr.shape,
            generator=generator,
            dtype=torch.float32,
        ) >= p
        cloned.edge_attr = cloned.edge_attr * keep_mask.to(dtype=cloned.edge_attr.dtype)

    return AugmentedGraphView(data=cloned, surviving_edge_indices=provenance)

def mask_node_features(
    data: Data,
    *,
    p: float,
    generator: torch.Generator,
    surviving_edge_indices: torch.Tensor | None = None,
) -> AugmentedGraphView:
    if not (0.0 <= p <= 1.0):
        raise AppException(
            message="node_feature_mask_p must be in [0.0, 1.0].",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_AUGMENTATION_CONFIG",
        )
    cloned = _clone_data(data)
    num_edges = int(cloned.edge_index.shape[1])
    provenance = (
        surviving_edge_indices.clone()
        if surviving_edge_indices is not None
        else _default_surviving_indices(num_edges)
    )

    if p > 0.0 and cloned.x.numel() > 0:
        keep_mask = torch.rand(
            cloned.x.shape,
            generator=generator,
            dtype=torch.float32,
        ) >= p
        cloned.x = cloned.x * keep_mask.to(dtype=cloned.x.dtype)

    return AugmentedGraphView(data=cloned, surviving_edge_indices=provenance)

def drop_edges(
    data: Data,
    *,
    p: float,
    generator: torch.Generator,
    surviving_edge_indices: torch.Tensor | None = None,
) -> AugmentedGraphView:
    if not (0.0 <= p < 1.0):
        raise AppException(
            message="edge_dropout_p must be in [0.0, 1.0).",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_AUGMENTATION_CONFIG",
        )
    cloned = _clone_data(data)
    num_edges = int(cloned.edge_index.shape[1])
    base_provenance = (
        surviving_edge_indices.clone()
        if surviving_edge_indices is not None
        else _default_surviving_indices(num_edges)
    )

    if p == 0.0 or num_edges == 0:
        return AugmentedGraphView(data=cloned, surviving_edge_indices=base_provenance)

    keep_mask = torch.rand((num_edges,), generator=generator, dtype=torch.float32) >= p
    kept_positions = torch.nonzero(keep_mask, as_tuple=False).view(-1)

    if kept_positions.numel() == 0:
        feature_dim = int(cloned.edge_attr.shape[1])
        cloned.edge_index = torch.empty((2, 0), dtype=torch.int64)
        cloned.edge_attr = torch.empty((0, feature_dim), dtype=cloned.edge_attr.dtype)
        return AugmentedGraphView(
            data=cloned,
            surviving_edge_indices=torch.empty((0,), dtype=torch.int64),
        )

    cloned.edge_index = cloned.edge_index[:, kept_positions]
    cloned.edge_attr = cloned.edge_attr[kept_positions, :]
    new_provenance = base_provenance[kept_positions]
    return AugmentedGraphView(data=cloned, surviving_edge_indices=new_provenance)

def perturb_continuous_features(
    data: Data,
    *,
    std: float,
    generator: torch.Generator,
    continuous_edge_feature_indices: tuple[int, ...] | list[int] | None = None,
    edge_feature_names: tuple[str, ...] | list[str] | None = None,
    surviving_edge_indices: torch.Tensor | None = None,
) -> AugmentedGraphView:
    if std < 0.0:
        raise AppException(
            message="feature_noise_std must be non-negative.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_AUGMENTATION_CONFIG",
        )
    cloned = _clone_data(data)
    num_edges = int(cloned.edge_index.shape[1])
    provenance = (
        surviving_edge_indices.clone()
        if surviving_edge_indices is not None
        else _default_surviving_indices(num_edges)
    )

    if std == 0.0 or num_edges == 0:
        return AugmentedGraphView(data=cloned, surviving_edge_indices=provenance)

    if continuous_edge_feature_indices is None:
        if edge_feature_names is None:
            raise AppException(
                message="Continuous edge feature indices or feature names are required for perturbation.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="MISSING_CONTINUOUS_FEATURE_SPEC",
            )
        resolved_indices = identify_continuous_edge_indices(edge_feature_names)
    else:
        resolved_indices = tuple(int(i) for i in continuous_edge_feature_indices)

    feature_dim = int(cloned.edge_attr.shape[1])
    for idx in resolved_indices:
        if idx < 0 or idx >= feature_dim:
            raise AppException(
                message=f"Continuous feature index {idx} out of bounds for edge_attr width {feature_dim}.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_CONTINUOUS_FEATURE_INDEX",
            )

    if len(resolved_indices) > 0:
        col_idx = torch.tensor(resolved_indices, dtype=torch.int64)
        noise = torch.randn(
            (num_edges, len(resolved_indices)),
            generator=generator,
            dtype=cloned.edge_attr.dtype,
        ) * float(std)
        cloned.edge_attr[:, col_idx] = cloned.edge_attr[:, col_idx] + noise

    return AugmentedGraphView(data=cloned, surviving_edge_indices=provenance)

def apply_augmentations(
    data: Data,
    config: AugmentationConfig,
    *,
    seed: int,
    continuous_edge_feature_indices: tuple[int, ...] | list[int] | None = None,
    edge_feature_names: tuple[str, ...] | list[str] | None = None,
) -> AugmentedGraphView:
    generator = make_torch_generator(seed)
    view = drop_edges(data, p=config.edge_dropout_p, generator=generator)
    view = mask_edge_features(
        view.data,
        p=config.edge_feature_mask_p,
        generator=generator,
        surviving_edge_indices=view.surviving_edge_indices,
    )
    view = mask_node_features(
        view.data,
        p=config.node_feature_mask_p,
        generator=generator,
        surviving_edge_indices=view.surviving_edge_indices,
    )
    if config.enable_feature_noise and config.feature_noise_std > 0.0:
        view = perturb_continuous_features(
            view.data,
            std=config.feature_noise_std,
            generator=generator,
            continuous_edge_feature_indices=continuous_edge_feature_indices,
            edge_feature_names=edge_feature_names,
            surviving_edge_indices=view.surviving_edge_indices,
        )
    return view
