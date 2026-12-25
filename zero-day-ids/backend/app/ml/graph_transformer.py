
from __future__ import annotations

from dataclasses import dataclass

import torch
from fastapi import status
from pydantic import BaseModel, Field, model_validator
from torch import Tensor, nn
from torch_geometric.data import Data
from torch_geometric.nn import TransformerConv

from app.core.exceptions import AppException


class GraphTransformerConfig(BaseModel):

    node_dim: int = Field(ge=1)
    edge_dim: int = Field(ge=1)
    hidden_dim: int = Field(default=64, ge=4)
    edge_hidden_dim: int = Field(default=64, ge=4)
    embedding_dim: int = Field(default=64, ge=4)
    proj_dim: int = Field(default=64, ge=4)
    num_layers: int = Field(default=2, ge=1)
    heads: int = Field(default=4, ge=1)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    attn_dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    beta: bool = Field(default=True)

    @model_validator(mode="after")
    def _validate_head_divisibility(self) -> GraphTransformerConfig:
        if self.hidden_dim % self.heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by heads ({self.heads})."
            )
        return self

@dataclass(frozen=True)
class GraphTransformerOutput:

    node_embeddings: Tensor
    edge_embeddings: Tensor
    projected_embeddings: Tensor | None = None

class GraphTransformerBlock(nn.Module):

    def __init__(
        self,
        *,
        hidden_dim: int,
        edge_hidden_dim: int,
        heads: int,
        dropout: float,
        attn_dropout: float,
        beta: bool,
    ) -> None:
        super().__init__()
        if hidden_dim % heads != 0:
            raise AppException(
                message=f"hidden_dim ({hidden_dim}) must be divisible by heads ({heads}).",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_MODEL_CONFIG",
            )
        self.conv = TransformerConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim // heads,
            heads=heads,
            concat=True,
            beta=beta,
            dropout=attn_dropout,
            edge_dim=edge_hidden_dim,
            root_weight=True,
        )
        self.attn_dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ffn_dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        attn_out = self.conv(x, edge_index, edge_attr=edge_attr)
        h = self.norm1(x + self.attn_dropout(attn_out))
        ffn_out = self.ffn(h)
        return self.norm2(h + self.ffn_dropout(ffn_out))

class GraphTransformerEncoder(nn.Module):

    def __init__(self, config: GraphTransformerConfig) -> None:
        super().__init__()
        self.config = config

        self.node_proj = nn.Sequential(
            nn.Linear(config.node_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.edge_proj = nn.Sequential(
            nn.Linear(config.edge_dim, config.edge_hidden_dim),
            nn.LayerNorm(config.edge_hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )

        self.layers = nn.ModuleList(
            [
                GraphTransformerBlock(
                    hidden_dim=config.hidden_dim,
                    edge_hidden_dim=config.edge_hidden_dim,
                    heads=config.heads,
                    dropout=config.dropout,
                    attn_dropout=config.attn_dropout,
                    beta=config.beta,
                )
                for _ in range(config.num_layers)
            ]
        )

        readout_in_dim = (2 * config.hidden_dim) + config.edge_hidden_dim
        self.edge_readout = nn.Sequential(
            nn.Linear(readout_in_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.embedding_dim),
        )

        self.projection_head = nn.Sequential(
            nn.Linear(config.embedding_dim, config.proj_dim),
            nn.GELU(),
            nn.Linear(config.proj_dim, config.proj_dim),
        )

    def _validate_inputs(self, data: Data) -> tuple[Tensor, Tensor, Tensor]:
        if data.x is None or data.edge_index is None or data.edge_attr is None:
            raise AppException(
                message="Graph Data must define x, edge_index, and edge_attr.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_GRAPH_TENSORS",
            )
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr

        if x.ndim != 2 or int(x.shape[1]) != self.config.node_dim:
            raise AppException(
                message=f"Expected node feature shape [N, {self.config.node_dim}], got {tuple(x.shape)}.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_NODE_FEATURE_DIM",
            )
        if edge_index.ndim != 2 or int(edge_index.shape[0]) != 2:
            raise AppException(
                message=f"Expected edge_index shape [2, E], got {tuple(edge_index.shape)}.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_EDGE_INDEX_SHAPE",
            )
        if edge_attr.ndim != 2 or int(edge_attr.shape[1]) != self.config.edge_dim:
            raise AppException(
                message=f"Expected edge_attr shape [E, {self.config.edge_dim}], got {tuple(edge_attr.shape)}.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_EDGE_FEATURE_DIM",
            )
        if int(edge_attr.shape[0]) != int(edge_index.shape[1]):
            raise AppException(
                message="edge_attr row count must match edge_index edge count.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="EDGE_COUNT_MISMATCH",
            )
        return x, edge_index, edge_attr

    def forward(
        self,
        data: Data,
        *,
        return_projection: bool = True,
    ) -> GraphTransformerOutput:
        x, edge_index, edge_attr = self._validate_inputs(data)

        h_nodes = self.node_proj(x)
        h_edges = self.edge_proj(edge_attr)

        for layer in self.layers:
            h_nodes = layer(h_nodes, edge_index, h_edges)

        num_edges = int(edge_index.shape[1])
        if num_edges == 0:
            edge_embeddings = torch.empty(
                (0, self.config.embedding_dim),
                dtype=h_nodes.dtype,
                device=h_nodes.device,
            )
            projected = (
                torch.empty(
                    (0, self.config.proj_dim),
                    dtype=h_nodes.dtype,
                    device=h_nodes.device,
                )
                if return_projection
                else None
            )
            return GraphTransformerOutput(
                node_embeddings=h_nodes,
                edge_embeddings=edge_embeddings,
                projected_embeddings=projected,
            )

        src_idx = edge_index[0]
        dst_idx = edge_index[1]
        directed_edge_input = torch.cat([h_nodes[src_idx], h_nodes[dst_idx], h_edges], dim=-1)
        edge_embeddings = self.edge_readout(directed_edge_input)
        projected = self.projection_head(edge_embeddings) if return_projection else None

        return GraphTransformerOutput(
            node_embeddings=h_nodes,
            edge_embeddings=edge_embeddings,
            projected_embeddings=projected,
        )

    def forward_target_edges_layerwise(
        self,
        *,
        x: Tensor,
        edge_attr: Tensor,
        layer_edge_indices: tuple[Tensor, ...],
        layer_edge_attr_indices: tuple[Tensor, ...],
        target_src_nodes: Tensor,
        target_dst_nodes: Tensor,
        target_edge_indices: Tensor,
    ) -> Tensor:
        if len(layer_edge_indices) != len(self.layers) or len(layer_edge_attr_indices) != len(self.layers):
            raise AppException(
                message="Per-layer edge index tuples must match encoder num_layers.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_GRAPH_TENSORS",
            )

        h_nodes = self.node_proj(x)
        h_edges = self.edge_proj(edge_attr)

        for layer, e_idx, ea_idx in zip(
            self.layers, layer_edge_indices, layer_edge_attr_indices, strict=True
        ):
            h_nodes = layer(h_nodes, e_idx, h_edges[ea_idx])

        directed_edge_input = torch.cat(
            [
                h_nodes[target_src_nodes],
                h_nodes[target_dst_nodes],
                h_edges[target_edge_indices],
            ],
            dim=-1,
        )
        return self.edge_readout(directed_edge_input)
