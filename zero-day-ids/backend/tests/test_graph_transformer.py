
from __future__ import annotations

import pytest
import torch
from pydantic import ValidationError
from torch_geometric.data import Data

from app.core.exceptions import AppException
from app.ml.graph_transformer import GraphTransformerConfig, GraphTransformerEncoder


def _make_sample_graph(*, num_nodes: int = 4, node_dim: int = 8, edge_dim: int = 10) -> Data:
    torch.manual_seed(42)
    x = torch.randn((num_nodes, node_dim), dtype=torch.float32)
    edge_index = torch.tensor([[0, 0, 1, 2], [1, 1, 2, 3]], dtype=torch.int64)
    edge_attr = torch.randn((4, edge_dim), dtype=torch.float32)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, num_nodes=num_nodes)

def test_graph_transformer_shapes_and_projection_separation() -> None:
    cfg = GraphTransformerConfig(node_dim=8, edge_dim=10)
    encoder = GraphTransformerEncoder(cfg)
    encoder.eval()
    data = _make_sample_graph()

    out = encoder(data, return_projection=True)
    assert out.node_embeddings.shape == (4, 64)
    assert out.edge_embeddings.shape == (4, 64)
    assert out.projected_embeddings is not None
    assert out.projected_embeddings.shape == (4, 64)
    assert not torch.equal(out.edge_embeddings, out.projected_embeddings)

    out_no_proj = encoder(data, return_projection=False)
    assert out_no_proj.projected_embeddings is None
    assert torch.allclose(out_no_proj.edge_embeddings, out.edge_embeddings)

def test_graph_transformer_empty_edge_set() -> None:
    cfg = GraphTransformerConfig(node_dim=8, edge_dim=10)
    encoder = GraphTransformerEncoder(cfg)
    encoder.eval()

    empty_edges = Data(
        x=torch.randn((3, 8), dtype=torch.float32),
        edge_index=torch.empty((2, 0), dtype=torch.int64),
        edge_attr=torch.empty((0, 10), dtype=torch.float32),
        num_nodes=3,
    )
    out = encoder(empty_edges, return_projection=True)
    assert out.node_embeddings.shape == (3, 64)
    assert out.edge_embeddings.shape == (0, 64)
    assert out.projected_embeddings is not None
    assert out.projected_embeddings.shape == (0, 64)

def test_graph_transformer_preserves_directedness_and_edge_features() -> None:
    torch.manual_seed(7)
    cfg = GraphTransformerConfig(node_dim=8, edge_dim=10, dropout=0.0, attn_dropout=0.0)
    encoder = GraphTransformerEncoder(cfg)
    encoder.eval()

    x = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    edge_attr = torch.ones((1, 10), dtype=torch.float32)

    forward_graph = Data(
        x=x,
        edge_index=torch.tensor([[0], [1]], dtype=torch.int64),
        edge_attr=edge_attr,
        num_nodes=2,
    )
    reversed_graph = Data(
        x=x,
        edge_index=torch.tensor([[1], [0]], dtype=torch.int64),
        edge_attr=edge_attr,
        num_nodes=2,
    )

    out_fwd = encoder(forward_graph)
    out_rev = encoder(reversed_graph)
    assert not torch.allclose(out_fwd.edge_embeddings, out_rev.edge_embeddings)
    assert not torch.allclose(out_fwd.node_embeddings, out_rev.node_embeddings)

    modified_edge_attr = forward_graph.clone()
    modified_edge_attr.edge_attr = edge_attr * 5.0
    out_mod = encoder(modified_edge_attr)
    assert not torch.allclose(out_fwd.edge_embeddings, out_mod.edge_embeddings)

def test_graph_transformer_gradient_propagation() -> None:
    cfg = GraphTransformerConfig(node_dim=8, edge_dim=10)
    encoder = GraphTransformerEncoder(cfg)
    encoder.train()
    data = _make_sample_graph()

    out = encoder(data, return_projection=True)
    assert out.projected_embeddings is not None
    loss = out.projected_embeddings.pow(2).mean()
    loss.backward()

    for name, param in encoder.named_parameters():
        assert param.requires_grad
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"

def test_graph_transformer_validation_errors() -> None:
    with pytest.raises(ValidationError):
        GraphTransformerConfig(node_dim=8, edge_dim=10, hidden_dim=65, heads=4)

    encoder = GraphTransformerEncoder(GraphTransformerConfig(node_dim=8, edge_dim=10))
    bad_node = Data(
        x=torch.randn((2, 5), dtype=torch.float32),
        edge_index=torch.tensor([[0], [1]], dtype=torch.int64),
        edge_attr=torch.randn((1, 10), dtype=torch.float32),
    )
    with pytest.raises(AppException) as exc_node:
        encoder(bad_node)
    assert exc_node.value.error_code == "INVALID_NODE_FEATURE_DIM"

    bad_edge = Data(
        x=torch.randn((2, 8), dtype=torch.float32),
        edge_index=torch.tensor([[0], [1]], dtype=torch.int64),
        edge_attr=torch.randn((1, 3), dtype=torch.float32),
    )
    with pytest.raises(AppException) as exc_edge:
        encoder(bad_edge)
    assert exc_edge.value.error_code == "INVALID_EDGE_FEATURE_DIM"
