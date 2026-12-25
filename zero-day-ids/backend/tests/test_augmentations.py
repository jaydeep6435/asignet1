
from __future__ import annotations

import pytest
import torch
from torch_geometric.data import Data

from app.core.exceptions import AppException
from app.ml.augmentations import (
    AugmentationConfig,
    apply_augmentations,
    drop_edges,
    make_torch_generator,
    mask_edge_features,
    mask_node_features,
    perturb_continuous_features,
)
from app.services.preprocessing_service import NUMERIC_FEATURE_COLUMNS


def _make_sample_pyg_data() -> tuple[Data, tuple[str, ...]]:
    edge_names = (*NUMERIC_FEATURE_COLUMNS, "protocol_TCP", "protocol_UDP")
    num_nodes = 4
    num_edges = 6
    x = torch.arange(1, num_nodes * 8 + 1, dtype=torch.float32).reshape(num_nodes, 8)
    edge_index = torch.tensor(
        [[0, 0, 1, 2, 2, 3], [1, 1, 2, 2, 3, 0]],
        dtype=torch.int64,
    )
    edge_attr = torch.zeros((num_edges, len(edge_names)), dtype=torch.float32)
    for idx in range(num_edges):
        edge_attr[idx, : len(NUMERIC_FEATURE_COLUMNS)] = float(idx + 1)
        if idx % 2 == 0:
            edge_attr[idx, -2] = 1.0
        else:
            edge_attr[idx, -1] = 1.0
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, num_nodes=num_nodes)
    return data, edge_names

def test_augmentations_do_not_mutate_input() -> None:
    data, edge_names = _make_sample_pyg_data()
    x_orig = data.x.clone()
    ei_orig = data.edge_index.clone()
    ea_orig = data.edge_attr.clone()

    cfg = AugmentationConfig(
        edge_dropout_p=0.3,
        edge_feature_mask_p=0.4,
        node_feature_mask_p=0.4,
        feature_noise_std=0.25,
        enable_feature_noise=True,
    )
    _ = apply_augmentations(data, cfg, seed=123, edge_feature_names=edge_names)

    assert torch.equal(data.x, x_orig)
    assert torch.equal(data.edge_index, ei_orig)
    assert torch.equal(data.edge_attr, ea_orig)

def test_fixed_seed_determinism_and_different_seed_variation() -> None:
    data, edge_names = _make_sample_pyg_data()
    cfg = AugmentationConfig(
        edge_dropout_p=0.35,
        edge_feature_mask_p=0.35,
        node_feature_mask_p=0.35,
        feature_noise_std=0.1,
        enable_feature_noise=True,
    )

    v1_a = apply_augmentations(data, cfg, seed=7, edge_feature_names=edge_names)
    v1_b = apply_augmentations(data, cfg, seed=7, edge_feature_names=edge_names)
    v2 = apply_augmentations(data, cfg, seed=999, edge_feature_names=edge_names)

    assert torch.equal(v1_a.data.x, v1_b.data.x)
    assert torch.equal(v1_a.data.edge_index, v1_b.data.edge_index)
    assert torch.equal(v1_a.data.edge_attr, v1_b.data.edge_attr)
    assert torch.equal(v1_a.surviving_edge_indices, v1_b.surviving_edge_indices)

    differs = (
        not torch.equal(v1_a.data.x, v2.data.x)
        or not torch.equal(v1_a.data.edge_index, v2.data.edge_index)
        or not torch.equal(v1_a.data.edge_attr, v2.data.edge_attr)
    )
    assert differs

def test_edge_and_node_feature_masking_preserve_topology() -> None:
    data, _ = _make_sample_pyg_data()

    edge_masked = mask_edge_features(data, p=0.5, generator=make_torch_generator(11))
    assert torch.equal(edge_masked.data.edge_index, data.edge_index)
    assert edge_masked.data.edge_attr.shape == data.edge_attr.shape
    assert int((edge_masked.data.edge_attr == 0).sum()) > int((data.edge_attr == 0).sum())

    node_masked = mask_node_features(data, p=0.5, generator=make_torch_generator(12))
    assert node_masked.data.num_nodes == data.num_nodes
    assert torch.equal(node_masked.data.edge_index, data.edge_index)
    assert int((node_masked.data.x == 0).sum()) > 0

def test_edge_dropout_alignment_direction_and_empty_survival() -> None:
    data, _ = _make_sample_pyg_data()
    dropped = drop_edges(data, p=0.5, generator=make_torch_generator(42))

    kept = dropped.surviving_edge_indices
    assert kept.dtype == torch.int64
    assert dropped.data.edge_index.shape == (2, kept.numel())
    assert dropped.data.edge_attr.shape == (kept.numel(), data.edge_attr.shape[1])

    assert torch.equal(dropped.data.edge_index, data.edge_index[:, kept])
    assert torch.equal(dropped.data.edge_attr, data.edge_attr[kept, :])

    empty_view = drop_edges(data, p=0.999999, generator=make_torch_generator(1))
    assert empty_view.data.edge_index.shape == (2, 0)
    assert empty_view.data.edge_index.dtype == torch.int64
    assert empty_view.data.edge_attr.shape == (0, data.edge_attr.shape[1])
    assert empty_view.data.edge_attr.dtype == torch.float32
    assert empty_view.surviving_edge_indices.shape == (0,)

def test_gaussian_perturbation_continuous_only_and_default_disabled() -> None:
    default_cfg = AugmentationConfig()
    assert default_cfg.enable_feature_noise is False
    assert default_cfg.feature_noise_std == 0.0

    data, edge_names = _make_sample_pyg_data()
    perturbed = perturb_continuous_features(
        data,
        std=0.5,
        generator=make_torch_generator(55),
        edge_feature_names=edge_names,
    )

    cont_width = len(NUMERIC_FEATURE_COLUMNS)
    assert not torch.equal(
        perturbed.data.edge_attr[:, :cont_width],
        data.edge_attr[:, :cont_width],
    )
    assert torch.equal(
        perturbed.data.edge_attr[:, cont_width:],
        data.edge_attr[:, cont_width:],
    )

    with pytest.raises(AppException) as exc_info:
        perturb_continuous_features(
            data,
            std=0.2,
            generator=make_torch_generator(55),
        )
    assert exc_info.value.error_code == "MISSING_CONTINUOUS_FEATURE_SPEC"
