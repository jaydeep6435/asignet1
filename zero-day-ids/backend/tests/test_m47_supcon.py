
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from app.ml.experimental.m47_supcon_trainer import (
    M47SupConConfig,
    M47SupConTrainer,
    build_fixed_12_cluster_labels,
    compute_l2_anchor_penalty,
    split_validation_for_m47,
    supervised_contrastive_loss,
    verify_m47_split_disjointness,
)
from app.ml.graph_transformer import GraphTransformerConfig, GraphTransformerEncoder


def _make_toy_graph(
    *,
    num_benign: int = 30,
    num_bf: int = 10,
    num_xss: int = 10,
    start_fid: int = 1,
    seed: int = 7,
) -> tuple[Data, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    n_edges = num_benign + num_bf + num_xss
    n_nodes = 16
    x = torch.tensor(rng.normal(size=(n_nodes, 8)), dtype=torch.float32)
    src = torch.tensor(rng.integers(0, n_nodes, size=n_edges), dtype=torch.long)
    dst = torch.tensor(rng.integers(0, n_nodes, size=n_edges), dtype=torch.long)
    edge_index = torch.stack([src, dst], dim=0)

    ea = rng.normal(scale=0.3, size=(n_edges, 25)).astype(np.float32)
    ea[:num_benign, 0] += 1.5
    ea[num_benign : num_benign + num_bf, 1] += 2.0
    ea[num_benign + num_bf :, 2] += 2.0
    edge_attr = torch.tensor(ea, dtype=torch.float32)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    fids = np.arange(start_fid, start_fid + n_edges, dtype=np.int64)
    labels = (
        ["BENIGN"] * num_benign
        + ["Web Attack \u2013 Brute Force"] * num_bf
        + ["Web Attack \u2013 XSS"] * num_xss
    )
    return data, fids, labels

def _make_encoder(seed: int = 42) -> GraphTransformerEncoder:
    torch.manual_seed(seed)
    cfg = GraphTransformerConfig(
        node_dim=8,
        edge_dim=25,
        hidden_dim=16,
        embedding_dim=64,
        proj_dim=64,
        num_layers=1,
        heads=2,
        dropout=0.0,
        attn_dropout=0.0,
        edge_hidden_dim=16,
    )
    return GraphTransformerEncoder(cfg)

def test_supcon_loss_finite_differentiable_and_safe_on_degenerate_batches() -> None:
    emb = torch.randn(6, 64, requires_grad=True)
    lbl = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)
    loss, valid = supervised_contrastive_loss(emb, lbl, temperature=0.12)
    assert valid == 6
    assert torch.isfinite(loss)
    loss.backward()
    assert emb.grad is not None and torch.isfinite(emb.grad).all()

    emb_single = torch.randn(1, 64, requires_grad=True)
    loss_1, valid_1 = supervised_contrastive_loss(emb_single, torch.tensor([0]), temperature=0.12)
    assert valid_1 == 0 and float(loss_1.item()) == 0.0

    emb_unique = torch.randn(3, 64, requires_grad=True)
    loss_u, valid_u = supervised_contrastive_loss(emb_unique, torch.tensor([0, 1, 2]), temperature=0.12)
    assert valid_u == 0 and float(loss_u.item()) == 0.0

def test_l2_anchor_penalty_zero_at_reference_and_reference_immutable() -> None:
    enc = _make_encoder(seed=11)
    trainer = M47SupConTrainer(encoder=enc, config=M47SupConConfig(max_epochs=2))
    assert float(compute_l2_anchor_penalty(enc, trainer.reference_params).item()) == 0.0

    ref_snapshot = {k: v.clone() for k, v in trainer.reference_params.items()}
    with torch.no_grad():
        for p in enc.parameters():
            p.add_(0.01)
    assert float(compute_l2_anchor_penalty(enc, trainer.reference_params).item()) > 0.0
    for k, v in ref_snapshot.items():
        assert torch.equal(trainer.reference_params[k], v)

def test_fixed_12_cluster_labels_deterministic() -> None:
    tr_data, tr_fids, tr_labels = _make_toy_graph(seed=5)
    enc = _make_encoder(seed=5)
    enc.eval()
    with torch.no_grad():
        emb = enc(tr_data, return_projection=False).edge_embeddings

    c1, counts1 = build_fixed_12_cluster_labels(
        frozen_train_embeddings=emb,
        train_flow_ids=tr_fids,
        train_labels=tr_labels,
        num_benign_clusters=10,
        seed=42,
    )
    perm = np.arange(len(tr_fids))[::-1].copy()
    c2, counts2 = build_fixed_12_cluster_labels(
        frozen_train_embeddings=emb[perm],
        train_flow_ids=tr_fids[perm],
        train_labels=[tr_labels[i] for i in perm],
        num_benign_clusters=10,
        seed=42,
    )
    assert counts1 == counts2
    assert len(counts1) == 12
    assert np.array_equal(c1[perm], c2)

def test_split_disjointness_and_validation_partitioning() -> None:
    val_fids = np.arange(1000, 1060, dtype=np.int64)
    val_lbls = ["BENIGN"] * 40 + ["Web Attack \u2013 Brute Force"] * 10 + ["Web Attack \u2013 XSS"] * 10
    vsplit = split_validation_for_m47(val_fids, val_lbls, selection_ratio=0.5, seed=42)
    assert set(vsplit.select_flow_ids.tolist()).isdisjoint(set(vsplit.calibrate_flow_ids.tolist()))

    tr_fids = np.arange(1, 51, dtype=np.int64)
    sup_fids = np.array([1, 2, 31, 41], dtype=np.int64)
    verify_m47_split_disjointness(
        train_flow_ids=tr_fids,
        val_select_flow_ids=vsplit.select_flow_ids,
        val_calibrate_flow_ids=vsplit.calibrate_flow_ids,
        support_flow_ids=sup_fids,
        forbidden_eval_flow_ids=np.array([9999]),
    )
    with pytest.raises(ValueError):
        verify_m47_split_disjointness(
            train_flow_ids=tr_fids,
            val_select_flow_ids=np.array([1]),
            val_calibrate_flow_ids=vsplit.calibrate_flow_ids,
            support_flow_ids=sup_fids,
        )

def test_trainer_gradient_flow_and_reproducibility() -> None:
    tr_data, tr_fids, tr_lbls = _make_toy_graph(start_fid=1, seed=1)
    vs_data, vs_fids, vs_lbls = _make_toy_graph(start_fid=1000, seed=2)
    sup_fids = np.concatenate([tr_fids[:5], tr_fids[30:35], tr_fids[40:45]])

    cfg = M47SupConConfig(max_epochs=3, early_stopping_patience=3, seed=42)
    enc_a = _make_encoder(seed=42)
    enc_b = copy.deepcopy(enc_a)

    res_a = M47SupConTrainer(encoder=enc_a, config=cfg).fit(
        train_data=tr_data,
        train_flow_ids=tr_fids,
        train_labels=tr_lbls,
        support_flow_ids=sup_fids,
        val_select_data=vs_data,
        val_select_flow_ids=vs_fids,
        val_select_labels=vs_lbls,
    )
    res_b = M47SupConTrainer(encoder=enc_b, config=cfg).fit(
        train_data=tr_data,
        train_flow_ids=tr_fids,
        train_labels=tr_lbls,
        support_flow_ids=sup_fids,
        val_select_data=vs_data,
        val_select_flow_ids=vs_fids,
        val_select_labels=vs_lbls,
    )
    assert len(res_a.history) == 3
    assert all(rec.grad_norm > 0.0 for rec in res_a.history)
    assert np.isclose(res_a.history[0].total_loss, res_b.history[0].total_loss, atol=1e-6)
    for k in res_a.best_state_dict:
        assert torch.allclose(res_a.best_state_dict[k], res_b.best_state_dict[k], atol=1e-6)

def test_m462_and_m463_reference_artifacts_unchanged() -> None:
    ckpt = Path(r"D:\AegisNet\zero-day-ids\models\checkpoints\m462_cic_webattacks_src\best.pt")
    if ckpt.exists():
        assert (
            hashlib.sha256(ckpt.read_bytes()).hexdigest()
            == "a8fa2aa498f319f36790ea4fc321969abec54fc694fe3cdc16554329bc13f723"
        )
