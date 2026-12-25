
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from app.ml.experimental.m48_subclass_head import (
    BF_CLASS,
    XSS_CLASS,
    M48SubclassConfig,
    SubclassProjectionHead,
    compute_subclass_prototypes,
    predict_m48_hierarchical,
    run_bf_xss_linear_probe,
    train_subclass_head,
)
from app.ml.experimental.m463_calibration import M463CalibrationResult, predict_m463
from app.ml.experimental.m463_multimodal_prototypes import MultiModalPrototypeBank
from app.ml.prototype_classifier import l2_normalize_embeddings


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def test_subclass_projection_head_shape_unit_norm_and_gradients() -> None:
    torch.manual_seed(42)
    head = SubclassProjectionHead(in_dim=64, hidden_dim=64, out_dim=32, dropout=0.1)
    x = l2_normalize_embeddings(torch.randn(16, 64))
    z = head(x)
    assert z.shape == (16, 32)
    norms = torch.linalg.norm(z, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    loss = z.pow(2).sum()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())

def test_train_subclass_head_separates_synthetic_subclasses_deterministically() -> None:
    rng = np.random.default_rng(7)
    base_bf = torch.zeros(64)
    base_bf[0] = 1.0
    base_xss = torch.zeros(64)
    base_xss[1] = 1.0

    tr_emb = []
    tr_lbl = []
    for _ in range(30):
        tr_emb.append(base_bf + 0.1 * torch.from_numpy(rng.normal(size=64)).float())
        tr_lbl.append(BF_CLASS)
        tr_emb.append(base_xss + 0.1 * torch.from_numpy(rng.normal(size=64)).float())
        tr_lbl.append(XSS_CLASS)
    tr_t = l2_normalize_embeddings(torch.stack(tr_emb))

    va_emb = l2_normalize_embeddings(
        torch.stack(
            [base_bf + 0.1 * torch.randn(64) for _ in range(10)]
            + [base_xss + 0.1 * torch.randn(64) for _ in range(10)]
        )
    )
    va_lbl = [BF_CLASS] * 10 + [XSS_CLASS] * 10

    cfg = M48SubclassConfig(max_epochs=15, batch_size_per_class=16, seed=42)
    res1 = train_subclass_head(
        train_embeddings=tr_t,
        train_labels=tr_lbl,
        val_select_embeddings=va_emb,
        val_select_labels=va_lbl,
        config=cfg,
    )
    res2 = train_subclass_head(
        train_embeddings=tr_t,
        train_labels=tr_lbl,
        val_select_embeddings=va_emb,
        val_select_labels=va_lbl,
        config=cfg,
    )
    assert res1.best_epoch >= 1
    assert res1.best_val_attack_macro_f1 >= 0.9
    for k in res1.best_state_dict:
        assert torch.allclose(res1.best_state_dict[k], res2.best_state_dict[k])

    probe = run_bf_xss_linear_probe(
        train_embeddings=tr_t,
        train_labels=tr_lbl,
        val_embeddings=va_emb,
        val_labels=va_lbl,
        seed=42,
    )
    assert probe["val_select"]["macro_f1"] >= 0.9

def test_hierarchical_inference_preserves_stage1_benign_and_unknown_parity() -> None:
    torch.manual_seed(0)
    p_ben = torch.zeros(64)
    p_ben[0] = 1.0
    p_bf = torch.zeros(64)
    p_bf[1] = 1.0
    p_xss = torch.zeros(64)
    p_xss[2] = 1.0
    protos = torch.stack([p_ben, p_bf, p_xss])

    bank = MultiModalPrototypeBank(
        class_names=("BENIGN", BF_CLASS, XSS_CLASS),
        normal_class="BENIGN",
        prototypes=protos,
        prototype_class_indices=(0, 1, 2),
        support_counts={"BENIGN": 1, BF_CLASS: 1, XSS_CLASS: 1},
        benign_subcluster_counts=(1,),
        benign_cluster_count=1,
        benign_support_flow_ids=(1,),
        benign_support_flow_ids_sha256="x",
        attack_support_flow_ids={BF_CLASS: (2,), XSS_CLASS: (3,)},
        embedding_dim=64,
    )
    cal = M463CalibrationResult(
        mode="global",
        global_threshold=0.80,
        class_thresholds={"BENIGN": 0.80, BF_CLASS: 0.80, XSS_CLASS: 0.80},
        margin_threshold=0.0,
        target_false_rejection_rate=0.05,
        actual_val_false_rejection_rate=0.05,
        num_validation_samples=10,
    )
    p_unk = torch.zeros(64)
    p_unk[10] = 1.0
    emb = torch.stack([p_ben, p_bf, p_unk])

    head = SubclassProjectionHead()
    mu_bf, mu_xss = compute_subclass_prototypes(head, torch.stack([p_bf, p_xss]), [BF_CLASS, XSS_CLASS])

    s1 = predict_m463(bank=bank, query_embeddings=emb, calibration=cal)
    h_strict = predict_m48_hierarchical(
        bank_m463=bank,
        calibration_m463=cal,
        frozen_embeddings=emb,
        head=head,
        mu_bf=mu_bf,
        mu_xss=mu_xss,
        delta_sub=10.0,
    )
    assert h_strict.stage1_classes == s1.predicted_classes
    assert h_strict.predicted_categories == s1.predicted_categories
    assert h_strict.predicted_classes[0] == "BENIGN"
    assert h_strict.predicted_classes[2] == "UNKNOWN"
    assert h_strict.predicted_classes[1] == "AMBIGUOUS_SUBCLASS"

def test_m462_and_m463_reference_artifacts_unchanged() -> None:
    expected = {
        Path(r"D:\AegisNet\zero-day-ids\models\checkpoints\m462_cic_webattacks_src\best.pt"): (
            "a8fa2aa498f319f36790ea4fc321969abec54fc694fe3cdc16554329bc13f723"
        ),
        Path(r"C:\Users\jay\.gemini\antigravity\brain\1c7ccbdc-52ad-489a-88fe-c0f87e495d93\scratch\m463_experiments\m463_cic_multimodal_prototype_v1_bank.pt"): (
            "4721080774629f69943e9a9a79ae80aedf180d7c4ad8f1cbf2c8807b689db9d0"
        ),
    }
    for path, expected_hash in expected.items():
        if path.exists():
            assert _sha256_file(path) == expected_hash
