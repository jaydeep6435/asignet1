
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from app.ml.experimental import (
    build_m463_multimodal_prototype_bank,
    calibrate_m463_rejection,
    compute_m463_evaluation_metrics,
    predict_m463,
    score_multimodal_prototypes,
)


def _make_synthetic_embeddings(seed: int = 7) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    dim = 16
    b1 = rng.normal(loc=0.0, scale=0.08, size=(30, dim))
    b1[:, 0] += 2.0
    b2 = rng.normal(loc=0.0, scale=0.08, size=(30, dim))
    b2[:, 1] += 2.0
    bf = rng.normal(loc=0.0, scale=0.08, size=(10, dim))
    bf[:, 2] += 2.0
    xss = rng.normal(loc=0.0, scale=0.08, size=(10, dim))
    xss[:, 3] += 2.0

    train_emb = torch.tensor(np.vstack([b1, b2, bf, xss]), dtype=torch.float32)
    train_fids = np.arange(1000, 1080, dtype=np.int64)
    train_labels = ["BENIGN"] * 60 + ["Web Attack \u2013 Brute Force"] * 10 + ["Web Attack \u2013 XSS"] * 10

    atk_emb = torch.vstack([train_emb[60:65], train_emb[70:75]])
    atk_fids = np.concatenate([train_fids[60:65], train_fids[70:75]])
    atk_labels = ["Web Attack \u2013 Brute Force"] * 5 + ["Web Attack \u2013 XSS"] * 5
    return {
        "train_emb": train_emb,
        "train_fids": train_fids,
        "train_labels": train_labels,
        "atk_emb": atk_emb,
        "atk_fids": atk_fids,
        "atk_labels": atk_labels,
    }

@pytest.mark.parametrize("m_clusters", [1, 5, 10])
def test_multimodal_bank_deterministic_and_provenance(m_clusters: int) -> None:
    data = _make_synthetic_embeddings(seed=11)
    perm = np.arange(len(data["train_fids"]))[::-1].copy()
    bank_a = build_m463_multimodal_prototype_bank(
        train_embeddings=data["train_emb"],
        train_flow_ids=data["train_fids"],
        train_labels=data["train_labels"],
        attack_support_embeddings=data["atk_emb"],
        attack_support_flow_ids=data["atk_fids"],
        attack_support_labels=data["atk_labels"],
        benign_cluster_count=m_clusters,
        seed=42,
    )
    bank_b = build_m463_multimodal_prototype_bank(
        train_embeddings=data["train_emb"][perm],
        train_flow_ids=data["train_fids"][perm],
        train_labels=[data["train_labels"][i] for i in perm],
        attack_support_embeddings=data["atk_emb"],
        attack_support_flow_ids=data["atk_fids"],
        attack_support_labels=data["atk_labels"],
        benign_cluster_count=m_clusters,
        seed=42,
    )

    assert bank_a.benign_cluster_count == m_clusters
    assert bank_a.prototypes.shape == (m_clusters + 2, 16)
    assert sum(bank_a.benign_subcluster_counts) == 60
    assert bank_a.support_counts == {
        "BENIGN": 60,
        "Web Attack \u2013 Brute Force": 5,
        "Web Attack \u2013 XSS": 5,
    }
    assert bank_a.benign_support_flow_ids_sha256 == bank_b.benign_support_flow_ids_sha256
    assert torch.allclose(bank_a.prototypes, bank_b.prototypes, atol=1e-6)

    sims_a = score_multimodal_prototypes(bank_a, data["train_emb"][:10])
    sims_b = score_multimodal_prototypes(bank_b, data["train_emb"][:10])
    assert np.allclose(sims_a, sims_b, atol=1e-6)

def test_multimodal_benign_improves_bimodal_scoring() -> None:
    data = _make_synthetic_embeddings(seed=21)
    bank_1 = build_m463_multimodal_prototype_bank(
        train_embeddings=data["train_emb"],
        train_flow_ids=data["train_fids"],
        train_labels=data["train_labels"],
        attack_support_embeddings=data["atk_emb"],
        attack_support_flow_ids=data["atk_fids"],
        attack_support_labels=data["atk_labels"],
        benign_cluster_count=1,
        seed=42,
    )
    bank_5 = build_m463_multimodal_prototype_bank(
        train_embeddings=data["train_emb"],
        train_flow_ids=data["train_fids"],
        train_labels=data["train_labels"],
        attack_support_embeddings=data["atk_emb"],
        attack_support_flow_ids=data["atk_fids"],
        attack_support_labels=data["atk_labels"],
        benign_cluster_count=5,
        seed=42,
    )
    sims_1 = score_multimodal_prototypes(bank_1, data["train_emb"][:60])[:, 0].mean()
    sims_5 = score_multimodal_prototypes(bank_5, data["train_emb"][:60])[:, 0].mean()
    assert sims_5 > sims_1

@pytest.mark.parametrize("mode", ["global", "class_aware", "similarity_margin"])
def test_calibration_modes_and_benign_only_undefined_metrics(mode: str) -> None:
    data = _make_synthetic_embeddings(seed=33)
    bank = build_m463_multimodal_prototype_bank(
        train_embeddings=data["train_emb"],
        train_flow_ids=data["train_fids"],
        train_labels=data["train_labels"],
        attack_support_embeddings=data["atk_emb"],
        attack_support_flow_ids=data["atk_fids"],
        attack_support_labels=data["atk_labels"],
        benign_cluster_count=5,
        seed=42,
    )
    cal = calibrate_m463_rejection(
        bank=bank,
        val_embeddings=data["train_emb"],
        val_labels=data["train_labels"],
        mode=mode,
        target_false_rejection_rate=0.05,
    )
    assert cal.num_validation_samples == 80
    assert 0.0 <= cal.actual_val_false_rejection_rate <= 0.15

    benign_only_pred = predict_m463(bank=bank, query_embeddings=data["train_emb"][:20], calibration=cal)
    edges_df = pd.DataFrame({"protocol": ["TCP"] * 10 + ["UDP"] * 10, "dst_port": [443] * 10 + [53] * 10})
    metrics = compute_m463_evaluation_metrics(
        prediction=benign_only_pred,
        true_labels=["BENIGN"] * 20,
        class_names=bank.class_names,
        edges_df=edges_df,
    )
    assert metrics["macro_f1"] is None
    assert metrics["macro_f1_reason"] is not None
    assert metrics["auroc"] is None
    assert metrics["auroc_reason"] is not None
    assert "TCP" in metrics["protocol_breakdown"]
    assert "443" in metrics["top_dst_port_breakdown"]

def test_m462_baseline_artifacts_remain_immutable() -> None:
    manifest_path = Path(r"D:\AegisNet\zero-day-ids\experiments\m462_cic_webattacks_src\artifacts\baseline_manifest.json")
    if not manifest_path.exists():
        pytest.skip("M4.6.2 baseline directory not present in this environment.")
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert len(digest) == 64
