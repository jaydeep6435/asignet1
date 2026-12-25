"""Isolated M4.8.2 feasibility runner: Phase A linear probe + Phase B/C 64D->32D subclass head."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_fscore_support

BACKEND_ROOT = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import get_settings
from app.ml.baseline_artifacts import load_baseline_artifacts
from app.ml.baseline_pipeline import (
    GraphWindowConfig,
    build_two_stage_protocol_graph_views,
    generate_two_stage_zero_day_splits,
    select_representative_graph_window,
)
from app.ml.experimental.m47_supcon_trainer import (
    split_validation_for_m47,
    verify_m47_split_disjointness,
)
from app.ml.experimental.m48_subclass_head import (
    BF_CLASS,
    XSS_CLASS,
    M48SubclassConfig,
    SubclassProjectionHead,
    calibrate_subclass_margin,
    compute_subclass_prototypes,
    predict_m48_hierarchical,
    run_bf_xss_linear_probe,
    train_subclass_head,
)
from app.ml.experimental.m463_calibration import M463CalibrationResult, predict_m463
from app.ml.experimental.m463_multimodal_prototypes import MultiModalPrototypeBank
from app.ml.graph_dataset import (
    build_partition_graph_view,
    load_edge_labels,
    load_graph_artifacts,
    transform_graph_features,
)
from app.ml.pyg_adapter import prepare_pyg_bundle

DEFAULT_SRC_GRAPH = Path(
    r"C:\Users\jay\.gemini\antigravity\brain\1c7ccbdc-52ad-489a-88fe-c0f87e495d93\scratch\m462_candidate_a\work\source\preflight_m462_cic_webattacks_src\preflight_graph"
)
DEFAULT_SRC_LABELS = DEFAULT_SRC_GRAPH.parent / "preflight_canonical" / "labels.parquet"
DEFAULT_M463_DIR = Path(
    r"C:\Users\jay\.gemini\antigravity\brain\1c7ccbdc-52ad-489a-88fe-c0f87e495d93\scratch\m463_experiments"
)
DEFAULT_OUT_DIR = Path(
    r"C:\Users\jay\.gemini\antigravity\brain\1c7ccbdc-52ad-489a-88fe-c0f87e495d93\scratch\m48_experiments"
)
M463_FROZEN_THRESHOLD = 0.8759447336196899


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_ids(ids: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()


def _load_m463_bank(bank_path: Path) -> MultiModalPrototypeBank:
    raw = torch.load(bank_path, map_location="cpu", weights_only=False)
    protos = raw["prototypes"].float()
    subcounts = tuple(int(x) for x in raw["benign_subcluster_counts"])
    return MultiModalPrototypeBank(
        class_names=tuple(str(x) for x in raw["class_names"]),
        normal_class=str(raw.get("normal_class", "BENIGN")),
        prototypes=protos,
        prototype_class_indices=tuple(int(x) for x in raw["prototype_class_indices"]),
        support_counts=dict(raw["support_counts"]),
        benign_subcluster_counts=subcounts,
        benign_cluster_count=int(raw.get("benign_cluster_count", len(subcounts))),
        benign_support_flow_ids=tuple(int(x) for x in raw.get("benign_support_flow_ids", ())),
        benign_support_flow_ids_sha256=str(raw["benign_support_flow_ids_sha256"]),
        attack_support_flow_ids={
            str(k): tuple(int(v) for v in vals)
            for k, vals in raw["attack_support_flow_ids"].items()
        },
        embedding_dim=int(raw.get("embedding_dim", protos.shape[1])),
    )


def _eval_hierarchical_metrics(
    *,
    true_labels: list[str],
    pred_classes: tuple[str, ...],
    stage1_classes: tuple[str, ...],
    stage1_categories: tuple[str, ...],
    margins: np.ndarray,
    ambiguous_mask: np.ndarray,
) -> dict[str, Any]:
    y_true = np.asarray(true_labels)
    y_pred = np.asarray(pred_classes)
    s1_cat = np.asarray(stage1_categories)

    ben_mask = y_true == "BENIGN"
    ben_spec = float(np.mean(y_pred[ben_mask] == "BENIGN"))
    atk_mask = np.isin(y_true, [BF_CLASS, XSS_CLASS])
    atk_normal_fnr = float(np.mean(y_pred[atk_mask] == "BENIGN"))
    unk_rate = float(np.mean(y_pred == "UNKNOWN"))

    known_atk_gate_mask = s1_cat == "KNOWN_ATTACK"
    amb_rate_in_gate = (
        float(np.mean(ambiguous_mask[known_atk_gate_mask]))
        if np.any(known_atk_gate_mask)
        else 0.0
    )

    # 3-class P/R/F1 (BF, XSS, BENIGN) treating AMBIGUOUS_SUBCLASS / UNKNOWN as FN for true class
    p, r, f1, sup = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=["BENIGN", BF_CLASS, XSS_CLASS],
        zero_division=0,
    )
    # Also compute pure BF/XSS metrics among true BF/XSS flows that passed Stage 1 gate
    gate_atk_idx = np.where(atk_mask & known_atk_gate_mask)[0]
    cm_atk = {
        BF_CLASS: {
            BF_CLASS: int(np.sum((y_true == BF_CLASS) & (y_pred == BF_CLASS))),
            XSS_CLASS: int(np.sum((y_true == BF_CLASS) & (y_pred == XSS_CLASS))),
            "AMBIGUOUS_SUBCLASS": int(np.sum((y_true == BF_CLASS) & (y_pred == "AMBIGUOUS_SUBCLASS"))),
            "UNKNOWN": int(np.sum((y_true == BF_CLASS) & (y_pred == "UNKNOWN"))),
            "BENIGN": int(np.sum((y_true == BF_CLASS) & (y_pred == "BENIGN"))),
        },
        XSS_CLASS: {
            BF_CLASS: int(np.sum((y_true == XSS_CLASS) & (y_pred == BF_CLASS))),
            XSS_CLASS: int(np.sum((y_true == XSS_CLASS) & (y_pred == XSS_CLASS))),
            "AMBIGUOUS_SUBCLASS": int(np.sum((y_true == XSS_CLASS) & (y_pred == "AMBIGUOUS_SUBCLASS"))),
            "UNKNOWN": int(np.sum((y_true == XSS_CLASS) & (y_pred == "UNKNOWN"))),
            "BENIGN": int(np.sum((y_true == XSS_CLASS) & (y_pred == "BENIGN"))),
        },
    }
    atk_margins = margins[atk_mask]
    return {
        "num_samples": len(y_true),
        "benign_specificity": ben_spec,
        "attack_normal_fnr": atk_normal_fnr,
        "unknown_rate": unk_rate,
        "stage1_known_attack_count": int(np.sum(known_atk_gate_mask)),
        "ambiguous_count": int(np.sum(ambiguous_mask)),
        "ambiguous_rate_in_gate": amb_rate_in_gate,
        "macro_f1_3class": float(np.mean(f1)),
        "benign": {"precision": float(p[0]), "recall": float(r[0]), "f1": float(f1[0]), "support": int(sup[0])},
        "bf": {"precision": float(p[1]), "recall": float(r[1]), "f1": float(f1[1]), "support": int(sup[1])},
        "xss": {"precision": float(p[2]), "recall": float(r[2]), "f1": float(f1[2]), "support": int(sup[2])},
        "attack_confusion_matrix": cm_atk,
        "true_attack_margin_stats": {
            "count": len(atk_margins),
            "min": float(np.min(atk_margins)),
            "p25": float(np.quantile(atk_margins, 0.25)),
            "median": float(np.median(atk_margins)),
            "p75": float(np.quantile(atk_margins, 0.75)),
            "max": float(np.max(atk_margins)),
            "mean": float(np.mean(atk_margins)),
        },
        "gated_attack_count": len(gate_atk_idx),
        "stage1_benign_count": int(sum(1 for c in stage1_classes if c == "BENIGN")),
        "stage1_unknown_count": int(sum(1 for c in stage1_classes if c == "UNKNOWN")),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated M4.8.2 feasibility experiment.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = get_settings()

    ref_paths = [
        Path(settings.checkpoints_dir) / "m462_cic_webattacks_src" / "best.pt",
        Path(settings.experiments_dir) / "m462_cic_webattacks_src" / "artifacts" / "graph_preprocessor.joblib",
        DEFAULT_M463_DIR / "m463_cic_multimodal_prototype_v1_bank.pt",
    ]
    ref_hashes_before = {str(p): _sha256_file(p) for p in ref_paths}

    loaded_m462 = load_baseline_artifacts(
        "m462_cic_webattacks_src",
        experiments_dir=Path(settings.experiments_dir),
        checkpoints_dir=Path(settings.checkpoints_dir),
        verify_checksums=True,
        device="cpu",
    )
    m463_bank = _load_m463_bank(DEFAULT_M463_DIR / "m463_cic_multimodal_prototype_v1_bank.pt")

    # Reproduce exact M4.6.2 20,000-flow split & M4.7 val_select / val_calibrate split
    full_art = load_graph_artifacts(DEFAULT_SRC_GRAPH)
    full_lbl = load_edge_labels(DEFAULT_SRC_LABELS, full_art.edge_traceability)
    win_res = select_representative_graph_window(
        full_art, config=GraphWindowConfig(), edge_labels=full_lbl, view_name="baseline_window"
    )
    win_lbl = load_edge_labels(
        DEFAULT_SRC_LABELS, win_res.window_view.edge_traceability, label_column=full_lbl.label_column
    )
    split_res = generate_two_stage_zero_day_splits(
        win_lbl, withheld_classes=(), protocol="strict_unseen", seed=42, support_per_class=5
    )
    views = build_two_stage_protocol_graph_views(win_res.window_view, split_res)
    lbl_df = pd.read_parquet(DEFAULT_SRC_LABELS)
    lbl_col = full_lbl.label_column

    def _lookup(fids: np.ndarray) -> list[str]:
        sub = pd.DataFrame({"flow_id": fids}).merge(
            lbl_df[["flow_id", lbl_col]], on="flow_id", how="left"
        )
        return sub[lbl_col].astype(str).str.strip().tolist()

    train_fids = views.train_view.edge_traceability["flow_id"].to_numpy(dtype=np.int64)
    val_fids = views.val_view.edge_traceability["flow_id"].to_numpy(dtype=np.int64)
    known_test_fids = views.known_test_view.edge_traceability["flow_id"].to_numpy(dtype=np.int64)
    sup_fids = split_res.support_flow_ids.astype(np.int64)

    train_labels = _lookup(train_fids)
    val_labels = _lookup(val_fids)
    vsplit = split_validation_for_m47(val_fids, val_labels, selection_ratio=0.5, seed=42)
    verify_m47_split_disjointness(
        train_flow_ids=train_fids,
        val_select_flow_ids=vsplit.select_flow_ids,
        val_calibrate_flow_ids=vsplit.calibrate_flow_ids,
        support_flow_ids=sup_fids,
        forbidden_eval_flow_ids=known_test_fids,
    )

    val_select_view = build_partition_graph_view(
        views.val_view, vsplit.select_indices, view_name="val_select"
    )
    val_calibrate_view = build_partition_graph_view(
        views.val_view, vsplit.calibrate_indices, view_name="val_calibrate"
    )
    val_select_labels = _lookup(vsplit.select_flow_ids)
    val_calibrate_labels = _lookup(vsplit.calibrate_flow_ids)

    preproc = loaded_m462.preprocessor
    train_data = prepare_pyg_bundle(transform_graph_features(views.train_view, preproc)).data
    vs_data = prepare_pyg_bundle(transform_graph_features(val_select_view, preproc)).data
    vc_data = prepare_pyg_bundle(transform_graph_features(val_calibrate_view, preproc)).data

    loaded_m462.encoder.eval()
    with torch.no_grad():
        tr_emb = loaded_m462.encoder(train_data, return_projection=False).edge_embeddings.detach()
        vs_emb = loaded_m462.encoder(vs_data, return_projection=False).edge_embeddings.detach()
        vc_emb = loaded_m462.encoder(vc_data, return_projection=False).edge_embeddings.detach()

    # Phase A: Linear probe on frozen 64D embeddings
    probe_res = run_bf_xss_linear_probe(
        train_embeddings=tr_emb,
        train_labels=train_labels,
        val_embeddings=vs_emb,
        val_labels=val_select_labels,
        seed=42,
    )
    probe_path = out_dir / "phase_a_linear_probe.json"
    probe_path.write_text(json.dumps(probe_res, indent=2), encoding="utf-8")
    print(
        f"Phase A Linear Probe | train F1={probe_res['train']['macro_f1']:.4f} | "
        f"val_select F1={probe_res['val_select']['macro_f1']:.4f} | "
        f"BF_F1={probe_res['val_select']['bf']['f1']:.4f} | "
        f"XSS_F1={probe_res['val_select']['xss']['f1']:.4f}"
    )

    # Frozen Stage 1 M4.6.3 baseline predictions for parity checks
    cal_vs = M463CalibrationResult(
        mode="global",
        global_threshold=M463_FROZEN_THRESHOLD,
        class_thresholds={c: M463_FROZEN_THRESHOLD for c in m463_bank.class_names},
        margin_threshold=0.0,
        target_false_rejection_rate=0.05,
        actual_val_false_rejection_rate=0.05,
        num_validation_samples=len(val_select_labels),
    )
    cal_vc = M463CalibrationResult(
        mode="global",
        global_threshold=M463_FROZEN_THRESHOLD,
        class_thresholds={c: M463_FROZEN_THRESHOLD for c in m463_bank.class_names},
        margin_threshold=0.0,
        target_false_rejection_rate=0.05,
        actual_val_false_rejection_rate=0.05,
        num_validation_samples=len(val_calibrate_labels),
    )
    s1_vs = predict_m463(bank=m463_bank, query_embeddings=vs_emb, calibration=cal_vs)
    s1_vc = predict_m463(bank=m463_bank, query_embeddings=vc_emb, calibration=cal_vc)

    # Phase B & C: Train 64D -> 32D SubclassProjectionHead across seeds 42, 43, 44
    seeds = (42, 43, 44)
    run_records: list[dict[str, Any]] = []
    for seed in seeds:
        run_id = f"m48_head_seed{seed}"
        run_dir = out_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()

        cfg = M48SubclassConfig(seed=seed)
        res = train_subclass_head(
            train_embeddings=tr_emb,
            train_labels=train_labels,
            val_select_embeddings=vs_emb,
            val_select_labels=val_select_labels,
            config=cfg,
        )
        head = SubclassProjectionHead(
            in_dim=cfg.in_dim, hidden_dim=cfg.hidden_dim, out_dim=cfg.out_dim, dropout=cfg.dropout
        )
        head.load_state_dict(res.best_state_dict)
        head.eval()

        mu_bf, mu_xss = compute_subclass_prototypes(head, tr_emb, train_labels)
        cos_bf_xss = float(torch.dot(mu_bf, mu_xss).item())

        delta_sub, cal_stats = calibrate_subclass_margin(
            head=head,
            mu_bf=mu_bf,
            mu_xss=mu_xss,
            val_calibrate_embeddings=vc_emb,
            val_calibrate_labels=val_calibrate_labels,
            quantile=0.20,
        )

        # Evaluate both ungated (delta_sub=0.0) and calibrated-margin (delta_sub)
        vs_ungated = predict_m48_hierarchical(
            bank_m463=m463_bank,
            calibration_m463=cal_vs,
            frozen_embeddings=vs_emb,
            head=head,
            mu_bf=mu_bf,
            mu_xss=mu_xss,
            delta_sub=0.0,
        )
        vs_gated = predict_m48_hierarchical(
            bank_m463=m463_bank,
            calibration_m463=cal_vs,
            frozen_embeddings=vs_emb,
            head=head,
            mu_bf=mu_bf,
            mu_xss=mu_xss,
            delta_sub=delta_sub,
        )
        vc_gated = predict_m48_hierarchical(
            bank_m463=m463_bank,
            calibration_m463=cal_vc,
            frozen_embeddings=vc_emb,
            head=head,
            mu_bf=mu_bf,
            mu_xss=mu_xss,
            delta_sub=delta_sub,
        )

        # Strict Stage 1 parity assertions
        assert vs_ungated.stage1_classes == s1_vs.predicted_classes
        assert vs_gated.stage1_classes == s1_vs.predicted_classes
        assert vc_gated.stage1_classes == s1_vc.predicted_classes

        ckpt_path = run_dir / "best.pt"
        torch.save({"head_state_dict": res.best_state_dict, "seed": seed}, ckpt_path)
        proto_path = run_dir / "subclass_prototypes.pt"
        torch.save({"mu_bf": mu_bf, "mu_xss": mu_xss, "delta_sub": delta_sub}, proto_path)

        vs_ungated_m = _eval_hierarchical_metrics(
            true_labels=val_select_labels,
            pred_classes=vs_ungated.predicted_classes,
            stage1_classes=vs_ungated.stage1_classes,
            stage1_categories=vs_ungated.stage1_categories,
            margins=vs_ungated.subclass_margins,
            ambiguous_mask=vs_ungated.ambiguous_mask,
        )
        vs_gated_m = _eval_hierarchical_metrics(
            true_labels=val_select_labels,
            pred_classes=vs_gated.predicted_classes,
            stage1_classes=vs_gated.stage1_classes,
            stage1_categories=vs_gated.stage1_categories,
            margins=vs_gated.subclass_margins,
            ambiguous_mask=vs_gated.ambiguous_mask,
        )
        vc_gated_m = _eval_hierarchical_metrics(
            true_labels=val_calibrate_labels,
            pred_classes=vc_gated.predicted_classes,
            stage1_classes=vc_gated.stage1_classes,
            stage1_categories=vc_gated.stage1_categories,
            margins=vc_gated.subclass_margins,
            ambiguous_mask=vc_gated.ambiguous_mask,
        )

        manifest = {
            "run_id": run_id,
            "seed": seed,
            "best_epoch": res.best_epoch,
            "total_epochs_run": len(res.history),
            "best_val_attack_macro_f1": res.best_val_attack_macro_f1,
            "cos_bf_xss": cos_bf_xss,
            "delta_sub": delta_sub,
            "val_calibrate_margin_stats": cal_stats,
            "stage1_parity_verified": True,
            "val_select_ungated": vs_ungated_m,
            "val_select_gated": vs_gated_m,
            "val_calibrate_gated": vc_gated_m,
            "checkpoint_sha256": _sha256_file(ckpt_path),
            "subclass_prototypes_sha256": _sha256_file(proto_path),
            "elapsed_sec": time.perf_counter() - t0,
        }
        manifest_path = run_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        manifest["manifest_sha256"] = _sha256_file(manifest_path)
        run_records.append(manifest)
        print(
            f"{run_id}: best_ep={res.best_epoch}/{len(res.history)} | "
            f"cos={cos_bf_xss:.4f} | delta_sub={delta_sub:.4f} | "
            f"ungated(3cls_F1={vs_ungated_m['macro_f1_3class']:.4f}, BF_F1={vs_ungated_m['bf']['f1']:.4f}, XSS_F1={vs_ungated_m['xss']['f1']:.4f}) | "
            f"gated(amb={vs_gated_m['ambiguous_rate_in_gate']:.3f}, BF_F1={vs_gated_m['bf']['f1']:.4f}, XSS_F1={vs_gated_m['xss']['f1']:.4f})"
        )

    ref_hashes_after = {str(p): _sha256_file(p) for p in ref_paths}
    assert ref_hashes_before == ref_hashes_after

    summary = {
        "split_counts": {
            "train": len(train_fids),
            "val_select": len(vsplit.select_flow_ids),
            "val_calibrate": len(vsplit.calibrate_flow_ids),
            "known_test_excluded": len(known_test_fids),
        },
        "val_select_flow_ids_sha256": _sha256_ids(vsplit.select_flow_ids),
        "val_calibrate_flow_ids_sha256": _sha256_ids(vsplit.calibrate_flow_ids),
        "phase_a_linear_probe": probe_res,
        "runs": run_records,
        "reference_hashes_verified_unchanged": ref_hashes_after,
    }
    summary_path = out_dir / "m48_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Summary written to: {summary_path}")


if __name__ == "__main__":
    main()
