"""Isolated M4.7.2 experiment runner (M4.7-A and M4.7-B across seeds 42, 43, 44)."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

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
    M47SupConConfig,
    M47SupConTrainer,
    split_validation_for_m47,
    supervised_contrastive_loss,
    verify_m47_split_disjointness,
)
from app.ml.experimental.m463_calibration import calibrate_m463_rejection
from app.ml.experimental.m463_multimodal_prototypes import (
    build_m463_multimodal_prototype_bank,
)
from app.ml.graph_dataset import (
    build_partition_graph_view,
    load_edge_labels,
    load_graph_artifacts,
    transform_graph_features,
)
from app.ml.graph_transformer import GraphTransformerEncoder
from app.ml.pyg_adapter import prepare_pyg_bundle

DEFAULT_SRC_GRAPH = Path(
    r"C:\Users\jay\.gemini\antigravity\brain\1c7ccbdc-52ad-489a-88fe-c0f87e495d93\scratch\m462_candidate_a\work\source\preflight_m462_cic_webattacks_src\preflight_graph"
)
DEFAULT_SRC_LABELS = DEFAULT_SRC_GRAPH.parent / "preflight_canonical" / "labels.parquet"
DEFAULT_M463_DIR = Path(
    r"C:\Users\jay\.gemini\antigravity\brain\1c7ccbdc-52ad-489a-88fe-c0f87e495d93\scratch\m463_experiments"
)
DEFAULT_OUT_DIR = Path(
    r"C:\Users\jay\.gemini\antigravity\brain\1c7ccbdc-52ad-489a-88fe-c0f87e495d93\scratch\m47_experiments"
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _lookup_labels(labels_df: pd.DataFrame, lbl_col: str, flow_ids: np.ndarray) -> list[str]:
    sub = pd.DataFrame({"flow_id": flow_ids}).merge(
        labels_df[["flow_id", lbl_col]], on="flow_id", how="left"
    )
    return sub[lbl_col].astype(str).str.strip().tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated M4.7.2 SupCon experiment matrix.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = get_settings()

    # 1. Verify & snapshot immutable M4.6.2 and M4.6.3 artifact hashes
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

    # 2. Reproduce exact M4.6.2 20,000-flow split (known_test strictly excluded!)
    full_art = load_graph_artifacts(DEFAULT_SRC_GRAPH)
    full_lbl = load_edge_labels(DEFAULT_SRC_LABELS, full_art.edge_traceability)
    win_res = select_representative_graph_window(
        full_art, config=GraphWindowConfig(), edge_labels=full_lbl, view_name="baseline_window"
    )
    win_lbl = load_edge_labels(
        DEFAULT_SRC_LABELS, win_res.window_view.edge_traceability, label_column=full_lbl.label_column
    )
    split_res = generate_two_stage_zero_day_splits(
        win_lbl,
        withheld_classes=(),
        protocol="strict_unseen",
        seed=42,
        support_per_class=5,
    )
    views = build_two_stage_protocol_graph_views(win_res.window_view, split_res)
    lbl_df = pd.read_parquet(DEFAULT_SRC_LABELS)
    lbl_col = full_lbl.label_column

    train_fids = views.train_view.edge_traceability["flow_id"].to_numpy(dtype=np.int64)
    val_fids = views.val_view.edge_traceability["flow_id"].to_numpy(dtype=np.int64)
    known_test_fids = views.known_test_view.edge_traceability["flow_id"].to_numpy(dtype=np.int64)
    sup_fids = split_res.support_flow_ids.astype(np.int64)

    train_labels = _lookup_labels(lbl_df, lbl_col, train_fids)
    val_labels = _lookup_labels(lbl_df, lbl_col, val_fids)

    # Split validation into disjoint val_select (checkpoint selection) and val_calibrate (threshold)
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
    val_select_labels = _lookup_labels(lbl_df, lbl_col, vsplit.select_flow_ids)
    val_calibrate_labels = _lookup_labels(lbl_df, lbl_col, vsplit.calibrate_flow_ids)

    # Transform using frozen M4.6.2 preprocessor (never refitted!)
    preproc = loaded_m462.preprocessor
    train_data = prepare_pyg_bundle(transform_graph_features(views.train_view, preproc)).data
    val_select_data = prepare_pyg_bundle(transform_graph_features(val_select_view, preproc)).data
    val_calibrate_data = prepare_pyg_bundle(transform_graph_features(val_calibrate_view, preproc)).data

    # Extract frozen M4.6.2 train embeddings once for fixed 12-cluster assignment
    loaded_m462.encoder.eval()
    with torch.no_grad():
        frozen_train_emb = loaded_m462.encoder(train_data, return_projection=False).edge_embeddings.detach()

    base_state = copy.deepcopy(loaded_m462.encoder.state_dict())
    sup_set = set(sup_fids.tolist())
    train_lbl_arr = np.asarray(train_labels)
    atk_sup_mask = np.asarray(
        [int(f) in sup_set and lbl != "BENIGN" for f, lbl in zip(train_fids, train_lbl_arr)],
        dtype=bool,
    )

    # 3. Execute 6-run experiment matrix (M4.7-A and M4.7-B x seeds 42, 43, 44)
    matrix = [
        ("M4.7-A", "3_class", 0.0),
        ("M4.7-B", "12_cluster", 1e-3),
    ]
    seeds = (42, 43, 44)
    run_records: list[dict[str, Any]] = []

    for variant_name, sc_mode, anchor_w in matrix:
        for seed in seeds:
            run_id = f"{variant_name.lower().replace('.', '').replace('-', '_')}_seed{seed}"
            run_dir = out_dir / run_id
            run_dir.mkdir(parents=True, exist_ok=True)

            t0 = time.perf_counter()
            enc = GraphTransformerEncoder(loaded_m462.model_config)
            enc.load_state_dict(copy.deepcopy(base_state))

            cfg = M47SupConConfig(
                supcon_mode=sc_mode,  # type: ignore[arg-type]
                temperature=0.12,
                learning_rate=3e-4,
                weight_decay=1e-4,
                l2_anchor_weight=anchor_w,
                max_epochs=30,
                early_stopping_patience=6,
                benign_batch_size=256,
                attack_batch_size_per_class=127,
                num_benign_clusters=10,
                seed=seed,
            )
            trainer = M47SupConTrainer(encoder=enc, config=cfg)
            res = trainer.fit(
                train_data=train_data,
                train_flow_ids=train_fids,
                train_labels=train_labels,
                support_flow_ids=sup_fids,
                val_select_data=val_select_data,
                val_select_flow_ids=vsplit.select_flow_ids,
                val_select_labels=val_select_labels,
                val_calibrate_flow_ids=vsplit.calibrate_flow_ids,
                forbidden_eval_flow_ids=known_test_fids,
                frozen_train_embeddings=frozen_train_emb,
            )

            # Load best checkpoint & recompute prototype bank on train only
            enc.load_state_dict(res.best_state_dict)
            enc.eval()
            with torch.no_grad():
                tr_emb = enc(train_data, return_projection=False).edge_embeddings
                vs_emb = enc(val_select_data, return_projection=False).edge_embeddings
                vc_emb = enc(val_calibrate_data, return_projection=False).edge_embeddings

            # Validation SupCon loss at best checkpoint (3-class label space for comparability)
            cls_map = {"BENIGN": 0, "Web Attack \u2013 Brute Force": 1, "Web Attack \u2013 XSS": 2}
            vs_lbl_t = torch.tensor([cls_map[c] for c in val_select_labels], dtype=torch.long)
            vs_sc_loss, _ = supervised_contrastive_loss(vs_emb, vs_lbl_t, temperature=cfg.temperature)

            bank = build_m463_multimodal_prototype_bank(
                train_embeddings=tr_emb,
                train_flow_ids=train_fids,
                train_labels=train_labels,
                attack_support_embeddings=tr_emb[atk_sup_mask],
                attack_support_flow_ids=train_fids[atk_sup_mask],
                attack_support_labels=train_lbl_arr[atk_sup_mask].tolist(),
                benign_cluster_count=10,
                seed=seed,
            )
            cos_bf_xss = float(torch.dot(bank.prototypes[-2], bank.prototypes[-1]).item())

            # Calibrate threshold strictly on val_calibrate
            cal = calibrate_m463_rejection(
                bank=bank,
                val_embeddings=vc_emb,
                val_labels=val_calibrate_labels,
                mode="global",
                target_false_rejection_rate=0.05,
            )

            best_ep_rec = next(h for h in res.history if h.epoch == res.best_epoch)
            ckpt_path = run_dir / "best.pt"
            torch.save({"encoder_state_dict": res.best_state_dict, "seed": seed, "variant": variant_name}, ckpt_path)
            bank_path = run_dir / "prototype_bank.pt"
            torch.save(
                {
                    "class_names": bank.class_names,
                    "prototypes": bank.prototypes,
                    "prototype_class_indices": bank.prototype_class_indices,
                    "support_counts": bank.support_counts,
                    "benign_subcluster_counts": bank.benign_subcluster_counts,
                    "benign_support_flow_ids_sha256": bank.benign_support_flow_ids_sha256,
                    "attack_support_flow_ids": bank.attack_support_flow_ids,
                },
                bank_path,
            )

            run_manifest = {
                "run_id": run_id,
                "variant": variant_name,
                "supcon_mode": sc_mode,
                "l2_anchor_weight": anchor_w,
                "seed": seed,
                "best_epoch": res.best_epoch,
                "total_epochs_run": len(res.history),
                "best_val_select_macro_f1": res.best_val_select_macro_f1,
                "best_val_select_benign_specificity": best_ep_rec.val_select_benign_specificity,
                "val_select_supcon_loss": float(vs_sc_loss.item()),
                "cos_bf_xss": cos_bf_xss,
                "calibrated_threshold": cal.global_threshold,
                "val_calibrate_actual_frr": cal.actual_val_false_rejection_rate,
                "checkpoint_sha256": _sha256_file(ckpt_path),
                "prototype_bank_sha256": _sha256_file(bank_path),
                "elapsed_sec": time.perf_counter() - t0,
                "history": [
                    {
                        "epoch": h.epoch,
                        "total_loss": h.total_loss,
                        "supcon_loss": h.supcon_loss,
                        "anchor_loss": h.anchor_loss,
                        "grad_norm": h.grad_norm,
                        "val_select_macro_f1": h.val_select_macro_f1,
                        "val_select_benign_specificity": h.val_select_benign_specificity,
                        "cos_bf_xss": h.cos_bf_xss,
                    }
                    for h in res.history
                ],
            }
            manifest_path = run_dir / "manifest.json"
            manifest_path.write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
            run_manifest["manifest_sha256"] = _sha256_file(manifest_path)
            run_records.append(run_manifest)
            print(
                f"{run_id}: best_ep={res.best_epoch}/{len(res.history)}, "
                f"val_sel_F1={res.best_val_select_macro_f1:.4f}, "
                f"val_sel_spec={best_ep_rec.val_select_benign_specificity:.4f}, "
                f"cos_BF_XSS={cos_bf_xss:.4f}, thresh={cal.global_threshold:.4f}"
            )

    # 4. Select best run strictly on val_select (Macro-F1 desc, subject to val_select_benign_specificity >= 0.85)
    eligible = [r for r in run_records if r["best_val_select_benign_specificity"] >= 0.85]
    pool = eligible if eligible else run_records
    best_run = max(pool, key=lambda r: (r["best_val_select_macro_f1"], -r["cos_bf_xss"]))

    # 5. Verify reference hashes unchanged
    ref_hashes_after = {str(p): _sha256_file(p) for p in ref_paths}
    assert ref_hashes_before == ref_hashes_after

    summary = {
        "split_counts": {
            "train": len(train_fids),
            "support": len(sup_fids),
            "val_select": len(vsplit.select_flow_ids),
            "val_calibrate": len(vsplit.calibrate_flow_ids),
            "known_test_excluded": len(known_test_fids),
        },
        "selected_run_id": best_run["run_id"],
        "selected_variant": best_run["variant"],
        "runs": [{k: v for k, v in r.items() if k != "history"} for r in run_records],
        "reference_hashes_verified_unchanged": ref_hashes_after,
    }
    summary_path = out_dir / "m47_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"SELECTED ON VAL_SELECT: {best_run['run_id']} (Macro-F1={best_run['best_val_select_macro_f1']:.4f})")
    print(f"Summary written to: {summary_path}")


if __name__ == "__main__":
    main()
