"""Reproducible M4.6.3 ablation runner (Experiments A, C, D) with strict split & baseline isolation."""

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

BACKEND_ROOT = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.ml.augmentations import AugmentationConfig
from app.ml.baseline_artifacts import load_baseline_artifacts
from app.ml.baseline_pipeline import (
    GraphWindowConfig,
    build_two_stage_protocol_graph_views,
    generate_two_stage_zero_day_splits,
    select_representative_graph_window,
)
from app.ml.checkpoint_manager import CheckpointManager
from app.ml.embedding_extractor import extract_partition_embeddings
from app.ml.experiment_registry import (
    ExperimentConfig,
    ExperimentRegistry,
    FeatureSchemaMetadata,
)
from app.ml.experimental import (
    MultiModalPrototypeBank,
    build_m463_multimodal_prototype_bank,
    calibrate_m463_rejection,
    compute_m463_evaluation_metrics,
    predict_m463,
)
from app.ml.few_shot_episodes import NormalLabelConfig
from app.ml.graph_dataset import (
    fit_graph_preprocessor,
    load_edge_labels,
    load_graph_artifacts,
    transform_graph_features,
)
from app.ml.graph_transformer import GraphTransformerConfig
from app.ml.prototype_classifier import l2_normalize_embeddings
from app.ml.pyg_adapter import prepare_pyg_bundle
from app.ml.ssl_trainer import SelfSupervisedTrainer, SSLTrainingConfig
from app.ml.zero_day_detector import predict_stage_a

DEFAULT_SRC_GRAPH = Path(
    r"C:\Users\jay\.gemini\antigravity\brain\1c7ccbdc-52ad-489a-88fe-c0f87e495d93\scratch\m462_candidate_a\work\source\preflight_m462_cic_webattacks_src\preflight_graph"
)
DEFAULT_SRC_LABELS = DEFAULT_SRC_GRAPH.parent / "preflight_canonical" / "labels.parquet"
DEFAULT_INF_GRAPH = Path(r"D:\AegisNet\zero-day-ids\data\processed\dataset_1\graphs\graph_1")
DEFAULT_EXPERIMENTS_DIR = Path(r"D:\AegisNet\zero-day-ids\experiments")
DEFAULT_CHECKPOINTS_DIR = Path(r"D:\AegisNet\zero-day-ids\models\checkpoints")
DEFAULT_OUTPUT_DIR = Path(
    r"C:\Users\jay\.gemini\antigravity\brain\1c7ccbdc-52ad-489a-88fe-c0f87e495d93\scratch\m463_experiments"
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_m462_hashes(exp_dir: Path, ckpt_dir: Path) -> dict[str, str]:
    files = [
        exp_dir / "m462_cic_webattacks_src" / "artifacts" / "baseline_manifest.json",
        exp_dir / "m462_cic_webattacks_src" / "artifacts" / "graph_preprocessor.joblib",
        exp_dir / "m462_cic_webattacks_src" / "artifacts" / "prototype_bank.pt",
        exp_dir / "m462_cic_webattacks_src" / "artifacts" / "threshold_calibration.json",
        ckpt_dir / "m462_cic_webattacks_src" / "best.pt",
    ]
    return {str(p): _sha256_file(p) for p in files if p.is_file()}


def _lookup_labels(labels_df: pd.DataFrame, lbl_col: str, flow_ids: np.ndarray) -> list[str]:
    sub = pd.DataFrame({"flow_id": flow_ids}).merge(
        labels_df[["flow_id", lbl_col]], on="flow_id", how="left"
    )
    return sub[lbl_col].astype(str).str.strip().tolist()


def _prototype_similarity_summary(bank: MultiModalPrototypeBank) -> dict[str, Any]:
    protos = bank.prototypes.detach().cpu().numpy()
    sim_mat = protos @ protos.T
    bf_idx = bank.prototype_class_indices.index(1)
    xss_idx = bank.prototype_class_indices.index(2)
    benign_indices = [i for i, c in enumerate(bank.prototype_class_indices) if c == 0]
    return {
        "cos_bf_xss": float(sim_mat[bf_idx, xss_idx]),
        "max_cos_benign_to_bf": float(max(sim_mat[i, bf_idx] for i in benign_indices)),
        "min_cos_benign_to_bf": float(min(sim_mat[i, bf_idx] for i in benign_indices)),
        "max_cos_benign_to_xss": float(max(sim_mat[i, xss_idx] for i in benign_indices)),
        "min_cos_benign_to_xss": float(min(sim_mat[i, xss_idx] for i in benign_indices)),
    }


def _evaluate_m462_baseline(
    *,
    loaded_baseline: Any,
    partition_view: Any,
    true_labels: list[str],
    edges_df: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    ext = extract_partition_embeddings(
        partition_view=partition_view,
        preprocessor=loaded_baseline.preprocessor,
        encoder=loaded_baseline.encoder,
        device="cpu",
        checkpoint_metadata=loaded_baseline.checkpoint_payload,
    )
    batch = predict_stage_a(
        loaded_baseline.prototype_bank,
        ext,
        threshold=float(loaded_baseline.threshold_calibration.threshold),
        normal_label_config=NormalLabelConfig(normal_labels=["BENIGN"]),
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    class_names = tuple(loaded_baseline.prototype_bank.class_names)
    pred_classes = tuple(
        "UNKNOWN" if p.category == "UNKNOWN" else str(p.predicted_class)
        for p in batch.predictions
    )
    pred_cats = tuple(str(p.category) for p in batch.predictions)
    # Build similarity matrix directly from normalized embeddings & bank
    emb_norm = l2_normalize_embeddings(ext.embeddings.float())
    cents = l2_normalize_embeddings(loaded_baseline.prototype_bank.prototypes.float())
    sim_mat = (emb_norm @ cents.T).detach().cpu().numpy()
    sorted_s = np.sort(sim_mat, axis=1)

    from app.ml.experimental.m463_calibration import M463PredictionResult

    pred_obj = M463PredictionResult(
        predicted_classes=pred_classes,
        predicted_categories=pred_cats,
        max_similarities=sorted_s[:, -1],
        second_similarities=sorted_s[:, -2],
        margins=sorted_s[:, -1] - sorted_s[:, -2],
        similarity_matrix=sim_mat,
        class_names=class_names,
    )
    metrics = compute_m463_evaluation_metrics(
        prediction=pred_obj,
        true_labels=true_labels,
        class_names=class_names,
        normal_class="BENIGN",
        edges_df=edges_df,
    )
    return metrics, latency_ms


def _train_isolated_robust_ssl(
    *,
    train_view: Any,
    val_view: Any,
    output_dir: Path,
    seed: int = 42,
) -> tuple[Any, Any, dict[str, Any], int]:
    """Fit RobustScaler preprocessor on train_view and run isolated unsupervised SSL."""
    iso_exp_dir = output_dir / "robust_ssl_experiments"
    iso_ckpt_dir = output_dir / "robust_ssl_checkpoints"
    import shutil
    shutil.rmtree(iso_exp_dir, ignore_errors=True)
    shutil.rmtree(iso_ckpt_dir, ignore_errors=True)
    iso_exp_dir.mkdir(parents=True, exist_ok=True)
    iso_ckpt_dir.mkdir(parents=True, exist_ok=True)

    preproc = fit_graph_preprocessor(train_view, scaler_type="robust")
    train_prep = transform_graph_features(train_view, preproc)
    val_prep = transform_graph_features(val_view, preproc)
    train_bundle = prepare_pyg_bundle(train_prep)
    val_bundle = prepare_pyg_bundle(val_prep)

    model_cfg = GraphTransformerConfig(
        node_dim=len(preproc.node_feature_names),
        edge_dim=len(preproc.edge_feature_names),
        hidden_dim=64,
        embedding_dim=64,
        proj_dim=64,
        num_layers=2,
        heads=4,
        dropout=0.1,
        attn_dropout=0.1,
        edge_hidden_dim=64,
    )
    ssl_cfg = SSLTrainingConfig(
        epochs=10,
        temperature=0.2,
        learning_rate=0.001,
        weight_decay=0.0001,
        max_negatives=128,
        use_scheduler=True,
        early_stopping_patience=5,
        early_stopping_min_delta=0.0001,
        grad_clip_norm=1.0,
    )
    exp_cfg = ExperimentConfig(
        experiment_name="m463_robust_ssl",
        dataset_id=1,
        graph_id=1,
        seed=seed,
        split_seed=seed,
        device="cpu",
        augmentation=AugmentationConfig(
            edge_dropout_p=0.1,
            edge_feature_mask_p=0.15,
            node_feature_mask_p=0.1,
            enable_feature_noise=False,
            feature_noise_std=0.0,
        ),
        hyperparameters={
            "node_dim": model_cfg.node_dim,
            "edge_dim": model_cfg.edge_dim,
            "hidden_dim": 64,
            "embedding_dim": 64,
            "proj_dim": 64,
            "num_layers": 2,
            "heads": 4,
            "dropout": 0.1,
            "attn_dropout": 0.1,
            "edge_hidden_dim": 64,
            "epochs": 10,
            "temperature": 0.2,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "max_negatives": 128,
            "use_scheduler": True,
            "early_stopping_patience": 5,
            "early_stopping_min_delta": 0.0001,
            "grad_clip_norm": 1.0,
            "dataset_profile": "cic_ids2017_traffic_labelling",
            "source_mode": "local_file",
        },
        zero_day_protocol="strict_unseen",
        withheld_attack_classes=[],
    )
    feat_schema = FeatureSchemaMetadata.from_preprocessor(preproc)
    registry = ExperimentRegistry(base_dir=iso_exp_dir)
    ckpt_mgr = CheckpointManager(base_dir=iso_ckpt_dir)
    trainer = SelfSupervisedTrainer(
        experiment_config=exp_cfg,
        model_config=model_cfg,
        training_config=ssl_cfg,
        feature_schema=feat_schema,
        registry=registry,
        checkpoint_manager=ckpt_mgr,
    )
    trainer.fit(
        train_bundle,
        val_bundle=val_bundle,
        experiment_id="m463_robust_ssl",
    )
    best_ckpt_path = iso_ckpt_dir / "m463_robust_ssl" / "best.pt"
    ckpt_payload = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt_payload.get("encoder_state_dict", ckpt_payload.get("model_state_dict", ckpt_payload))
    trainer.encoder.load_state_dict(state_dict)
    trainer.encoder.eval()
    ckpt_bytes = best_ckpt_path.stat().st_size
    return preproc, trainer.encoder, ckpt_payload, ckpt_bytes


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M4.6.3 reduced ablation experiments.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 0. Snapshot M4.6.2 baseline hashes to guarantee immutability
    baseline_hashes_before = _snapshot_m462_hashes(DEFAULT_EXPERIMENTS_DIR, DEFAULT_CHECKPOINTS_DIR)
    loaded_baseline = load_baseline_artifacts(
        "m462_cic_webattacks_src",
        experiments_dir=DEFAULT_EXPERIMENTS_DIR,
        checkpoints_dir=DEFAULT_CHECKPOINTS_DIR,
        verify_checksums=True,
        device="cpu",
    )
    baseline_ckpt_size = (DEFAULT_CHECKPOINTS_DIR / "m462_cic_webattacks_src" / "best.pt").stat().st_size

    # 1. Reproduce exact M4.6.2 20,000-flow split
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
        seed=args.seed,
        support_per_class=5,
    )
    views = build_two_stage_protocol_graph_views(win_res.window_view, split_res)
    lbl_df = pd.read_parquet(DEFAULT_SRC_LABELS)
    lbl_col = full_lbl.label_column

    train_fids = views.train_view.edge_traceability["flow_id"].to_numpy(dtype=np.int64)
    val_fids = views.val_view.edge_traceability["flow_id"].to_numpy(dtype=np.int64)
    test_fids = views.known_test_view.edge_traceability["flow_id"].to_numpy(dtype=np.int64)
    train_labels = _lookup_labels(lbl_df, lbl_col, train_fids)
    val_labels = _lookup_labels(lbl_df, lbl_col, val_fids)
    test_labels = _lookup_labels(lbl_df, lbl_col, test_fids)

    # Disjointness assertion
    assert set(train_fids.tolist()).isdisjoint(set(val_fids.tolist()))
    assert set(train_fids.tolist()).isdisjoint(set(test_fids.tolist()))
    assert set(val_fids.tolist()).isdisjoint(set(test_fids.tolist()))

    # Support flow IDs from M4.6.2 (subset of train)
    sup_fids = split_res.support_flow_ids.astype(np.int64)
    sup_labels = _lookup_labels(lbl_df, lbl_col, sup_fids)
    assert set(sup_fids.tolist()).issubset(set(train_fids.tolist()))
    assert set(sup_fids.tolist()).isdisjoint(set(val_fids.tolist()) | set(test_fids.tolist()))

    # 2. Evaluate M4.6.2 baseline on validation & known_test
    m462_val_metrics, _m462_val_ms = _evaluate_m462_baseline(
        loaded_baseline=loaded_baseline,
        partition_view=views.val_view,
        true_labels=val_labels,
        edges_df=views.val_view.edges_df,
    )
    m462_test_metrics, _m462_test_ms = _evaluate_m462_baseline(
        loaded_baseline=loaded_baseline,
        partition_view=views.known_test_view,
        true_labels=test_labels,
        edges_df=views.known_test_view.edges_df,
    )

    # 3. Extract embeddings for StandardScaler (frozen M4.6.2 encoder) & RobustScaler (isolated SSL)
    robust_preproc, robust_encoder, robust_ckpt, robust_ckpt_bytes = _train_isolated_robust_ssl(
        train_view=views.train_view, val_view=views.val_view, output_dir=out_dir, seed=args.seed
    )

    scaler_configs = {
        "standard": (
            loaded_baseline.preprocessor,
            loaded_baseline.encoder,
            loaded_baseline.checkpoint_payload,
            baseline_ckpt_size,
        ),
        "robust": (robust_preproc, robust_encoder, robust_ckpt, robust_ckpt_bytes),
    }

    ablation_records: list[dict[str, Any]] = []
    cached_artifacts: dict[str, dict[str, Any]] = {}

    for scaler_name, (preproc, enc, ckpt_meta, ckpt_bytes) in scaler_configs.items():
        tr_ext = extract_partition_embeddings(
            partition_view=views.train_view,
            preprocessor=preproc,
            encoder=enc,
            device="cpu",
            checkpoint_metadata=ckpt_meta,
        )
        va_ext = extract_partition_embeddings(
            partition_view=views.val_view,
            preprocessor=preproc,
            encoder=enc,
            device="cpu",
            checkpoint_metadata=ckpt_meta,
        )
        te_ext = extract_partition_embeddings(
            partition_view=views.known_test_view,
            preprocessor=preproc,
            encoder=enc,
            device="cpu",
            checkpoint_metadata=ckpt_meta,
        )

        # Slice exact 5-shot attack support embeddings from train
        fid_to_pos = {int(fid): idx for idx, fid in enumerate(tr_ext.flow_ids.tolist())}
        atk_mask = [lbl in ("Web Attack \u2013 Brute Force", "Web Attack \u2013 XSS") for lbl in sup_labels]
        atk_fids = sup_fids[atk_mask]
        atk_lbls = [lbl for lbl, keep in zip(sup_labels, atk_mask) if keep]
        atk_emb = tr_ext.embeddings[[fid_to_pos[int(f)] for f in atk_fids]]

        for m_val in (1, 5, 10):
            bank = build_m463_multimodal_prototype_bank(
                train_embeddings=tr_ext.embeddings,
                train_flow_ids=tr_ext.flow_ids,
                train_labels=train_labels,
                attack_support_embeddings=atk_emb,
                attack_support_flow_ids=atk_fids,
                attack_support_labels=atk_lbls,
                benign_cluster_count=m_val,
                seed=args.seed,
            )
            proto_sims = _prototype_similarity_summary(bank)

            for cal_mode in ("global", "class_aware", "similarity_margin"):
                cal = calibrate_m463_rejection(
                    bank=bank,
                    val_embeddings=va_ext.embeddings,
                    val_labels=val_labels,
                    mode=cal_mode,  # type: ignore[arg-type]
                    target_false_rejection_rate=0.05,
                )
                val_pred = predict_m463(bank=bank, query_embeddings=va_ext.embeddings, calibration=cal)
                val_metrics = compute_m463_evaluation_metrics(
                    prediction=val_pred,
                    true_labels=val_labels,
                    class_names=bank.class_names,
                    edges_df=views.val_view.edges_df,
                )

                t0 = time.perf_counter()
                te_pred = predict_m463(bank=bank, query_embeddings=te_ext.embeddings, calibration=cal)
                score_ms = (time.perf_counter() - t0) * 1000.0
                te_metrics = compute_m463_evaluation_metrics(
                    prediction=te_pred,
                    true_labels=test_labels,
                    class_names=bank.class_names,
                    edges_df=views.known_test_view.edges_df,
                )

                cfg_id = f"{scaler_name}_M{m_val}_{cal_mode}"
                rec = {
                    "config_id": cfg_id,
                    "scaler": scaler_name,
                    "benign_clusters_M": m_val,
                    "calibration_mode": cal_mode,
                    "support_counts": bank.support_counts,
                    "benign_subcluster_counts": list(bank.benign_subcluster_counts),
                    "prototype_similarity": proto_sims,
                    "calibration": {
                        "global_threshold": cal.global_threshold,
                        "class_thresholds": cal.class_thresholds,
                        "margin_threshold": cal.margin_threshold,
                        "actual_val_frr": cal.actual_val_false_rejection_rate,
                    },
                    "validation_metrics": val_metrics,
                    "known_test_metrics": te_metrics,
                    "known_test_scoring_ms": score_ms,
                    "checkpoint_bytes": ckpt_bytes,
                }
                ablation_records.append(rec)
                cached_artifacts[cfg_id] = {
                    "bank": bank,
                    "calibration": cal,
                    "preprocessor": preproc,
                    "encoder": enc,
                    "checkpoint_metadata": ckpt_meta,
                    "checkpoint_bytes": ckpt_bytes,
                }

    # 4. Select best frozen candidate strictly on validation metrics (macro_f1 desc, benign_non_benign_rate asc, M asc)
    best_rec = max(
        ablation_records,
        key=lambda r: (
            r["validation_metrics"]["macro_f1"] or -1.0,
            -(r["validation_metrics"]["benign_non_benign_rate"] or 1.0),
            -r["benign_clusters_M"],
        ),
    )
    frozen_id = best_rec["config_id"]
    frozen = cached_artifacts[frozen_id]

    # Save frozen candidate prototype bank (isolated) to measure exact artifact size
    frozen_bank_path = out_dir / "m463_cic_multimodal_prototype_v1_bank.pt"
    torch.save(
        {
            "class_names": frozen["bank"].class_names,
            "prototypes": frozen["bank"].prototypes,
            "prototype_class_indices": frozen["bank"].prototype_class_indices,
            "support_counts": frozen["bank"].support_counts,
            "benign_subcluster_counts": frozen["bank"].benign_subcluster_counts,
            "benign_support_flow_ids_sha256": frozen["bank"].benign_support_flow_ids_sha256,
            "attack_support_flow_ids": frozen["bank"].attack_support_flow_ids,
        },
        frozen_bank_path,
    )
    frozen_bank_bytes = frozen_bank_path.stat().st_size

    # 5. Evaluate M4.6.2 baseline and frozen candidate ONCE on held-out graph_1 (5,000 BENIGN flows)
    inf_art = load_graph_artifacts(DEFAULT_INF_GRAPH)
    inf_labels = ["BENIGN"] * len(inf_art.edges_df)

    m462_inf_metrics, m462_inf_ms = _evaluate_m462_baseline(
        loaded_baseline=loaded_baseline,
        partition_view=inf_art,
        true_labels=inf_labels,
        edges_df=inf_art.edges_df,
    )

    t0 = time.perf_counter()
    inf_ext = extract_partition_embeddings(
        partition_view=inf_art,
        preprocessor=frozen["preprocessor"],
        encoder=frozen["encoder"],
        device="cpu",
        checkpoint_metadata=frozen["checkpoint_metadata"],
    )
    inf_pred = predict_m463(
        bank=frozen["bank"], query_embeddings=inf_ext.embeddings, calibration=frozen["calibration"]
    )
    frozen_inf_ms = (time.perf_counter() - t0) * 1000.0
    frozen_inf_metrics = compute_m463_evaluation_metrics(
        prediction=inf_pred,
        true_labels=inf_labels,
        class_names=frozen["bank"].class_names,
        edges_df=inf_art.edges_df,
    )

    # 6. Verify M4.6.2 baseline hashes remained identical
    baseline_hashes_after = _snapshot_m462_hashes(DEFAULT_EXPERIMENTS_DIR, DEFAULT_CHECKPOINTS_DIR)
    assert baseline_hashes_before == baseline_hashes_after, "M4.6.2 baseline modified!"

    # 7. Persist config, manifest, results, and Markdown report
    config_payload = {
        "candidate_id": "m463_cic_multimodal_prototype_v1",
        "baseline_id": "m462_cic_webattacks_src",
        "seed": args.seed,
        "experiments_authorized": ["A_multimodal_benign_M1_5_10", "C_standard_vs_robust", "D_calibration"],
        "supcon_excluded": True,
        "frozen_candidate_config": frozen_id,
    }
    manifest_payload = {
        "candidate_id": "m463_cic_multimodal_prototype_v1",
        "frozen_config_id": frozen_id,
        "split_counts": {
            "train": len(train_fids),
            "validation": len(val_fids),
            "known_test": len(test_fids),
            "graph_1_held_out": len(inf_labels),
        },
        "support_counts": frozen["bank"].support_counts,
        "benign_subcluster_counts": list(frozen["bank"].benign_subcluster_counts),
        "benign_support_flow_ids_sha256": frozen["bank"].benign_support_flow_ids_sha256,
        "attack_support_flow_ids": {
            k: list(v) for k, v in frozen["bank"].attack_support_flow_ids.items()
        },
        "m462_baseline_sha256_verified_immutable": baseline_hashes_after,
        "artifact_sizes_bytes": {
            "m462_checkpoint_best_pt": baseline_ckpt_size,
            "frozen_checkpoint_best_pt": frozen["checkpoint_bytes"],
            "frozen_prototype_bank_pt": frozen_bank_bytes,
        },
    }
    results_payload = {
        "m462_baseline": {
            "validation": m462_val_metrics,
            "known_test": m462_test_metrics,
            "graph_1": m462_inf_metrics,
            "graph_1_latency_ms": m462_inf_ms,
        },
        "ablation_grid": ablation_records,
        "frozen_candidate": {
            "config_id": frozen_id,
            "validation": best_rec["validation_metrics"],
            "known_test": best_rec["known_test_metrics"],
            "graph_1": frozen_inf_metrics,
            "graph_1_latency_ms": frozen_inf_ms,
        },
    }

    (out_dir / "m463_config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    (out_dir / "m463_manifest.json").write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
    (out_dir / "m463_results.json").write_text(json.dumps(results_payload, indent=2), encoding="utf-8")

    print(f"FROZEN CANDIDATE (selected on validation): {frozen_id}")
    print(f"M4.6.2 baseline graph_1 benign_non_benign_rate: {m462_inf_metrics['benign_non_benign_rate']:.4f}")
    print(f"Frozen candidate graph_1 benign_non_benign_rate: {frozen_inf_metrics['benign_non_benign_rate']:.4f}")
    print(f"Results written to: {out_dir}")


if __name__ == "__main__":
    main()
