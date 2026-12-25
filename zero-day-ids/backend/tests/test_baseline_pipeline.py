
from __future__ import annotations

import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest
import torch

from app.core.exceptions import AppException
from app.ml.baseline_artifacts import (
    BASELINE_MANIFEST_FILENAME,
    GRAPH_PREPROCESSOR_FILENAME,
    PROTOTYPE_BANK_FILENAME,
    THRESHOLD_CALIBRATION_FILENAME,
    BaselineArtifactStore,
    load_baseline_artifacts,
)
from app.ml.baseline_pipeline import (
    _ACTIVE_ROOT_LOCKS,
    _OVERWRITE_TX_DIRNAME,
    _OVERWRITE_TX_SCHEMA_VERSION,
    BaselineTrainingConfig,
    _norm_root_key,
    _resolve_known_support_embeddings,
    _tx_lock_path,
    main,
    run_baseline_training,
)
from app.ml.dataset_profiles import UNSW_NB15_RAW_HEADERS
from app.ml.embedding_extractor import extract_partition_embeddings
from app.ml.graph_dataset import (
    build_partition_graph_view,
    fit_graph_preprocessor,
    load_graph_artifacts,
    load_graph_preprocessor,
    save_graph_preprocessor,
    transform_graph_features,
)
from app.ml.graph_transformer import GraphTransformerConfig, GraphTransformerEncoder
from app.ml.pyg_adapter import FORBIDDEN_PYG_KEYS
from app.ml.ssl_trainer import SelfSupervisedTrainer
from app.services.graph_builder import build_graph_from_canonical_dir
from app.services.preprocessing_service import canonicalize_local_csv


def _write_synthetic_cic_csv(
    path: Path,
    *,
    include_withheld: bool = True,
    valid_timestamps: bool = True,
    n_benign: int = 16,
    n_known_attack: int = 14,
    n_withheld: int = 14,
) -> Path:
    header = (
        " Source IP , Destination IP , Source Port , Destination Port , Protocol ,"
        " Timestamp , Flow Duration , Total Fwd Packets , Total Backward Packets ,"
        " Total Length of Fwd Packets , Total Length of Bwd Packets ,"
        " Flow IAT Mean , Fwd Header Length , Fwd Header Length , Label \n"
    )
    rows: list[str] = [header]
    specs: list[tuple[str, int, int, str]] = [
        ("BENIGN", n_benign, 80, "03/07/2017 09:00:"),
        ("Web Attack \u2013 Brute Force", n_known_attack, 443, "03/07/2017 09:02:"),
    ]
    if include_withheld and n_withheld > 0:
        specs.append(("PortScan", n_withheld, 22, "03/07/2017 09:05:"))

    idx = 0
    for label, count, dport, ts_prefix in specs:
        for k in range(count):
            sec = f"{k % 60:02d}"
            ts_str = f"{ts_prefix}{sec}" if valid_timestamps else "invalid-ts"
            iat = "Infinity" if k == 0 else str(5000 + k * 100)
            src_ip = f"192.168.10.{(idx % 5) + 1}"
            dst_ip = f"172.16.0.{(idx % 4) + 10}"
            dur_us = 150_000 + k * 12_000
            rows.append(
                f"{src_ip},{dst_ip},{50000 + idx},{dport},6,"
                f"{ts_str},{dur_us},{3 + (k % 4)},{1 + (k % 2)},"
                f"{300 + k * 20},{120 + k * 10},{iat},40,40,{label}\n"
            )
            idx += 1

    raw_bytes = "".join(rows).encode("cp1252")
    assert b"\x96" in raw_bytes
    path.write_bytes(raw_bytes)
    return path

def _write_synthetic_unsw_csv(
    path: Path,
    *,
    n_normal: int = 16,
    n_exploits: int = 14,
    n_worms: int = 14,
) -> Path:
    lines: list[str] = []
    base_ts = 1424220000
    specs = [("", "0", n_normal), (" Exploits ", "1", n_exploits), ("Worms", "1", n_worms)]
    counter = 0
    for cat, bin_lbl, count in specs:
        for k in range(count):
            row_map = {col: "0" for col in UNSW_NB15_RAW_HEADERS}
            row_map.update(
                {
                    "srcip": f"175.45.176.{(counter % 4)}",
                    "sport": "-" if k == 0 else str(30000 + counter),
                    "dstip": f"149.171.126.{(counter % 3) + 10}",
                    "dsport": "0x000b" if k == 0 else "80",
                    "proto": "tcp" if counter % 2 == 0 else "udp",
                    "state": "FIN",
                    "dur": f"{0.2 + k * 0.05:.4f}",
                    "sbytes": str(400 + k * 25),
                    "dbytes": str(200 + k * 15),
                    "Spkts": str(4 + (k % 3)),
                    "Dpkts": str(2 + (k % 2)),
                    "Stime": str(base_ts + counter * 10),
                    "Ltime": str(base_ts + counter * 10 + 2),
                    "Sintpkt": "0.02",
                    "attack_cat": cat,
                    "Label": bin_lbl,
                }
            )
            lines.append(",".join(row_map[c] for c in UNSW_NB15_RAW_HEADERS))
            counter += 1
    path.write_bytes(("\ufeff" + "\n".join(lines) + "\n").encode("utf-8"))
    return path

def _make_cic_config(
    csv_path: Path,
    tmp_path: Path,
    *,
    experiment_id: str,
    seed: int = 42,
    split_seed: int = 42,
    episode_seeds: tuple[int, ...] = (42, 43),
    epochs: int = 2,
    k_shots: tuple[int, ...] = (1, 2),
    **overrides: Any,
) -> BaselineTrainingConfig:
    base_kwargs: dict[str, Any] = {
        "csv_path": csv_path,
        "dataset_profile": "cic_ids2017_traffic_labelling",
        "experiment_name": "cic_baseline",
        "experiment_id": experiment_id,
        "normal_labels": ("BENIGN",),
        "withheld_classes": ("PortScan",),
        "zero_day_protocol": "strict_unseen",
        "max_window_flows": 20_000,
        "min_window_flows": 10,
        "target_min_window_flows": 10,
        "min_distinct_classes": 2,
        "required_classes": ("BENIGN", "Web Attack \u2013 Brute Force"),
        "seed": seed,
        "split_seed": split_seed,
        "episode_seeds": episode_seeds,
        "epochs": epochs,
        "max_negatives": 128,
        "k_shots": k_shots,
        "experiments_dir": tmp_path / "experiments",
        "checkpoints_dir": tmp_path / "models" / "checkpoints",
    }
    base_kwargs.update(overrides)
    return BaselineTrainingConfig(**base_kwargs)

def test_e2e_cic_and_unsw_baseline_training_and_cli(tmp_path: Path) -> None:
    cic_csv = _write_synthetic_cic_csv(tmp_path / "cic.csv")
    cic_cfg = _make_cic_config(cic_csv, tmp_path, experiment_id="cic_base_v1", epochs=2)
    res_cic = run_baseline_training(cic_cfg)

    assert res_cic.selected_checkpoint_filename == "best.pt"
    assert res_cic.selected_checkpoint_reason == "BEST_VALIDATION_CONTRASTIVE_LOSS"
    assert (res_cic.checkpoints_dir / "best.pt").exists()
    assert (res_cic.checkpoints_dir / "last.pt").exists()
    assert (res_cic.artifacts_dir / GRAPH_PREPROCESSOR_FILENAME).exists()
    assert (res_cic.artifacts_dir / PROTOTYPE_BANK_FILENAME).exists()
    assert (res_cic.artifacts_dir / THRESHOLD_CALIBRATION_FILENAME).exists()
    assert (res_cic.artifacts_dir / BASELINE_MANIFEST_FILENAME).exists()

    m_cfg = res_cic.loaded_bundle.model_config
    assert (m_cfg.hidden_dim, m_cfg.edge_hidden_dim, m_cfg.embedding_dim, m_cfg.proj_dim) == (
        64,
        64,
        64,
        64,
    )
    assert (m_cfg.num_layers, m_cfg.heads) == (2, 4)

    manifest = res_cic.loaded_bundle.manifest
    assert manifest.dataset_source["source_mode"] == "local_file"
    assert manifest.dataset_source["is_db_registered"] is False
    assert "window_duration_sec" in manifest.window_selection
    assert manifest.window_selection["window_duration_sec"] == pytest.approx(313.0)
    assert "dominant_class_ratio" in manifest.window_selection
    assert "does not represent" in manifest.window_selection["representative_disclaimer"].lower()

    cic_warn_cfg = _make_cic_config(
        cic_csv,
        tmp_path / "warn_run",
        experiment_id="cic_warn_v1",
        epochs=1,
        min_expected_window_span_sec=600.0,
        burst_dominance_threshold=0.35,
    )
    res_warn = run_baseline_training(cic_warn_cfg)
    warn_text = " ".join(res_warn.window_summary["warnings"]).lower()
    assert "narrow burst" in warn_text
    assert "burst_dominance_threshold" in warn_text

    assert res_cic.loaded_bundle.preprocessor.fitted_edge_count == res_cic.split_counts["train_edges"]
    assert res_cic.calibration.num_calibration_samples == res_cic.split_counts["val_edges"]
    assert "PortScan" not in res_cic.loaded_bundle.prototype_bank.known_classes
    assert "PortScan" not in res_cic.calibration.calibration_classes
    assert res_cic.stage_a_result is not None
    assert res_cic.stage_b_summary is not None
    assert res_cic.stage_b_summary.status == "COMPLETED"

    unsw_csv = _write_synthetic_unsw_csv(tmp_path / "UNSW-NB15_1.csv")
    exit_code = main(
        [
            "--csv-path",
            str(unsw_csv),
            "--profile",
            "unsw_nb15_raw",
            "--experiment-name",
            "unsw_cli",
            "--experiment-id",
            "unsw_cli_v1",
            "--normal-labels",
            "Normal",
            "--withheld-classes",
            "Worms",
            "--epochs",
            "2",
            "--k-shots",
            "1",
            "2",
            "--experiments-dir",
            str(tmp_path / "experiments"),
            "--checkpoints-dir",
            str(tmp_path / "models" / "checkpoints"),
        ]
    )
    assert exit_code == 0
    unsw_loaded = load_baseline_artifacts(
        "unsw_cli_v1",
        experiments_dir=tmp_path / "experiments",
        checkpoints_dir=tmp_path / "models" / "checkpoints",
    )
    assert set(unsw_loaded.prototype_bank.known_classes) == {"Exploits", "Normal"}
    assert unsw_loaded.manifest.dataset_source["label_column"] == "attack_cat"

def test_reproducibility_with_fixed_seeds(tmp_path: Path) -> None:
    csv_path = _write_synthetic_cic_csv(tmp_path / "repro.csv")
    cfg_a = _make_cic_config(csv_path, tmp_path / "run_a", experiment_id="repro_exp", seed=123, split_seed=99)
    cfg_b = _make_cic_config(csv_path, tmp_path / "run_b", experiment_id="repro_exp", seed=123, split_seed=99)

    res_a = run_baseline_training(cfg_a)
    res_b = run_baseline_training(cfg_b)

    state_a = res_a.loaded_bundle.encoder.state_dict()
    state_b = res_b.loaded_bundle.encoder.state_dict()
    for key in state_a:
        torch.testing.assert_close(state_a[key], state_b[key], rtol=0.0, atol=0.0)

    torch.testing.assert_close(
        res_a.loaded_bundle.prototype_bank.prototypes,
        res_b.loaded_bundle.prototype_bank.prototypes,
        rtol=0.0,
        atol=0.0,
    )
    assert res_a.calibration.threshold == res_b.calibration.threshold
    np.testing.assert_array_equal(
        res_a.loaded_bundle.preprocessor.edge_scaler.mean_,
        res_b.loaded_bundle.preprocessor.edge_scaler.mean_,
    )
    assert res_a.stage_a_result is not None and res_b.stage_a_result is not None
    assert res_a.stage_a_result.unknown_detection == res_b.stage_a_result.unknown_detection

def test_no_label_leakage_or_withheld_leakage_into_ssl_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = _write_synthetic_cic_csv(tmp_path / "leak.csv")
    captured: dict[str, Any] = {}
    orig_fit = SelfSupervisedTrainer.fit

    def spy_fit(
        self: SelfSupervisedTrainer,
        pretrain_bundle: Any,
        *,
        val_bundle: Any = None,
        experiment_id: str | None = None,
        resume_from_filename: str | None = None,
    ) -> Any:
        captured["pretrain_keys"] = set(pretrain_bundle.data.keys())
        captured["val_keys"] = set(val_bundle.data.keys()) if val_bundle is not None else set()
        captured["pretrain_edge_trace_cols"] = set(pretrain_bundle.edge_traceability.columns)
        captured["pretrain_flow_ids"] = set(pretrain_bundle.edge_traceability["flow_id"].tolist())
        return orig_fit(
            self,
            pretrain_bundle,
            val_bundle=val_bundle,
            experiment_id=experiment_id,
            resume_from_filename=resume_from_filename,
        )

    monkeypatch.setattr(SelfSupervisedTrainer, "fit", spy_fit)

    cfg = _make_cic_config(csv_path, tmp_path, experiment_id="leak_check_v1")
    res = run_baseline_training(cfg)

    assert captured["pretrain_keys"].isdisjoint(FORBIDDEN_PYG_KEYS)
    assert captured["val_keys"].isdisjoint(FORBIDDEN_PYG_KEYS)
    assert "Label" not in captured["pretrain_edge_trace_cols"]
    assert res.split_counts["pretrain_edges"] == len(captured["pretrain_flow_ids"])

    eval_report = json.loads(
        (res.experiment_dir / "evaluation_report_stage_a_discovery.json").read_text(encoding="utf-8")
    )
    zd_pred_fids = {
        p["flow_id"]
        for p in eval_report["predictions"]["predictions"]
    }
    assert not (zd_pred_fids & captured["pretrain_flow_ids"])

def test_support_provenance_handles_dedicated_support_partition(tmp_path: Path) -> None:
    csv_path = _write_synthetic_cic_csv(tmp_path / "prov.csv", include_withheld=False)
    canon_dir = tmp_path / "canon"
    graph_dir = tmp_path / "graph"
    canonicalize_local_csv(csv_path, canon_dir, dataset_profile="cic_ids2017_traffic_labelling")
    build_graph_from_canonical_dir(canon_dir, graph_dir)
    artifacts = load_graph_artifacts(graph_dir)

    train_view = build_partition_graph_view(artifacts, [0, 1, 2, 16, 17, 18], view_name="train")
    prep = fit_graph_preprocessor(train_view)
    model_cfg = GraphTransformerConfig(node_dim=8, edge_dim=len(prep.edge_feature_names))
    encoder = GraphTransformerEncoder(model_cfg)
    encoder.eval()
    train_emb = extract_partition_embeddings(partition_view=train_view, preprocessor=prep, encoder=encoder)

    from types import SimpleNamespace

    fids = artifacts.edges_df["flow_id"].to_numpy(dtype=np.int64)
    split_stub = SimpleNamespace(
        support_indices=np.array([3, 19], dtype=np.int64),
        support_flow_ids=fids[[3, 19]],
        val_flow_ids=fids[[4, 20]],
        known_test_flow_ids=fids[[5, 21]],
        zero_day_eval_flow_ids=np.empty((0,), dtype=np.int64),
        novel_adaptation_pool_flow_ids=np.empty((0,), dtype=np.int64),
        novel_query_flow_ids=np.empty((0,), dtype=np.int64),
    )
    sup_emb, source_kind = _resolve_known_support_embeddings(
        window_view=artifacts,
        split_result=split_stub,
        train_embeddings=train_emb,
        preprocessor=prep,
        frozen_encoder=encoder,
        ckpt_payload={},
    )
    assert source_kind == "dedicated_support_partition"
    np.testing.assert_array_equal(sup_emb.flow_ids, split_stub.support_flow_ids)

def test_graph_preprocessor_persistence_and_corruption_validation(tmp_path: Path) -> None:
    csv_path = _write_synthetic_cic_csv(tmp_path / "prep.csv")
    canon_dir = tmp_path / "canon"
    graph_dir = tmp_path / "graph"
    canonicalize_local_csv(csv_path, canon_dir, dataset_profile="cic_ids2017_traffic_labelling")
    build_graph_from_canonical_dir(canon_dir, graph_dir)
    artifacts = load_graph_artifacts(graph_dir)

    fit_view = build_partition_graph_view(artifacts, list(range(10)), view_name="train")
    prep = fit_graph_preprocessor(fit_view)
    eval_view = build_partition_graph_view(artifacts, list(range(10, 20)), view_name="eval")

    prep_path = tmp_path / GRAPH_PREPROCESSOR_FILENAME
    save_graph_preprocessor(prep, prep_path)
    loaded = load_graph_preprocessor(prep_path)

    ds_orig = transform_graph_features(eval_view, prep)
    ds_loaded = transform_graph_features(eval_view, loaded)
    np.testing.assert_array_equal(ds_orig.node_x, ds_loaded.node_x)
    np.testing.assert_array_equal(ds_orig.edge_attr, ds_loaded.edge_attr)

    raw_payload = joblib.load(prep_path)
    raw_payload["artifact_version"] = "99.0.0"
    bad_ver = tmp_path / "bad_ver.joblib"
    joblib.dump(raw_payload, bad_ver)
    with pytest.raises(AppException) as exc_ver:
        load_graph_preprocessor(bad_ver)
    assert exc_ver.value.error_code == "INCOMPATIBLE_PREPROCESSOR_VERSION"

    with pytest.raises(AppException) as exc_miss:
        load_graph_preprocessor(tmp_path / "missing.joblib")
    assert exc_miss.value.error_code == "MISSING_PREPROCESSOR_ARTIFACT"

def test_artifact_integrity_tamper_detection_and_overwrite_protection(tmp_path: Path) -> None:
    csv_path = _write_synthetic_cic_csv(tmp_path / "tamper.csv")
    cfg = _make_cic_config(csv_path, tmp_path, experiment_id="tamper_v1", epochs=1)
    res = run_baseline_training(cfg)

    with pytest.raises(AppException) as exc_exists:
        run_baseline_training(cfg)
    assert exc_exists.value.error_code == "EXPERIMENT_ALREADY_EXISTS"

    store = BaselineArtifactStore(
        experiments_dir=tmp_path / "experiments",
        checkpoints_dir=tmp_path / "models" / "checkpoints",
    )
    with pytest.raises(AppException) as exc_art_exists:
        store.save_baseline_artifacts(
            experiment_id="tamper_v1",
            experiment_name="tamper",
            preprocessor=res.loaded_bundle.preprocessor,
            prototype_bank=res.loaded_bundle.prototype_bank,
            threshold_calibration=res.loaded_bundle.threshold_calibration,
            model_config=res.loaded_bundle.model_config,
            selected_checkpoint_filename="best.pt",
            selected_checkpoint_reason="BEST_VALIDATION_CONTRASTIVE_LOSS",
            best_checkpoint_available=True,
            last_checkpoint_available=True,
            best_val_loss=res.ssl_result.best_metric,
            dataset_source=res.loaded_bundle.manifest.dataset_source,
            training_config=res.loaded_bundle.manifest.training_config,
            split_provenance=res.loaded_bundle.manifest.split_provenance,
            window_selection=res.loaded_bundle.manifest.window_selection,
            reproducibility=res.loaded_bundle.manifest.reproducibility,
            evaluation_summary=res.loaded_bundle.manifest.evaluation_summary,
            overwrite=False,
        )
    assert exc_art_exists.value.error_code == "ARTIFACT_TARGET_EXISTS"

    with pytest.raises(AppException) as exc_proto:
        load_baseline_artifacts(
            "tamper_v1",
            experiments_dir=tmp_path / "experiments",
            checkpoints_dir=tmp_path / "models" / "checkpoints",
            expected_zero_day_protocol="unlabeled_exposure",
        )
    assert exc_proto.value.error_code == "INCOMPATIBLE_BASELINE_ARTIFACTS"

    cal_path = res.artifacts_dir / THRESHOLD_CALIBRATION_FILENAME
    orig_cal_text = cal_path.read_text(encoding="utf-8")
    cal_data = json.loads(orig_cal_text)
    cal_data["threshold"] = float(cal_data["threshold"]) + 0.05
    cal_path.write_text(json.dumps(cal_data, indent=2), encoding="utf-8")

    with pytest.raises(AppException) as exc_tamper:
        load_baseline_artifacts(
            "tamper_v1",
            experiments_dir=tmp_path / "experiments",
            checkpoints_dir=tmp_path / "models" / "checkpoints",
        )
    assert exc_tamper.value.error_code == "ARTIFACT_CHECKSUM_MISMATCH"
    cal_path.write_text(orig_cal_text, encoding="utf-8")

    bank_path = res.artifacts_dir / PROTOTYPE_BANK_FILENAME
    bank_bytes = bank_path.read_bytes()
    tampered_bank = bytes([bank_bytes[0] ^ 0xFF]) + bank_bytes[1:]
    bank_path.write_bytes(tampered_bank)
    with pytest.raises(AppException) as exc_bank_tamper:
        load_baseline_artifacts(
            "tamper_v1",
            experiments_dir=tmp_path / "experiments",
            checkpoints_dir=tmp_path / "models" / "checkpoints",
        )
    assert exc_bank_tamper.value.error_code == "ARTIFACT_CHECKSUM_MISMATCH"
    bank_path.write_bytes(bank_bytes)

    ckpt_path = res.checkpoints_dir / "best.pt"
    ckpt_bytes = ckpt_path.read_bytes()
    ckpt_path.write_bytes(bytes([ckpt_bytes[0] ^ 0xFF]) + ckpt_bytes[1:])
    with pytest.raises(AppException) as exc_ckpt_tamper:
        load_baseline_artifacts(
            "tamper_v1",
            experiments_dir=tmp_path / "experiments",
            checkpoints_dir=tmp_path / "models" / "checkpoints",
        )
    assert exc_ckpt_tamper.value.error_code == "ARTIFACT_CHECKSUM_MISMATCH"
    ckpt_path.write_bytes(ckpt_bytes)

def test_failure_cleanup_marks_failed_and_leaves_no_partial_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = _write_synthetic_cic_csv(tmp_path / "fail.csv")

    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AppException(
            message="Simulated failure during calibration.",
            status_code=500,
            error_code="SIMULATED_FAILURE",
        )

    monkeypatch.setattr("app.ml.baseline_pipeline.calibrate_rejection_threshold", boom)

    cfg = _make_cic_config(csv_path, tmp_path, experiment_id="fail_cleanup_v1", epochs=1)
    with pytest.raises(AppException) as exc_info:
        run_baseline_training(cfg)
    assert exc_info.value.error_code == "SIMULATED_FAILURE"

    exp_dir = tmp_path / "experiments" / "fail_cleanup_v1"
    assert not (exp_dir / "artifacts").exists()
    assert not any(p.name.startswith(".prep_") for p in (tmp_path / "experiments").iterdir())
    assert not any(p.name.startswith(".staging_") for p in exp_dir.iterdir())
    summary = json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "failed"

def test_insufficient_support_never_reduces_k_and_error_conditions(tmp_path: Path) -> None:
    csv_path = _write_synthetic_cic_csv(tmp_path / "k_skip.csv", n_withheld=12)
    cfg_k = _make_cic_config(
        csv_path,
        tmp_path,
        experiment_id="skip_k20_v1",
        epochs=1,
        k_shots=(1, 20),
    )
    res_k = run_baseline_training(cfg_k)
    assert res_k.stage_b_summary is not None
    k20_eps = [ep for ep in res_k.stage_b_summary.episode_results if ep.k_shot == 20]
    assert len(k20_eps) == len(cfg_k.episode_seeds)
    assert all(ep.skipped and ep.skip_reason == "NO_ELIGIBLE_NOVEL_CLASSES" for ep in k20_eps)
    assert all(
        any(s.required_min_count == 20 for s in ep.skipped_novel_classes)
        for ep in k20_eps
    )

    cfg_missing_req = _make_cic_config(
        csv_path,
        tmp_path,
        experiment_id="missing_req_v1",
        required_classes=("BENIGN", "NON_EXISTENT_CLASS"),
    )
    with pytest.raises(AppException) as exc_req:
        run_baseline_training(cfg_missing_req)
    assert exc_req.value.error_code == "MISSING_REQUIRED_CLASSES"
    assert not (tmp_path / "experiments" / "missing_req_v1").exists()

    cfg_missing_zd = _make_cic_config(
        csv_path,
        tmp_path,
        experiment_id="missing_zd_v1",
        withheld_classes=("NON_EXISTENT_ZERO_DAY",),
    )
    with pytest.raises(AppException) as exc_zd:
        run_baseline_training(cfg_missing_zd)
    assert exc_zd.value.error_code == "MISSING_WITHHELD_CLASSES"

    cfg_missing_norm = _make_cic_config(
        csv_path,
        tmp_path,
        experiment_id="missing_norm_v1",
        normal_labels=("MISSING_NORMAL",),
    )
    with pytest.raises(AppException) as exc_norm:
        run_baseline_training(cfg_missing_norm)
    assert exc_norm.value.error_code == "UNRESOLVED_NORMAL_LABELS"

    bad_ts_csv = _write_synthetic_cic_csv(tmp_path / "bad_ts.csv", valid_timestamps=False)
    cfg_bad_ts = _make_cic_config(bad_ts_csv, tmp_path, experiment_id="bad_ts_v1")
    with pytest.raises(AppException) as exc_ts:
        run_baseline_training(cfg_bad_ts)
    assert exc_ts.value.error_code in {"EMPTY_CSV_DATASET", "NO_VALID_TIMESTAMPS_FOR_WINDOW"}
    assert not (tmp_path / "experiments" / "bad_ts_v1").exists()
    assert not any(p.name.startswith(".prep_") for p in (tmp_path / "experiments").iterdir())

def test_last_checkpoint_fallback_and_require_best_flag(tmp_path: Path) -> None:
    header = (
        "Source IP,Destination IP,Source Port,Destination Port,Protocol,"
        "Timestamp,Flow Duration,Total Fwd Packets,Total Backward Packets,"
        "Total Length of Fwd Packets,Total Length of Bwd Packets,Label\n"
    )
    rows = [header]
    for k in range(5):
        rows.append(
            f"10.0.0.{(k % 3) + 1},10.0.1.{(k % 2) + 1},{40000 + k},80,6,"
            f"03/07/2017 09:00:{k:02d},100000,2,1,200,100,BENIGN\n"
        )
    tiny_csv = tmp_path / "tiny_one_val.csv"
    tiny_csv.write_text("".join(rows), encoding="utf-8")

    cfg_strict = BaselineTrainingConfig(
        csv_path=tiny_csv,
        dataset_profile="cic_ids2017_traffic_labelling",
        experiment_id="strict_best_v1",
        normal_labels=("BENIGN",),
        withheld_classes=(),
        min_window_flows=2,
        target_min_window_flows=2,
        min_distinct_classes=1,
        epochs=1,
        require_best_checkpoint=True,
        experiments_dir=tmp_path / "experiments",
        checkpoints_dir=tmp_path / "models" / "checkpoints",
    )
    with pytest.raises(AppException) as exc_best:
        run_baseline_training(cfg_strict)
    assert exc_best.value.error_code == "BEST_CHECKPOINT_UNAVAILABLE"
    assert not (tmp_path / "experiments" / "strict_best_v1" / "artifacts").exists()

    cfg_fallback = cfg_strict.model_copy(
        update={"experiment_id": "fallback_last_v1", "require_best_checkpoint": False}
    )
    res_fb = run_baseline_training(cfg_fallback)
    assert res_fb.selected_checkpoint_filename == "last.pt"
    assert res_fb.selected_checkpoint_reason == "FALLBACK_TO_LAST_NO_IMPROVING_VAL_CHECKPOINT"
    assert res_fb.stage_a_result is None
    assert "stage_a_zero_day_discovery" in res_fb.skipped_stages
    assert "stage_b_adaptation" in res_fb.skipped_stages
    assert res_fb.loaded_bundle.manifest.checkpoint_provenance["selected_checkpoint_filename"] == "last.pt"

def _snapshot_baseline_state(
    exp_id: str,
    tmp_path: Path,
    *,
    exp_root: Path | None = None,
    ckpt_root: Path | None = None,
) -> dict[str, Any]:
    resolved_exp_root = exp_root or (tmp_path / "experiments")
    resolved_ckpt_root = ckpt_root or (tmp_path / "models" / "checkpoints")
    bundle = load_baseline_artifacts(
        exp_id,
        experiments_dir=resolved_exp_root,
        checkpoints_dir=resolved_ckpt_root,
        verify_checksums=True,
    )
    summary = json.loads((resolved_exp_root / exp_id / "summary.json").read_text(encoding="utf-8"))
    ckpt_hashes = {
        p.name: p.read_bytes()
        for p in sorted((resolved_ckpt_root / exp_id).glob("*.pt"))
    }
    return {
        "created_at": bundle.manifest.created_at,
        "checkpoint_sha256": bundle.manifest.checkpoint_provenance["selected_checkpoint_sha256"],
        "threshold": bundle.threshold_calibration.threshold,
        "seed": bundle.manifest.reproducibility["seed"],
        "summary_status": summary["status"],
        "ckpt_bytes": ckpt_hashes,
    }

def _assert_no_temp_overwrite_dirs(
    tmp_path: Path,
    exp_id: str,
    *,
    exp_root: Path | None = None,
    ckpt_root: Path | None = None,
    ignore_names: set[str] | None = None,
) -> None:
    resolved_exp_root = exp_root or (tmp_path / "experiments")
    resolved_ckpt_root = ckpt_root or (tmp_path / "models" / "checkpoints")
    exp_dir = resolved_exp_root / exp_id
    ignored = ignore_names or set()
    for prefix in (
        ".prep_",
        ".rw_exp_",
        ".bk_exp_",
        ".quarantine_exp_",
        ".recover_quarantine_",
        ".rollback_quarantine_",
    ):
        assert not any(
            p.name.startswith(prefix) and p.name not in ignored
            for p in resolved_exp_root.iterdir()
        ), f"Unexpected temp/tx directory matching '{prefix}' in {resolved_exp_root}"
    for prefix in (
        ".rw_ckpt_",
        ".bk_ckpt_",
        ".quarantine_ckpt_",
        ".recover_quarantine_",
        ".rollback_quarantine_",
    ):
        assert not any(
            p.name.startswith(prefix) and p.name not in ignored
            for p in resolved_ckpt_root.iterdir()
        ), f"Unexpected temp/tx directory matching '{prefix}' in {resolved_ckpt_root}"
    for root_dir in (resolved_exp_root, resolved_ckpt_root):
        tx_dir = root_dir / _OVERWRITE_TX_DIRNAME
        if tx_dir.exists():
            assert not any(tx_dir.glob("*.json")), f"Leftover tx journal in {tx_dir}"
            assert not any(tx_dir.glob("*.tmp")), f"Leftover tx temp file in {tx_dir}"
    if exp_dir.exists():
        assert not any(p.name.startswith(".staging_") for p in exp_dir.iterdir())

def test_overwrite_preserves_existing_baseline_on_early_and_mid_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = _write_synthetic_cic_csv(tmp_path / "ow_early_mid.csv")
    exp_id = "ow_early_mid_v1"
    cfg_v1 = _make_cic_config(csv_path, tmp_path, experiment_id=exp_id, seed=42, epochs=1)
    run_baseline_training(cfg_v1)
    snap_v1 = _snapshot_baseline_state(exp_id, tmp_path)

    cfg_missing_csv = _make_cic_config(
        tmp_path / "does_not_exist.csv",
        tmp_path,
        experiment_id=exp_id,
        seed=99,
        overwrite=True,
    )
    with pytest.raises(AppException) as exc_csv:
        run_baseline_training(cfg_missing_csv)
    assert exc_csv.value.error_code == "RAW_FILE_MISSING"
    assert _snapshot_baseline_state(exp_id, tmp_path) == snap_v1
    _assert_no_temp_overwrite_dirs(tmp_path, exp_id)

    no_withheld_csv = _write_synthetic_cic_csv(tmp_path / "no_withheld.csv", include_withheld=False)
    cfg_missing_cls = _make_cic_config(
        no_withheld_csv,
        tmp_path,
        experiment_id=exp_id,
        seed=99,
        overwrite=True,
    )
    with pytest.raises(AppException) as exc_cls:
        run_baseline_training(cfg_missing_cls)
    assert exc_cls.value.error_code == "MISSING_WITHHELD_CLASSES"
    assert _snapshot_baseline_state(exp_id, tmp_path) == snap_v1
    _assert_no_temp_overwrite_dirs(tmp_path, exp_id)

    cfg_v2_attempt = _make_cic_config(
        csv_path, tmp_path, experiment_id=exp_id, seed=99, epochs=1, overwrite=True
    )
    with monkeypatch.context() as mp:
        def fail_ssl(*_args: Any, **_kwargs: Any) -> Any:
            raise AppException("Simulated SSL failure.", status_code=500, error_code="SIMULATED_SSL_FAIL")

        mp.setattr(SelfSupervisedTrainer, "fit", fail_ssl)
        with pytest.raises(AppException) as exc_ssl:
            run_baseline_training(cfg_v2_attempt)
        assert exc_ssl.value.error_code == "SIMULATED_SSL_FAIL"
    assert _snapshot_baseline_state(exp_id, tmp_path) == snap_v1
    _assert_no_temp_overwrite_dirs(tmp_path, exp_id)

    with monkeypatch.context() as mp:
        def fail_cal(*_args: Any, **_kwargs: Any) -> Any:
            raise AppException("Simulated calibration failure.", status_code=500, error_code="SIMULATED_CAL_FAIL")

        mp.setattr("app.ml.baseline_pipeline.calibrate_rejection_threshold", fail_cal)
        with pytest.raises(AppException) as exc_cal:
            run_baseline_training(cfg_v2_attempt)
        assert exc_cal.value.error_code == "SIMULATED_CAL_FAIL"
    assert _snapshot_baseline_state(exp_id, tmp_path) == snap_v1
    _assert_no_temp_overwrite_dirs(tmp_path, exp_id)

    with monkeypatch.context() as mp:
        def fail_save(*_args: Any, **_kwargs: Any) -> Any:
            raise AppException("Simulated artifact save failure.", status_code=500, error_code="SIMULATED_SAVE_FAIL")

        mp.setattr(BaselineArtifactStore, "save_baseline_artifacts", fail_save)
        with pytest.raises(AppException) as exc_save:
            run_baseline_training(cfg_v2_attempt)
        assert exc_save.value.error_code == "SIMULATED_SAVE_FAIL"
    assert _snapshot_baseline_state(exp_id, tmp_path) == snap_v1
    _assert_no_temp_overwrite_dirs(tmp_path, exp_id)

def test_overwrite_rollback_on_promotion_and_final_reload_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = _write_synthetic_cic_csv(tmp_path / "ow_promo.csv")
    exp_id = "ow_promo_v1"
    run_baseline_training(_make_cic_config(csv_path, tmp_path, experiment_id=exp_id, seed=42, epochs=1))
    snap_v1 = _snapshot_baseline_state(exp_id, tmp_path)

    cfg_v2 = _make_cic_config(csv_path, tmp_path, experiment_id=exp_id, seed=77, epochs=1, overwrite=True)
    exp_root = tmp_path / "experiments"
    ckpt_root = tmp_path / "models" / "checkpoints"
    exp_dir = exp_root / exp_id

    orig_replace = Path.replace
    with monkeypatch.context() as mp:
        def fail_exp_promote(self: Path, target: Path) -> Path:
            if target.resolve() == exp_dir.resolve() and ".rw_exp_" in str(self):
                raise OSError("Simulated mid-swap rename error on exp_dir")
            return orig_replace(self, target)

        mp.setattr(Path, "replace", fail_exp_promote)
        with pytest.raises(OSError, match="Simulated mid-swap rename error"):
            run_baseline_training(cfg_v2)

    assert _snapshot_baseline_state(exp_id, tmp_path) == snap_v1
    _assert_no_temp_overwrite_dirs(tmp_path, exp_id)

    orig_loader = load_baseline_artifacts
    observed_backups_during_verify: dict[str, bool] = {}

    with monkeypatch.context() as mp:
        def fail_live_reload(experiment_id_arg: str, **kwargs: Any) -> Any:
            if Path(kwargs.get("experiments_dir", "")).resolve() == exp_root.resolve():
                observed_backups_during_verify["exp_backup"] = any(
                    p.name.startswith(".bk_exp_") for p in exp_root.iterdir()
                )
                observed_backups_during_verify["ckpt_backup"] = any(
                    p.name.startswith(".bk_ckpt_") for p in ckpt_root.iterdir()
                )
                raise AppException(
                    "Simulated final live reload failure.",
                    status_code=500,
                    error_code="SIMULATED_FINAL_RELOAD_FAIL",
                )
            return orig_loader(experiment_id_arg, **kwargs)

        mp.setattr("app.ml.baseline_pipeline.load_baseline_artifacts", fail_live_reload)
        with pytest.raises(AppException) as exc_reload:
            run_baseline_training(cfg_v2)
        assert exc_reload.value.error_code == "SIMULATED_FINAL_RELOAD_FAIL"

    assert observed_backups_during_verify == {"exp_backup": True, "ckpt_backup": True}
    assert _snapshot_baseline_state(exp_id, tmp_path) == snap_v1
    _assert_no_temp_overwrite_dirs(tmp_path, exp_id)

def test_overwrite_crash_recovery_detection_on_subsequent_runs(tmp_path: Path) -> None:
    csv_path = _write_synthetic_cic_csv(tmp_path / "ow_crash.csv")
    exp_id = "ow_crash_v1"
    run_baseline_training(_make_cic_config(csv_path, tmp_path, experiment_id=exp_id, seed=42, epochs=1))
    snap_v1 = _snapshot_baseline_state(exp_id, tmp_path)

    exp_root = tmp_path / "experiments"
    ckpt_root = tmp_path / "models" / "checkpoints"
    exp_dir = exp_root / exp_id
    ckpt_dir = ckpt_root / exp_id
    tx_dir = exp_root / _OVERWRITE_TX_DIRNAME
    tx_path = tx_dir / f"{exp_id}.json"

    token = "deadbeef"
    bk_exp = exp_root / f".bk_exp_{token}"
    bk_ckpt = ckpt_root / f".bk_ckpt_{token}"
    rw_exp = exp_root / f".rw_exp_{token}"
    rw_ckpt = ckpt_root / f".rw_ckpt_{token}"
    prep_dir = exp_root / f".prep_{exp_id}_{token}"

    exp_dir.replace(bk_exp)
    ckpt_dir.replace(bk_ckpt)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "partial.pt").write_bytes(b"incomplete")
    (rw_exp / exp_id).mkdir(parents=True, exist_ok=True)
    (rw_exp / exp_id / "junk.txt").write_text("stale", encoding="utf-8")
    rw_ckpt.mkdir(parents=True, exist_ok=True)
    prep_dir.mkdir(parents=True, exist_ok=True)
    tx_dir.mkdir(parents=True, exist_ok=True)
    tx_path.write_text(
        json.dumps(
            {
                "schema_version": _OVERWRITE_TX_SCHEMA_VERSION,
                "experiment_id": exp_id,
                "run_token": token,
                "phase": "promoting",
                "zero_day_protocol": "strict_unseen",
                "had_exp_backup": True,
                "had_ckpt_backup": True,
                "backup_exp_dir": str(bk_exp),
                "backup_ckpt_dir": str(bk_ckpt),
                "stage_exp_dir": str(rw_exp / exp_id),
                "stage_ckpt_dir": str(rw_ckpt / exp_id),
                "prep_work_dir": str(prep_dir),
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(AppException) as exc_recover:
        run_baseline_training(_make_cic_config(csv_path, tmp_path, experiment_id=exp_id, overwrite=False))
    assert exc_recover.value.error_code == "EXPERIMENT_ALREADY_EXISTS"
    assert _snapshot_baseline_state(exp_id, tmp_path) == snap_v1
    _assert_no_temp_overwrite_dirs(tmp_path, exp_id)

    bk_stale_exp = exp_root / ".bk_exp_commit99"
    bk_stale_ckpt = ckpt_root / ".bk_ckpt_commit99"
    bk_stale_exp.mkdir(parents=True, exist_ok=True)
    (bk_stale_exp / "old.txt").write_text("old-backup", encoding="utf-8")
    bk_stale_ckpt.mkdir(parents=True, exist_ok=True)
    tx_dir.mkdir(parents=True, exist_ok=True)
    tx_path.write_text(
        json.dumps(
            {
                "schema_version": _OVERWRITE_TX_SCHEMA_VERSION,
                "experiment_id": exp_id,
                "run_token": "commit99",
                "phase": "committed",
                "zero_day_protocol": "strict_unseen",
                "had_exp_backup": True,
                "had_ckpt_backup": True,
                "backup_exp_dir": str(bk_stale_exp),
                "backup_ckpt_dir": str(bk_stale_ckpt),
                "stage_exp_dir": str(exp_root / ".rw_exp_commit99" / exp_id),
                "stage_ckpt_dir": str(ckpt_root / ".rw_ckpt_commit99" / exp_id),
                "prep_work_dir": str(exp_root / f".prep_{exp_id}_commit99"),
            }
        ),
        encoding="utf-8",
    )

    res_after_commit_cleanup = run_baseline_training(
        _make_cic_config(csv_path, tmp_path, experiment_id=exp_id, seed=55, epochs=1, overwrite=True)
    )
    assert res_after_commit_cleanup.loaded_bundle.manifest.reproducibility["seed"] == 55
    _assert_no_temp_overwrite_dirs(tmp_path, exp_id)

    exp_missing_bk = exp_root / ".bk_exp_missing1"
    ckpt_keep_bk = ckpt_root / ".bk_ckpt_missing1"
    ckpt_keep_bk.mkdir(parents=True, exist_ok=True)
    (ckpt_keep_bk / "preserved.marker").write_text("keep", encoding="utf-8")
    tx_dir.mkdir(parents=True, exist_ok=True)
    tx_path.write_text(
        json.dumps(
            {
                "schema_version": _OVERWRITE_TX_SCHEMA_VERSION,
                "experiment_id": exp_id,
                "run_token": "missing1",
                "phase": "verifying",
                "zero_day_protocol": "strict_unseen",
                "had_exp_backup": True,
                "had_ckpt_backup": True,
                "backup_exp_dir": str(exp_missing_bk),
                "backup_ckpt_dir": str(ckpt_keep_bk),
                "stage_exp_dir": str(exp_root / ".rw_exp_missing1" / exp_id),
                "stage_ckpt_dir": str(ckpt_root / ".rw_ckpt_missing1" / exp_id),
                "prep_work_dir": str(exp_root / f".prep_{exp_id}_missing1"),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(AppException) as exc_fail_rec:
        run_baseline_training(_make_cic_config(csv_path, tmp_path, experiment_id=exp_id, overwrite=True))
    assert exc_fail_rec.value.error_code == "INCOMPLETE_OVERWRITE_RECOVERY_FAILED"
    assert (ckpt_keep_bk / "preserved.marker").exists()
    assert tx_path.exists()

def test_overwrite_true_succeeds_and_keeps_overwrite_false_protected(tmp_path: Path) -> None:
    csv_path = _write_synthetic_cic_csv(tmp_path / "ow_success.csv")
    exp_id = "ow_success_v1"
    res_v1 = run_baseline_training(
        _make_cic_config(csv_path, tmp_path, experiment_id=exp_id, seed=42, epochs=1)
    )
    snap_v1 = _snapshot_baseline_state(exp_id, tmp_path)

    with pytest.raises(AppException) as exc_blocked:
        run_baseline_training(
            _make_cic_config(csv_path, tmp_path, experiment_id=exp_id, seed=88, epochs=2, overwrite=False)
        )
    assert exc_blocked.value.error_code == "EXPERIMENT_ALREADY_EXISTS"
    assert _snapshot_baseline_state(exp_id, tmp_path) == snap_v1

    res_v2 = run_baseline_training(
        _make_cic_config(csv_path, tmp_path, experiment_id=exp_id, seed=88, epochs=2, overwrite=True)
    )
    assert res_v2.experiment_dir == (tmp_path / "experiments" / exp_id).resolve()
    assert res_v2.artifacts_dir == (tmp_path / "experiments" / exp_id / "artifacts").resolve()
    assert res_v2.checkpoints_dir == (tmp_path / "models" / "checkpoints" / exp_id).resolve()
    assert res_v2.loaded_bundle.artifacts_dir == res_v2.artifacts_dir
    assert res_v2.loaded_bundle.checkpoints_dir == res_v2.checkpoints_dir
    assert res_v2.loaded_bundle.manifest.reproducibility["seed"] == 88
    assert res_v2.loaded_bundle.manifest.training_config["completed_epochs"] == 2
    assert res_v2.loaded_bundle.manifest.created_at != res_v1.loaded_bundle.manifest.created_at

    snap_v2 = _snapshot_baseline_state(exp_id, tmp_path)
    assert snap_v2["seed"] == 88
    assert snap_v2["summary_status"] == "completed"
    _assert_no_temp_overwrite_dirs(tmp_path, exp_id)

def _hold_os_lock_subprocess(lock_path: Path) -> subprocess.Popen[str]:
    script = (
        "import os, sys\n"
        "p = sys.argv[1]\n"
        "os.makedirs(os.path.dirname(p), exist_ok=True)\n"
        "fd = os.open(p, os.O_CREAT | os.O_RDWR, 0o600)\n"
        "if os.name == 'nt':\n"
        "    import msvcrt\n"
        "    if os.fstat(fd).st_size == 0:\n"
        "        os.write(fd, b'1')\n"
        "    os.lseek(fd, 0, os.SEEK_SET)\n"
        "    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)\n"
        "else:\n"
        "    import fcntl\n"
        "    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "print('LOCKED', flush=True)\n"
        "sys.stdin.read()\n"
        "if os.name == 'nt':\n"
        "    os.lseek(fd, 0, os.SEEK_SET)\n"
        "    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)\n"
        "else:\n"
        "    fcntl.flock(fd, fcntl.LOCK_UN)\n"
        "os.close(fd)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script, str(lock_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    ready = proc.stdout.readline().strip()
    assert ready == "LOCKED", f"Subprocess failed to acquire lock: {proc.stderr.read() if proc.stderr else ready}"
    return proc

def test_shared_checkpoint_root_concurrent_overwrite_rejected_and_locks_released(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = _write_synthetic_cic_csv(tmp_path / "shared_ckpt.csv")
    exp_id = "shared_ckpt_exp"
    exp_root_0 = tmp_path / "0_exp"
    exp_root_a = tmp_path / "a_exp"
    shared_ckpt = tmp_path / "m_ckpt"
    exp_root_z = tmp_path / "z_exp"

    run_baseline_training(
        _make_cic_config(
            csv_path,
            tmp_path,
            experiment_id=exp_id,
            seed=42,
            epochs=1,
            experiments_dir=exp_root_a,
            checkpoints_dir=shared_ckpt,
        )
    )
    snap_a_v1 = _snapshot_baseline_state(exp_id, tmp_path, exp_root=exp_root_a, ckpt_root=shared_ckpt)

    orig_fit = SelfSupervisedTrainer.fit
    entered = threading.Event()
    release = threading.Event()

    with monkeypatch.context() as mp, ThreadPoolExecutor(max_workers=2) as pool:
        def gated_fit(self: SelfSupervisedTrainer, *args: Any, **kwargs: Any) -> Any:
            result = orig_fit(self, *args, **kwargs)
            if (
                kwargs.get("experiment_id") == exp_id
                and self.checkpoint_manager.base_dir.parent == shared_ckpt.resolve()
                and not entered.is_set()
            ):
                entered.set()
                assert release.wait(timeout=15)
            return result

        mp.setattr(SelfSupervisedTrainer, "fit", gated_fit)

        fut_first = pool.submit(
            run_baseline_training,
            _make_cic_config(
                csv_path,
                tmp_path,
                experiment_id=exp_id,
                seed=77,
                epochs=1,
                overwrite=True,
                experiments_dir=exp_root_a,
                checkpoints_dir=shared_ckpt,
            ),
        )
        assert entered.wait(timeout=15)

        assert (_norm_root_key(exp_root_a), exp_id) in _ACTIVE_ROOT_LOCKS
        assert (_norm_root_key(shared_ckpt), exp_id) in _ACTIVE_ROOT_LOCKS
        assert _tx_lock_path(exp_root_a, exp_id).exists()
        assert _tx_lock_path(shared_ckpt, exp_id).exists()

        tx_journal_path = exp_root_a / _OVERWRITE_TX_DIRNAME / f"{exp_id}.json"
        tx_before = tx_journal_path.read_text(encoding="utf-8")
        rw_ckpt_dirs_before = sorted(p.name for p in shared_ckpt.iterdir() if p.name.startswith(".rw_ckpt_"))
        assert len(rw_ckpt_dirs_before) == 1

        with pytest.raises(AppException) as exc_partial_order:
            run_baseline_training(
                _make_cic_config(
                    csv_path,
                    tmp_path,
                    experiment_id=exp_id,
                    seed=99,
                    epochs=1,
                    overwrite=True,
                    experiments_dir=exp_root_0,
                    checkpoints_dir=shared_ckpt,
                )
            )
        assert exc_partial_order.value.status_code == 409
        assert exc_partial_order.value.error_code == "OVERWRITE_IN_PROGRESS"
        assert (_norm_root_key(exp_root_0), exp_id) not in _ACTIVE_ROOT_LOCKS
        assert not (exp_root_0 / _OVERWRITE_TX_DIRNAME / f"{exp_id}.json").exists()

        with pytest.raises(AppException) as exc_ckpt_first:
            run_baseline_training(
                _make_cic_config(
                    csv_path,
                    tmp_path,
                    experiment_id=exp_id,
                    seed=99,
                    epochs=1,
                    overwrite=True,
                    experiments_dir=exp_root_z,
                    checkpoints_dir=shared_ckpt,
                )
            )
        assert exc_ckpt_first.value.error_code == "OVERWRITE_IN_PROGRESS"
        assert (_norm_root_key(exp_root_z), exp_id) not in _ACTIVE_ROOT_LOCKS

        assert tx_journal_path.read_text(encoding="utf-8") == tx_before
        assert sorted(p.name for p in shared_ckpt.iterdir() if p.name.startswith(".rw_ckpt_")) == rw_ckpt_dirs_before
        assert _snapshot_baseline_state(exp_id, tmp_path, exp_root=exp_root_a, ckpt_root=shared_ckpt) == snap_a_v1

        release.set()
        res_first = fut_first.result(timeout=60)
        assert res_first.loaded_bundle.manifest.reproducibility["seed"] == 77

    assert (_norm_root_key(exp_root_a), exp_id) not in _ACTIVE_ROOT_LOCKS
    assert (_norm_root_key(shared_ckpt), exp_id) not in _ACTIVE_ROOT_LOCKS
    assert _tx_lock_path(exp_root_a, exp_id).exists()
    assert _tx_lock_path(shared_ckpt, exp_id).exists()
    _assert_no_temp_overwrite_dirs(tmp_path, exp_id, exp_root=exp_root_a, ckpt_root=shared_ckpt)

    entered.clear()
    release.clear()

    with monkeypatch.context() as mp, ThreadPoolExecutor(max_workers=2) as pool:
        def failing_gated_fit(self: SelfSupervisedTrainer, *args: Any, **kwargs: Any) -> Any:
            if not entered.is_set():
                entered.set()
                assert release.wait(timeout=15)
            raise AppException("Simulated mid-run fail", status_code=500, error_code="SIMULATED_MID_FAIL")

        mp.setattr(SelfSupervisedTrainer, "fit", failing_gated_fit)

        fut_fail = pool.submit(
            run_baseline_training,
            _make_cic_config(
                csv_path,
                tmp_path,
                experiment_id=exp_id,
                seed=55,
                epochs=1,
                overwrite=True,
                experiments_dir=exp_root_0,
                checkpoints_dir=shared_ckpt,
            ),
        )
        assert entered.wait(timeout=15)

        with pytest.raises(AppException) as exc_during_fail:
            run_baseline_training(
                _make_cic_config(
                    csv_path,
                    tmp_path,
                    experiment_id=exp_id,
                    seed=66,
                    overwrite=True,
                    experiments_dir=exp_root_z,
                    checkpoints_dir=shared_ckpt,
                )
            )
        assert exc_during_fail.value.error_code == "OVERWRITE_IN_PROGRESS"

        release.set()
        with pytest.raises(AppException) as exc_t1_fail:
            fut_fail.result(timeout=30)
        assert exc_t1_fail.value.error_code == "SIMULATED_MID_FAIL"

    assert (_norm_root_key(exp_root_0), exp_id) not in _ACTIVE_ROOT_LOCKS
    assert (_norm_root_key(shared_ckpt), exp_id) not in _ACTIVE_ROOT_LOCKS
    res_z = run_baseline_training(
        _make_cic_config(
            csv_path,
            tmp_path,
            experiment_id=exp_id,
            seed=66,
            epochs=1,
            overwrite=True,
            experiments_dir=exp_root_z,
            checkpoints_dir=shared_ckpt,
        )
    )
    assert res_z.loaded_bundle.manifest.reproducibility["seed"] == 66
    _assert_no_temp_overwrite_dirs(tmp_path, exp_id, exp_root=exp_root_z, ckpt_root=shared_ckpt)

def test_concurrent_same_roots_distinct_ids_and_cross_process_persistent_locks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = _write_synthetic_cic_csv(tmp_path / "concurrent_same.csv")
    exp_root = tmp_path / "experiments"
    ckpt_root = tmp_path / "models" / "checkpoints"
    exp_a = "lock_exp_a"
    exp_b = "lock_exp_b"

    run_baseline_training(_make_cic_config(csv_path, tmp_path, experiment_id=exp_a, seed=42, epochs=1))
    snap_a_v1 = _snapshot_baseline_state(exp_a, tmp_path)

    orig_fit = SelfSupervisedTrainer.fit
    a_entered = threading.Event()
    a_release = threading.Event()

    with monkeypatch.context() as mp, ThreadPoolExecutor(max_workers=2) as pool:
        def fit_with_gate(self: SelfSupervisedTrainer, *args: Any, **kwargs: Any) -> Any:
            if kwargs.get("experiment_id") == exp_a and not a_entered.is_set():
                a_entered.set()
                assert a_release.wait(timeout=20)
            return orig_fit(self, *args, **kwargs)

        mp.setattr(SelfSupervisedTrainer, "fit", fit_with_gate)

        fut_a = pool.submit(
            run_baseline_training,
            _make_cic_config(csv_path, tmp_path, experiment_id=exp_a, seed=71, epochs=1, overwrite=True),
        )
        assert a_entered.wait(timeout=15)

        journal_a = exp_root / _OVERWRITE_TX_DIRNAME / f"{exp_a}.json"
        journal_text_before = journal_a.read_text(encoding="utf-8")
        for ow_flag in (True, False):
            with pytest.raises(AppException) as exc_same:
                run_baseline_training(
                    _make_cic_config(csv_path, tmp_path, experiment_id=exp_a, overwrite=ow_flag)
                )
            assert exc_same.value.status_code == 409
            assert exc_same.value.error_code == "OVERWRITE_IN_PROGRESS"
        assert journal_a.read_text(encoding="utf-8") == journal_text_before
        assert _snapshot_baseline_state(exp_a, tmp_path) == snap_a_v1

        fut_b = pool.submit(
            run_baseline_training,
            _make_cic_config(csv_path, tmp_path, experiment_id=exp_b, seed=42, epochs=1),
        )
        res_b = fut_b.result(timeout=45)
        assert res_b.experiment_id == exp_b

        a_release.set()
        res_a = fut_a.result(timeout=60)
        assert res_a.loaded_bundle.manifest.reproducibility["seed"] == 71

    exp_lock_file = _tx_lock_path(exp_root, exp_a)
    ckpt_lock_file = _tx_lock_path(ckpt_root, exp_a)
    assert exp_lock_file.exists()
    assert ckpt_lock_file.exists()
    _assert_no_temp_overwrite_dirs(tmp_path, exp_a)
    _assert_no_temp_overwrite_dirs(tmp_path, exp_b)

    for held_lock in (exp_lock_file, ckpt_lock_file):
        proc = _hold_os_lock_subprocess(held_lock)
        try:
            with pytest.raises(AppException) as exc_proc:
                run_baseline_training(
                    _make_cic_config(csv_path, tmp_path, experiment_id=exp_a, seed=82, epochs=1, overwrite=True)
                )
            assert exc_proc.value.error_code == "OVERWRITE_IN_PROGRESS"
            assert (_norm_root_key(exp_root), exp_a) not in _ACTIVE_ROOT_LOCKS
            assert (_norm_root_key(ckpt_root), exp_a) not in _ACTIVE_ROOT_LOCKS
        finally:
            assert proc.stdin is not None
            proc.stdin.close()
            proc.wait(timeout=10)

    res_seq = run_baseline_training(
        _make_cic_config(csv_path, tmp_path, experiment_id=exp_a, seed=83, epochs=1, overwrite=True)
    )
    assert res_seq.loaded_bundle.manifest.reproducibility["seed"] == 83
    assert exp_lock_file.exists()
    assert ckpt_lock_file.exists()

def test_idempotent_partial_rollback_and_crash_reconciliation_boundaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = _write_synthetic_cic_csv(tmp_path / "reconcile.csv")
    exp_id = "ow_reconcile_v1"
    run_baseline_training(_make_cic_config(csv_path, tmp_path, experiment_id=exp_id, seed=42, epochs=1))
    snap_v1 = _snapshot_baseline_state(exp_id, tmp_path)

    exp_root = tmp_path / "experiments"
    ckpt_root = tmp_path / "models" / "checkpoints"
    exp_dir = exp_root / exp_id
    ckpt_dir = ckpt_root / exp_id
    tx_dir = exp_root / _OVERWRITE_TX_DIRNAME
    tx_path = tx_dir / f"{exp_id}.json"

    unrelated_exp = exp_root / "unrelated_exp_keep"
    unrelated_exp.mkdir(parents=True, exist_ok=True)
    (unrelated_exp / "keep.txt").write_text("unrelated-exp-data", encoding="utf-8")
    unrelated_exp_q = exp_root / ".quarantine_exp_other999_keep1234"
    unrelated_exp_q.mkdir(parents=True, exist_ok=True)
    (unrelated_exp_q / "keep.txt").write_text("foreign-quarantine-exp", encoding="utf-8")
    unrelated_ckpt = ckpt_root / "unrelated_ckpt_keep"
    unrelated_ckpt.mkdir(parents=True, exist_ok=True)
    (unrelated_ckpt / "keep.pt").write_bytes(b"unrelated-ckpt-data")
    unrelated_ckpt_q = ckpt_root / ".quarantine_ckpt_other999_keep1234"
    unrelated_ckpt_q.mkdir(parents=True, exist_ok=True)
    (unrelated_ckpt_q / "keep.pt").write_bytes(b"foreign-quarantine-ckpt")

    cfg_v2 = _make_cic_config(csv_path, tmp_path, experiment_id=exp_id, seed=91, epochs=1, overwrite=True)
    orig_loader = load_baseline_artifacts
    orig_replace = Path.replace

    with monkeypatch.context() as mp:
        def fail_live_verify(experiment_id_arg: str, **kwargs: Any) -> Any:
            if Path(kwargs.get("experiments_dir", "")).resolve() == exp_root.resolve():
                raise AppException("Simulated live verify fail", status_code=500, error_code="SIM_VERIFY_FAIL")
            return orig_loader(experiment_id_arg, **kwargs)

        def fail_ckpt_restore_once(self: Path, target: Path) -> Path:
            if target.resolve() == ckpt_dir.resolve() and self.name.startswith(".bk_ckpt_"):
                raise OSError("Simulated transient checkpoint backup restore lock")
            return orig_replace(self, target)

        mp.setattr("app.ml.baseline_pipeline.load_baseline_artifacts", fail_live_verify)
        mp.setattr(Path, "replace", fail_ckpt_restore_once)
        with pytest.raises(AppException) as exc_partial:
            run_baseline_training(cfg_v2)
        assert exc_partial.value.error_code == "SIM_VERIFY_FAIL"

    assert tx_path.exists()
    tx_after_partial = json.loads(tx_path.read_text(encoding="utf-8"))
    assert tx_after_partial["phase"] == "rolling_back"
    assert tx_after_partial["exp_restored"] is True
    assert tx_after_partial["ckpt_restored"] is False
    assert Path(tx_after_partial["backup_ckpt_dir"]).exists()

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "colliding1.pt").write_bytes(b"collide-retry1")
    with monkeypatch.context() as mp:
        def fail_ckpt_restore_retry1(self: Path, target: Path) -> Path:
            if target.resolve() == ckpt_dir.resolve() and self.name.startswith(".bk_ckpt_"):
                raise OSError("Simulated retry #1 checkpoint lock")
            return orig_replace(self, target)

        mp.setattr(Path, "replace", fail_ckpt_restore_retry1)
        with pytest.raises(OSError, match="Simulated retry #1"):
            run_baseline_training(cfg_v2)

    tx_after_retry1 = json.loads(tx_path.read_text(encoding="utf-8"))
    q_dirs_after_retry1 = tx_after_retry1["quarantine_dirs"]
    assert len(q_dirs_after_retry1) == 1
    assert Path(q_dirs_after_retry1[0]).exists()

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "colliding2.pt").write_bytes(b"collide-retry2")
    with pytest.raises(AppException) as exc_recovered_col:
        run_baseline_training(_make_cic_config(csv_path, tmp_path, experiment_id=exp_id, overwrite=False))
    assert exc_recovered_col.value.error_code == "EXPERIMENT_ALREADY_EXISTS"
    assert _snapshot_baseline_state(exp_id, tmp_path) == snap_v1
    foreign_keep = {unrelated_exp_q.name, unrelated_ckpt_q.name}
    _assert_no_temp_overwrite_dirs(tmp_path, exp_id, ignore_names=foreign_keep)

    tok2 = "expre123"
    bk_exp2 = exp_root / f".bk_exp_{tok2}"
    bk_ckpt2 = ckpt_root / f".bk_ckpt_{tok2}"
    rw_exp2 = exp_root / f".rw_exp_{tok2}"
    rw_ckpt2 = ckpt_root / f".rw_ckpt_{tok2}"
    prep2 = exp_root / f".prep_{exp_id}_{tok2}"

    ckpt_dir.replace(bk_ckpt2)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "stale.pt").write_bytes(b"stale")
    (rw_exp2 / exp_id).mkdir(parents=True, exist_ok=True)
    (rw_exp2 / exp_id / "displaced.marker").write_text("v2-exp", encoding="utf-8")
    rw_ckpt2.mkdir(parents=True, exist_ok=True)
    prep2.mkdir(parents=True, exist_ok=True)
    tx_dir.mkdir(parents=True, exist_ok=True)
    tx_path.write_text(
        json.dumps(
            {
                "schema_version": _OVERWRITE_TX_SCHEMA_VERSION,
                "experiment_id": exp_id,
                "run_token": tok2,
                "phase": "rolling_back",
                "rollback_origin_phase": "verifying",
                "exp_restored": False,
                "ckpt_restored": False,
                "quarantine_dirs": [],
                "zero_day_protocol": "strict_unseen",
                "had_exp_backup": True,
                "had_ckpt_backup": True,
                "backup_exp_dir": str(bk_exp2),
                "backup_ckpt_dir": str(bk_ckpt2),
                "stage_exp_dir": str(rw_exp2 / exp_id),
                "stage_ckpt_dir": str(rw_ckpt2 / exp_id),
                "prep_work_dir": str(prep2),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(AppException) as exc_rec2:
        run_baseline_training(_make_cic_config(csv_path, tmp_path, experiment_id=exp_id, overwrite=False))
    assert exc_rec2.value.error_code == "EXPERIMENT_ALREADY_EXISTS"
    assert _snapshot_baseline_state(exp_id, tmp_path) == snap_v1
    _assert_no_temp_overwrite_dirs(tmp_path, exp_id, ignore_names=foreign_keep)

    tok3 = "ckpre456"
    rw_ckpt3 = ckpt_root / f".rw_ckpt_{tok3}"
    (rw_ckpt3 / exp_id).mkdir(parents=True, exist_ok=True)
    (rw_ckpt3 / exp_id / "displaced_ckpt.pt").write_bytes(b"v2-ckpt")
    (exp_root / f".rw_exp_{tok3}").mkdir(parents=True, exist_ok=True)
    (exp_root / f".prep_{exp_id}_{tok3}").mkdir(parents=True, exist_ok=True)
    tx_path.write_text(
        json.dumps(
            {
                "schema_version": _OVERWRITE_TX_SCHEMA_VERSION,
                "experiment_id": exp_id,
                "run_token": tok3,
                "phase": "rolling_back",
                "rollback_origin_phase": "verifying",
                "exp_restored": True,
                "ckpt_restored": False,
                "quarantine_dirs": [],
                "zero_day_protocol": "strict_unseen",
                "had_exp_backup": True,
                "had_ckpt_backup": True,
                "backup_exp_dir": str(exp_root / f".bk_exp_{tok3}"),
                "backup_ckpt_dir": str(ckpt_root / f".bk_ckpt_{tok3}"),
                "stage_exp_dir": str(exp_root / f".rw_exp_{tok3}" / exp_id),
                "stage_ckpt_dir": str(rw_ckpt3 / exp_id),
                "prep_work_dir": str(exp_root / f".prep_{exp_id}_{tok3}"),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(AppException) as exc_rec3:
        run_baseline_training(_make_cic_config(csv_path, tmp_path, experiment_id=exp_id, overwrite=False))
    assert exc_rec3.value.error_code == "EXPERIMENT_ALREADY_EXISTS"
    assert _snapshot_baseline_state(exp_id, tmp_path) == snap_v1
    _assert_no_temp_overwrite_dirs(tmp_path, exp_id, ignore_names=foreign_keep)

    tok4 = "qdisc789"
    bk_exp4 = exp_root / f".bk_exp_{tok4}"
    bk_ckpt4 = ckpt_root / f".bk_ckpt_{tok4}"
    q_exp4 = exp_root / f".quarantine_exp_{tok4}_crashq01"
    q_ckpt4 = ckpt_root / f".quarantine_ckpt_{tok4}_crashq02"
    exp_dir.replace(bk_exp4)
    ckpt_dir.replace(bk_ckpt4)
    q_exp4.mkdir(parents=True, exist_ok=True)
    (q_exp4 / "displaced.txt").write_text("v2-displaced", encoding="utf-8")
    q_ckpt4.mkdir(parents=True, exist_ok=True)
    (q_ckpt4 / "displaced.pt").write_bytes(b"v2-displaced")
    tx_path.write_text(
        json.dumps(
            {
                "schema_version": _OVERWRITE_TX_SCHEMA_VERSION,
                "experiment_id": exp_id,
                "run_token": tok4,
                "phase": "rolling_back",
                "rollback_origin_phase": "verifying",
                "exp_restored": False,
                "ckpt_restored": False,
                "quarantine_dirs": [],
                "zero_day_protocol": "strict_unseen",
                "had_exp_backup": True,
                "had_ckpt_backup": True,
                "backup_exp_dir": str(bk_exp4),
                "backup_ckpt_dir": str(bk_ckpt4),
                "stage_exp_dir": str(exp_root / f".rw_exp_{tok4}" / exp_id),
                "stage_ckpt_dir": str(ckpt_root / f".rw_ckpt_{tok4}" / exp_id),
                "prep_work_dir": str(exp_root / f".prep_{exp_id}_{tok4}"),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(AppException) as exc_rec4:
        run_baseline_training(_make_cic_config(csv_path, tmp_path, experiment_id=exp_id, overwrite=False))
    assert exc_rec4.value.error_code == "EXPERIMENT_ALREADY_EXISTS"
    assert _snapshot_baseline_state(exp_id, tmp_path) == snap_v1
    _assert_no_temp_overwrite_dirs(tmp_path, exp_id, ignore_names=foreign_keep)

    assert (unrelated_exp / "keep.txt").read_text(encoding="utf-8") == "unrelated-exp-data"
    assert (unrelated_exp_q / "keep.txt").read_text(encoding="utf-8") == "foreign-quarantine-exp"
    assert (unrelated_ckpt / "keep.pt").read_bytes() == b"unrelated-ckpt-data"
    assert (unrelated_ckpt_q / "keep.pt").read_bytes() == b"foreign-quarantine-ckpt"

def test_tampered_and_foreign_ownership_journal_paths_rejected(tmp_path: Path) -> None:
    csv_path = _write_synthetic_cic_csv(tmp_path / "tamper_tx.csv")
    exp_id = "ow_tx_tamper_v1"
    exp_root = tmp_path / "experiments"
    ckpt_root = tmp_path / "models" / "checkpoints"
    tx_dir = exp_root / _OVERWRITE_TX_DIRNAME
    tx_path = tx_dir / f"{exp_id}.json"

    foreign_tok = "foreign9"
    owner_tok = "owner123"

    unexpected_sibling = exp_root / "unexpected_prefix_dir"
    unexpected_sibling.mkdir(parents=True, exist_ok=True)
    (unexpected_sibling / "keep.txt").write_text("do-not-delete", encoding="utf-8")

    foreign_bk_exp = exp_root / f".bk_exp_{foreign_tok}"
    foreign_bk_exp.mkdir(parents=True, exist_ok=True)
    (foreign_bk_exp / "marker.txt").write_text("foreign-backup", encoding="utf-8")

    foreign_rw_exp = exp_root / f".rw_exp_{foreign_tok}" / exp_id
    foreign_rw_exp.mkdir(parents=True, exist_ok=True)
    (foreign_rw_exp / "marker.txt").write_text("foreign-stage", encoding="utf-8")

    foreign_prep = exp_root / f".prep_{exp_id}_{foreign_tok}"
    foreign_prep.mkdir(parents=True, exist_ok=True)
    (foreign_prep / "marker.txt").write_text("foreign-prep", encoding="utf-8")

    foreign_q = exp_root / f".quarantine_exp_{foreign_tok}_abcd12"
    foreign_q.mkdir(parents=True, exist_ok=True)
    (foreign_q / "marker.txt").write_text("foreign-q", encoding="utf-8")

    foreign_bk_ckpt = ckpt_root / f".bk_ckpt_{foreign_tok}"
    foreign_bk_ckpt.mkdir(parents=True, exist_ok=True)
    (foreign_bk_ckpt / "marker.pt").write_bytes(b"foreign-ckpt")

    def base_owner_payload(**overrides: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": _OVERWRITE_TX_SCHEMA_VERSION,
            "experiment_id": exp_id,
            "run_token": owner_tok,
            "phase": "verifying",
            "had_exp_backup": True,
            "had_ckpt_backup": True,
            "backup_exp_dir": str(exp_root / f".bk_exp_{owner_tok}"),
            "backup_ckpt_dir": str(ckpt_root / f".bk_ckpt_{owner_tok}"),
            "stage_exp_dir": str(exp_root / f".rw_exp_{owner_tok}" / exp_id),
            "stage_ckpt_dir": str(ckpt_root / f".rw_ckpt_{owner_tok}" / exp_id),
            "prep_work_dir": str(exp_root / f".prep_{exp_id}_{owner_tok}"),
            "quarantine_dirs": [],
        }
        payload.update(overrides)
        return payload

    tamper_cases: list[dict[str, Any]] = [
        base_owner_payload(backup_exp_dir=str(foreign_bk_exp)),
        base_owner_payload(backup_ckpt_dir=str(foreign_bk_ckpt)),
        base_owner_payload(stage_exp_dir=str(foreign_rw_exp)),
        base_owner_payload(prep_work_dir=str(foreign_prep)),
        base_owner_payload(quarantine_dirs=[str(foreign_q)]),
        base_owner_payload(backup_exp_dir=str(unexpected_sibling)),
        base_owner_payload(stage_exp_dir=str(exp_root / ".." / "escaped_outside" / exp_id)),
        base_owner_payload(stage_exp_dir=str(exp_root / f".rw_exp_{owner_tok}" / "different_exp")),
        base_owner_payload(run_token="../bad"),
        base_owner_payload(run_token="ab"),
    ]

    tx_dir.mkdir(parents=True, exist_ok=True)
    for case_payload in tamper_cases:
        tx_path.write_text(json.dumps(case_payload), encoding="utf-8")
        with pytest.raises(AppException) as exc_tamper:
            run_baseline_training(_make_cic_config(csv_path, tmp_path, experiment_id=exp_id, overwrite=True))
        assert exc_tamper.value.status_code == 409
        assert exc_tamper.value.error_code == "CORRUPT_OVERWRITE_TRANSACTION"

        assert tx_path.exists()
        assert (unexpected_sibling / "keep.txt").read_text(encoding="utf-8") == "do-not-delete"
        assert (foreign_bk_exp / "marker.txt").read_text(encoding="utf-8") == "foreign-backup"
        assert (foreign_rw_exp / "marker.txt").read_text(encoding="utf-8") == "foreign-stage"
        assert (foreign_prep / "marker.txt").read_text(encoding="utf-8") == "foreign-prep"
        assert (foreign_q / "marker.txt").read_text(encoding="utf-8") == "foreign-q"
        assert (foreign_bk_ckpt / "marker.pt").read_bytes() == b"foreign-ckpt"

def test_quarantine_symlink_entries_skipped_in_both_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_path = _write_synthetic_cic_csv(tmp_path / "sym_q.csv")
    exp_id = "ow_sym_q_v1"
    run_baseline_training(_make_cic_config(csv_path, tmp_path, experiment_id=exp_id, seed=42, epochs=1))
    snap_v1 = _snapshot_baseline_state(exp_id, tmp_path)

    exp_root = tmp_path / "experiments"
    ckpt_root = tmp_path / "models" / "checkpoints"
    exp_dir = exp_root / exp_id
    ckpt_dir = ckpt_root / exp_id
    tx_dir = exp_root / _OVERWRITE_TX_DIRNAME
    tx_path = tx_dir / f"{exp_id}.json"

    outside_root = tmp_path / "outside_protected"
    out_exp_target = outside_root / "exp_target"
    out_ckpt_target = outside_root / "ckpt_target"
    out_exp_target.mkdir(parents=True, exist_ok=True)
    out_ckpt_target.mkdir(parents=True, exist_ok=True)
    (out_exp_target / "important.txt").write_text("preserve-exp-outside", encoding="utf-8")
    (out_ckpt_target / "important.pt").write_bytes(b"preserve-ckpt-outside")

    tok1 = "symtok01"
    bk_exp1 = exp_root / f".bk_exp_{tok1}"
    bk_ckpt1 = ckpt_root / f".bk_ckpt_{tok1}"
    real_q1 = exp_root / f".quarantine_exp_{tok1}_real01"
    sym_exp1 = exp_root / f".quarantine_exp_{tok1}_sym001"
    sym_ckpt1 = ckpt_root / f".quarantine_ckpt_{tok1}_sym002"

    exp_dir.replace(bk_exp1)
    ckpt_dir.replace(bk_ckpt1)
    real_q1.mkdir(parents=True, exist_ok=True)
    (real_q1 / "stale.txt").write_text("clean-me", encoding="utf-8")
    sym_exp1.symlink_to(out_exp_target, target_is_directory=True)
    sym_ckpt1.symlink_to(out_ckpt_target, target_is_directory=True)

    tx_dir.mkdir(parents=True, exist_ok=True)
    tx_path.write_text(
        json.dumps(
            {
                "schema_version": _OVERWRITE_TX_SCHEMA_VERSION,
                "experiment_id": exp_id,
                "run_token": tok1,
                "phase": "rolling_back",
                "rollback_origin_phase": "verifying",
                "exp_restored": False,
                "ckpt_restored": False,
                "quarantine_dirs": [],
                "zero_day_protocol": "strict_unseen",
                "had_exp_backup": True,
                "had_ckpt_backup": True,
                "backup_exp_dir": str(bk_exp1),
                "backup_ckpt_dir": str(bk_ckpt1),
                "stage_exp_dir": str(exp_root / f".rw_exp_{tok1}" / exp_id),
                "stage_ckpt_dir": str(ckpt_root / f".rw_ckpt_{tok1}" / exp_id),
                "prep_work_dir": str(exp_root / f".prep_{exp_id}_{tok1}"),
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(AppException) as exc_sym1:
        run_baseline_training(_make_cic_config(csv_path, tmp_path, experiment_id=exp_id, overwrite=False))
    assert exc_sym1.value.error_code == "EXPERIMENT_ALREADY_EXISTS"
    assert _snapshot_baseline_state(exp_id, tmp_path) == snap_v1
    assert not real_q1.exists()
    assert sym_exp1.is_symlink()
    assert sym_ckpt1.is_symlink()
    assert (out_exp_target / "important.txt").read_text(encoding="utf-8") == "preserve-exp-outside"
    assert (out_ckpt_target / "important.pt").read_bytes() == b"preserve-ckpt-outside"
    _assert_no_temp_overwrite_dirs(tmp_path, exp_id, ignore_names={sym_exp1.name, sym_ckpt1.name})

    tok2 = "symtok02"
    bk_exp2 = exp_root / f".bk_exp_{tok2}"
    bk_ckpt2 = ckpt_root / f".bk_ckpt_{tok2}"
    sym_exp2 = exp_root / f".quarantine_exp_{tok2}_sym003"
    sym_ckpt2 = ckpt_root / f".quarantine_ckpt_{tok2}_sym004"

    exp_dir.replace(bk_exp2)
    ckpt_dir.replace(bk_ckpt2)
    sym_exp2.symlink_to(out_exp_target, target_is_directory=True)
    sym_ckpt2.symlink_to(out_ckpt_target, target_is_directory=True)

    tx_path.write_text(
        json.dumps(
            {
                "schema_version": _OVERWRITE_TX_SCHEMA_VERSION,
                "experiment_id": exp_id,
                "run_token": tok2,
                "phase": "rolling_back",
                "rollback_origin_phase": "verifying",
                "exp_restored": False,
                "ckpt_restored": False,
                "quarantine_dirs": [],
                "zero_day_protocol": "strict_unseen",
                "had_exp_backup": True,
                "had_ckpt_backup": True,
                "backup_exp_dir": str(bk_exp2),
                "backup_ckpt_dir": str(bk_ckpt2),
                "stage_exp_dir": str(exp_root / f".rw_exp_{tok2}" / exp_id),
                "stage_ckpt_dir": str(ckpt_root / f".rw_ckpt_{tok2}" / exp_id),
                "prep_work_dir": str(exp_root / f".prep_{exp_id}_{tok2}"),
            }
        ),
        encoding="utf-8",
    )

    orig_is_symlink = Path.is_symlink
    with monkeypatch.context() as mp:
        def fake_is_symlink(self: Path) -> bool:
            if self.name in {sym_exp2.name, sym_ckpt2.name}:
                return False
            return orig_is_symlink(self)

        mp.setattr(Path, "is_symlink", fake_is_symlink)
        with pytest.raises(AppException) as exc_sym2:
            run_baseline_training(_make_cic_config(csv_path, tmp_path, experiment_id=exp_id, overwrite=False))
        assert exc_sym2.value.error_code == "EXPERIMENT_ALREADY_EXISTS"

    assert _snapshot_baseline_state(exp_id, tmp_path) == snap_v1
    assert sym_exp2.is_symlink()
    assert sym_ckpt2.is_symlink()
    assert (out_exp_target / "important.txt").read_text(encoding="utf-8") == "preserve-exp-outside"
    assert (out_ckpt_target / "important.pt").read_bytes() == b"preserve-ckpt-outside"
    _assert_no_temp_overwrite_dirs(
        tmp_path,
        exp_id,
        ignore_names={sym_exp1.name, sym_ckpt1.name, sym_exp2.name, sym_ckpt2.name},
    )

def test_strict_journal_boolean_and_rollback_origin_phase_validation(tmp_path: Path) -> None:
    csv_path = _write_synthetic_cic_csv(tmp_path / "strict_types.csv")
    exp_id = "ow_strict_types_v1"
    exp_root = tmp_path / "experiments"
    ckpt_root = tmp_path / "models" / "checkpoints"
    tx_dir = exp_root / _OVERWRITE_TX_DIRNAME
    tx_path = tx_dir / f"{exp_id}.json"

    tok = "strict01"
    bk_exp = exp_root / f".bk_exp_{tok}"
    bk_ckpt = ckpt_root / f".bk_ckpt_{tok}"
    unrelated = exp_root / "unrelated_types_keep"
    bk_exp.mkdir(parents=True, exist_ok=True)
    (bk_exp / "marker.txt").write_text("keep-exp-bk", encoding="utf-8")
    bk_ckpt.mkdir(parents=True, exist_ok=True)
    (bk_ckpt / "marker.pt").write_bytes(b"keep-ckpt-bk")
    unrelated.mkdir(parents=True, exist_ok=True)
    (unrelated / "keep.txt").write_text("keep-unrelated", encoding="utf-8")

    def make_payload(**overrides: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": _OVERWRITE_TX_SCHEMA_VERSION,
            "experiment_id": exp_id,
            "run_token": tok,
            "phase": "rolling_back",
            "rollback_origin_phase": "verifying",
            "exp_restored": False,
            "ckpt_restored": False,
            "quarantine_dirs": [],
            "had_exp_backup": True,
            "had_ckpt_backup": True,
            "backup_exp_dir": str(bk_exp),
            "backup_ckpt_dir": str(bk_ckpt),
            "stage_exp_dir": str(exp_root / f".rw_exp_{tok}" / exp_id),
            "stage_ckpt_dir": str(ckpt_root / f".rw_ckpt_{tok}" / exp_id),
            "prep_work_dir": str(exp_root / f".prep_{exp_id}_{tok}"),
        }
        for key, val in overrides.items():
            if val is KeyError:
                payload.pop(key, None)
            else:
                payload[key] = val
        return payload

    invalid_payloads: list[dict[str, Any]] = [
        make_payload(had_exp_backup="true"),
        make_payload(had_exp_backup="false"),
        make_payload(had_exp_backup=1),
        make_payload(had_exp_backup=0),
        make_payload(had_exp_backup=None),
        make_payload(had_exp_backup=KeyError),
        make_payload(had_ckpt_backup="true"),
        make_payload(had_ckpt_backup="false"),
        make_payload(had_ckpt_backup=1),
        make_payload(had_ckpt_backup=0),
        make_payload(had_ckpt_backup=None),
        make_payload(had_ckpt_backup=KeyError),
        make_payload(exp_restored="false"),
        make_payload(exp_restored=1),
        make_payload(exp_restored=None),
        make_payload(ckpt_restored="true"),
        make_payload(ckpt_restored=0),
        make_payload(ckpt_restored=None),
        make_payload(rollback_origin_phase="rolling_back"),
        make_payload(rollback_origin_phase="committed"),
        make_payload(rollback_origin_phase="staging"),
        make_payload(rollback_origin_phase="unknown"),
        make_payload(rollback_origin_phase=""),
        make_payload(rollback_origin_phase=123),
        make_payload(rollback_origin_phase=True),
        make_payload(phase="invalid_phase"),
        make_payload(phase=123),
        make_payload(phase=None),
    ]

    tx_dir.mkdir(parents=True, exist_ok=True)
    for payload in invalid_payloads:
        tx_path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(AppException) as exc_bad:
            run_baseline_training(_make_cic_config(csv_path, tmp_path, experiment_id=exp_id, overwrite=True))
        assert exc_bad.value.status_code == 409
        assert exc_bad.value.error_code == "CORRUPT_OVERWRITE_TRANSACTION"

        assert tx_path.exists()
        assert (bk_exp / "marker.txt").read_text(encoding="utf-8") == "keep-exp-bk"
        assert (bk_ckpt / "marker.pt").read_bytes() == b"keep-ckpt-bk"
        assert (unrelated / "keep.txt").read_text(encoding="utf-8") == "keep-unrelated"
