"""Isolated full-dataset windowed M4.6.3 evaluation runner (no DB or production writes)."""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from sklearn.metrics import roc_auc_score

BACKEND_ROOT = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import get_settings  # noqa: E402
from app.ml.baseline_artifacts import load_baseline_artifacts  # noqa: E402
from app.ml.embedding_extractor import extract_partition_embeddings  # noqa: E402
from app.ml.experimental.m463_calibration import M463CalibrationResult, predict_m463  # noqa: E402
from app.ml.experimental.m463_multimodal_prototypes import MultiModalPrototypeBank  # noqa: E402
from app.ml.graph_dataset import load_graph_artifacts  # noqa: E402
from app.services.graph_builder import (  # noqa: E402
    _build_and_stage_graph_artifacts,
    _read_canonical_artifacts_for_graph,
)
from app.services.preprocessing_service import canonicalize_local_csv  # noqa: E402

DEFAULT_M463_DIR = Path(
    r"C:\Users\jay\.gemini\antigravity\brain\1c7ccbdc-52ad-489a-88fe-c0f87e495d93\scratch\m463_experiments"
)
DEFAULT_SCRATCH_EVAL_DIR = Path(
    r"C:\Users\jay\.gemini\antigravity\brain\1c7ccbdc-52ad-489a-88fe-c0f87e495d93\scratch\m463_full_eval"
)


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _get_peak_rss_mb() -> float:
    counters = _PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
    proc = ctypes.windll.kernel32.GetCurrentProcess()
    if ctypes.windll.psapi.GetProcessMemoryInfo(proc, ctypes.byref(counters), counters.cb):
        return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
    return 0.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_frozen_m463(m463_dir: Path) -> tuple[MultiModalPrototypeBank, M463CalibrationResult, dict[str, str]]:
    cfg = json.loads((m463_dir / "m463_config.json").read_text(encoding="utf-8"))
    man = json.loads((m463_dir / "m463_manifest.json").read_text(encoding="utf-8"))
    res = json.loads((m463_dir / "m463_results.json").read_text(encoding="utf-8"))
    bank_path = m463_dir / "m463_cic_multimodal_prototype_v1_bank.pt"
    bank_pt = torch.load(bank_path, map_location="cpu", weights_only=False)
    rec_meta = next(r for r in res["ablation_grid"] if r["config_id"] == cfg["frozen_candidate_config"])

    cal = M463CalibrationResult(
        mode=rec_meta["calibration_mode"],
        global_threshold=float(rec_meta["calibration"]["global_threshold"]),
        class_thresholds=rec_meta["calibration"]["class_thresholds"],
        margin_threshold=float(rec_meta["calibration"]["margin_threshold"]),
        target_false_rejection_rate=0.05,
        actual_val_false_rejection_rate=float(rec_meta["calibration"]["actual_val_frr"]),
        num_validation_samples=int(man["split_counts"]["validation"]),
    )
    bank = MultiModalPrototypeBank(
        class_names=tuple(bank_pt["class_names"]),
        normal_class="BENIGN",
        prototypes=bank_pt["prototypes"],
        prototype_class_indices=tuple(bank_pt["prototype_class_indices"]),
        support_counts=bank_pt["support_counts"],
        benign_subcluster_counts=tuple(bank_pt["benign_subcluster_counts"]),
        benign_cluster_count=10,
        benign_support_flow_ids=(),
        benign_support_flow_ids_sha256=bank_pt["benign_support_flow_ids_sha256"],
        attack_support_flow_ids={k: tuple(v) for k, v in bank_pt["attack_support_flow_ids"].items()},
        embedding_dim=int(bank_pt["prototypes"].shape[1]),
    )
    hashes = {
        "m463_bank_sha256": _sha256_file(bank_path),
        "m463_config_sha256": _sha256_file(m463_dir / "m463_config.json"),
        "m463_manifest_sha256": _sha256_file(m463_dir / "m463_manifest.json"),
    }
    return bank, cal, hashes


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated M4.6.3 full-dataset windowed evaluation.")
    parser.add_argument("--csv-path", type=Path, required=True)
    parser.add_argument("--expected-sha256", type=str, required=True)
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--window-size", type=int, default=20_000)
    parser.add_argument("--m463-dir", type=Path, default=DEFAULT_M463_DIR)
    parser.add_argument("--scratch-dir", type=Path, default=DEFAULT_SCRATCH_EVAL_DIR)
    args = parser.parse_args()

    t_start = time.perf_counter()
    work_dir = (args.scratch_dir / args.run_name).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify raw CSV SHA-256
    actual_csv_sha = _sha256_file(args.csv_path)
    assert actual_csv_sha == args.expected_sha256, (
        f"Raw CSV SHA-256 mismatch: {actual_csv_sha} != {args.expected_sha256}"
    )

    # 2. Load frozen M4.6.2 encoder/preprocessor and M4.6.3 bank/threshold
    settings = get_settings()
    loaded = load_baseline_artifacts(
        "m462_cic_webattacks_src",
        experiments_dir=Path(settings.experiments_dir),
        checkpoints_dir=Path(settings.checkpoints_dir),
        verify_checksums=True,
        device="cpu",
    )
    bank, cal, m463_hashes = _load_frozen_m463(args.m463_dir)

    # 3. Ingest & canonicalize into isolated scratch canonical dir (labels isolated in labels.parquet)
    t_prep0 = time.perf_counter()
    canonical_dir = work_dir / "canonical"
    prep_res = canonicalize_local_csv(
        args.csv_path,
        canonical_dir,
        dataset_profile="cic_ids2017_traffic_labelling",
        overwrite=True,
    )
    prep_sec = time.perf_counter() - t_prep0

    # 4. Read canonical flows only (never labels.parquet) and partition into consecutive non-overlapping windows
    _, flow_records = _read_canonical_artifacts_for_graph(canonical_dir)
    total_flows = len(flow_records)
    assert total_flows == prep_res.output_record_count
    num_windows = math.ceil(total_flows / args.window_size)

    graphs_dir = work_dir / "graphs"
    shutil.rmtree(graphs_dir, ignore_errors=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    pred_chunks: list[pd.DataFrame] = []
    window_summaries: list[dict[str, Any]] = []
    t_inf0 = time.perf_counter()

    for w_idx in range(num_windows):
        start_i = w_idx * args.window_size
        end_i = min((w_idx + 1) * args.window_size, total_flows)
        chunk_records = flow_records[start_i:end_i]

        w_dir = graphs_dir / f"window_{w_idx:02d}"
        built, _ = _build_and_stage_graph_artifacts(
            chunk_records,
            w_dir,
            metadata_extra={
                "window_index": w_idx,
                "window_strategy": "sequential_window",
                "offset": start_i,
                "selected_flow_count": len(chunk_records),
            },
        )
        art = load_graph_artifacts(w_dir)
        assert "label" not in art.edges_df.columns and "label_str" not in art.edges_df.columns
        assert "label" not in art.nodes_df.columns

        ext = extract_partition_embeddings(
            partition_view=art,
            preprocessor=loaded.preprocessor,
            encoder=loaded.encoder,
            device="cpu",
            checkpoint_metadata=loaded.checkpoint_payload,
        )
        assert np.array_equal(
            ext.flow_ids.astype(np.int64),
            art.edge_traceability["flow_id"].to_numpy(dtype=np.int64),
        )
        pred = predict_m463(bank=bank, query_embeddings=ext.embeddings, calibration=cal)

        # Continuous binary anomaly score: max(sim_BF, sim_XSS) - sim_BENIGN
        sims = pred.similarity_matrix
        anom_score = np.maximum(sims[:, 1], sims[:, 2]) - sims[:, 0]

        w_df = pd.DataFrame(
            {
                "flow_id": ext.flow_ids.astype(np.int64),
                "window_index": w_idx,
                "protocol": art.edges_df["protocol"].astype(str).to_numpy(),
                "dst_port": art.edges_df["dst_port"].to_numpy(),
                "category": list(pred.predicted_categories),
                "predicted_class": [None if c == "UNKNOWN" else c for c in pred.predicted_classes],
                "max_similarity": pred.max_similarities.astype(np.float64),
                "anomaly_score": anom_score.astype(np.float64),
                "threshold": cal.global_threshold,
            }
        )
        pred_chunks.append(w_df)
        window_summaries.append(
            {
                "window_index": w_idx,
                "offset": start_i,
                "flow_count": len(chunk_records),
                "node_count": len(built.node_records),
                "normal_count": int((w_df["category"] == "NORMAL").sum()),
                "known_attack_count": int((w_df["category"] == "KNOWN_ATTACK").sum()),
                "unknown_count": int((w_df["category"] == "UNKNOWN").sum()),
                "status": "completed",
            }
        )

    inf_sec = time.perf_counter() - t_inf0

    # 5. Consolidate predictions & run strict integrity assertions before offline label join
    all_pred_df = pd.concat(pred_chunks, ignore_index=True)
    assert len(all_pred_df) == total_flows
    assert all_pred_df["flow_id"].nunique() == total_flows
    canonical_fids = np.asarray([int(r["flow_id"]) for r in flow_records], dtype=np.int64)
    assert np.array_equal(all_pred_df["flow_id"].to_numpy(dtype=np.int64), canonical_fids)

    pred_path = work_dir / "predictions.parquet"
    pq.write_table(pa.Table.from_pandas(all_pred_df, preserve_index=False), pred_path)
    pred_sha = _sha256_file(pred_path)

    # 6. Offline ground-truth evaluation (join on flow_id)
    lbl_df = pd.read_parquet(canonical_dir / "labels.parquet")
    lbl_col = [c for c in lbl_df.columns if c not in ("flow_id", "source_row_index")][0]
    merged = all_pred_df.merge(lbl_df[["flow_id", lbl_col]], on="flow_id", how="left")
    assert int(merged[lbl_col].isna().sum()) == 0
    merged["true_label"] = merged[lbl_col].astype(str).str.strip()

    cm_cat = {
        str(k): {str(ck): int(cv) for ck, cv in row.items()}
        for k, row in pd.crosstab(merged["true_label"], merged["category"]).to_dict("index").items()
    }
    merged["pred_cls_full"] = merged["predicted_class"].fillna("UNKNOWN")
    cm_cls = {
        str(k): {str(ck): int(cv) for ck, cv in row.items()}
        for k, row in pd.crosstab(merged["true_label"], merged["pred_cls_full"]).to_dict("index").items()
    }

    b = merged[merged["true_label"] == "BENIGN"]
    atk_classes = sorted(c for c in merged["true_label"].unique() if c != "BENIGN")
    per_attack: dict[str, dict[str, Any]] = {}
    for cls in atk_classes:
        sub = merged[merged["true_label"] == cls]
        n_cls = len(sub)
        n_unk = int((sub["category"] == "UNKNOWN").sum())
        n_ka = int((sub["category"] == "KNOWN_ATTACK").sum())
        n_norm = int((sub["category"] == "NORMAL").sum())
        per_attack[cls] = {
            "count": n_cls,
            "unknown_rejection_count": n_unk,
            "unknown_rejection_rate": n_unk / n_cls,
            "known_attack_misattribution_count": n_ka,
            "known_attack_misattribution_rate": n_ka / n_cls,
            "false_negative_normal_count": n_norm,
            "false_negative_rate": n_norm / n_cls,
            "total_anomaly_recall": (n_unk + n_ka) / n_cls,
        }

    b_norm = int((b["category"] == "NORMAL").sum())
    b_ka = int((b["category"] == "KNOWN_ATTACK").sum())
    b_unk = int((b["category"] == "UNKNOWN").sum())

    y_true_bin = (merged["true_label"] != "BENIGN").astype(int)
    y_pred_bin = (merged["category"] != "NORMAL").astype(int)
    tp = int(((y_true_bin == 1) & (y_pred_bin == 1)).sum())
    fp = int(((y_true_bin == 0) & (y_pred_bin == 1)).sum())
    fn = int(((y_true_bin == 1) & (y_pred_bin == 0)).sum())
    tn = int(((y_true_bin == 0) & (y_pred_bin == 0)).sum())
    bin_prec = tp / (tp + fp) if (tp + fp) else 0.0
    bin_rec = tp / (tp + fn) if (tp + fn) else 0.0
    bin_f1 = 2 * bin_prec * bin_rec / (bin_prec + bin_rec) if (bin_prec + bin_rec) else 0.0
    auroc = float(roc_auc_score(y_true_bin, merged["anomaly_score"]))

    proto_bd = {
        f"{k[0]}|{k[1]}": {str(ck): int(cv) for ck, cv in row.items()}
        for k, row in pd.crosstab(
            [merged["true_label"], merged["protocol"]], merged["category"]
        )
        .to_dict("index")
        .items()
    }
    top_ports = merged["dst_port"].value_counts().head(6).index
    sub_p = merged[merged["dst_port"].isin(top_ports)]
    port_bd = {
        f"{k[0]}|{int(k[1])}": {str(ck): int(cv) for ck, cv in row.items()}
        for k, row in pd.crosstab([sub_p["true_label"], sub_p["dst_port"]], sub_p["category"])
        .to_dict("index")
        .items()
    }

    total_sec = time.perf_counter() - t_start
    peak_rss_mb = _get_peak_rss_mb()

    report = {
        "run_name": args.run_name,
        "csv_path": str(args.csv_path),
        "raw_csv_sha256": actual_csv_sha,
        "predictions_parquet": str(pred_path),
        "predictions_sha256": pred_sha,
        "m463_hashes": m463_hashes,
        "threshold": cal.global_threshold,
        "total_flows": total_flows,
        "num_windows": num_windows,
        "window_summaries": window_summaries,
        "integrity_verified": {
            "total_predictions_match": len(all_pred_df) == total_flows,
            "unique_flow_ids_match": all_pred_df["flow_id"].nunique() == total_flows,
            "canonical_alignment_match": True,
            "missing_labels": 0,
            "all_windows_completed": all(w["status"] == "completed" for w in window_summaries),
        },
        "pooled_metrics": {
            "benign_count": len(b),
            "benign_specificity": b_norm / len(b),
            "benign_total_fpr": (b_ka + b_unk) / len(b),
            "benign_known_attack_fpr": b_ka / len(b),
            "benign_unknown_rate": b_unk / len(b),
            "per_attack": per_attack,
            "binary_anomaly": {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": bin_prec,
                "recall": bin_rec,
                "f1": bin_f1,
                "auroc": auroc,
                "auroc_score_definition": "max(sim_BruteForce, sim_XSS) - max_m(sim_BENIGN_m)",
            },
            "confusion_matrix_category": cm_cat,
            "confusion_matrix_class": cm_cls,
            "protocol_breakdown": proto_bd,
            "top_dst_port_breakdown": port_bd,
        },
        "resources": {
            "preprocessing_sec": prep_sec,
            "windowed_graph_and_inference_sec": inf_sec,
            "total_wall_sec": total_sec,
            "peak_rss_mb": peak_rss_mb,
        },
    }

    report_path = work_dir / "eval_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "window_summaries"}, indent=2))
    print(f"Report written to: {report_path}")


if __name__ == "__main__":
    main()
