
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_m46_benchmark import (
    get_os_process_memory_mb,
    measure_stage,
    run_cross_dataset_benchmark,
    run_single_dataset_benchmark,
    validate_dataset_compatibility,
    validate_k_shot_support_distribution,
    write_benchmark_report,
)

from app.core.exceptions import AppException
from app.ml.baseline_pipeline import BaselineTrainingConfig


def _write_synthetic_canonical_csv(
    path: Path,
    specs: list[tuple[str, int, int]],
) -> Path:
    header = (
        "src_ip,dst_ip,src_port,dst_port,protocol,timestamp,flow_end_ts,"
        "flow_duration_sec,fwd_packets,bwd_packets,fwd_bytes,bwd_bytes,label\n"
    )
    rows: list[str] = [header]
    idx = 0
    for label, count, ts_offset in specs:
        for k in range(count):
            if label == "BENIGN":
                src, dst, dport, proto = f"192.168.1.{(k % 3) + 1}", f"172.16.0.{(k % 3) + 1}", 80, "TCP"
                dur, fpkt, bpkt, fbyt, bbyt = 0.4 + k * 0.01, 4, 4, 400 + k * 5, 420 + k * 5
            elif label == "DoS":
                src, dst, dport, proto = f"192.168.50.{(k % 3) + 1}", f"172.16.5.{(k % 3) + 1}", 443, "TCP"
                dur, fpkt, bpkt, fbyt, bbyt = 2.5 + k * 0.02, 14, 12, 3200 + k * 10, 2600 + k * 10
            elif label == "PortScan":
                src, dst, dport, proto = f"10.20.0.{(k % 2) + 1}", "10.20.99.10", 22, "TCP"
                dur, fpkt, bpkt, fbyt, bbyt = 0.02, 20, 1, 1400, 60
            else:
                src, dst, dport, proto = f"198.51.100.{(k % 3) + 10}", "203.0.113.99", 9999, "ICMP"
                dur, fpkt, bpkt, fbyt, bbyt = 80.0 + k, 600, 0, 900_000, 0
            ts_start = 1_600_000_000 + ts_offset + k
            ts_end = ts_start + dur
            rows.append(
                f"{src},{dst},{40000 + idx},{dport},{proto},{ts_start},{ts_end:.4f},"
                f"{dur:.4f},{fpkt},{bpkt},{fbyt},{bbyt},{label}\n"
            )
            idx += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(rows), encoding="utf-8")
    return path

def _strip_runtime_telemetry(payload: dict) -> dict:
    cloned = json.loads(json.dumps(payload))
    if "result" in cloned and isinstance(cloned["result"], dict):
        cloned["result"].pop("runtime_telemetry", None)
        cloned["result"].pop("window_summary", None)
        cloned["result"].pop("calibration", None)
    return cloned

def test_dataset_compatibility_rejects_missing_and_incompatible_csv(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(AppException) as missing_exc:
        validate_dataset_compatibility(missing, dataset_profile="cic_ids2017_traffic_labelling")
    assert missing_exc.value.error_code == "DATASET_FILE_NOT_FOUND"

    ml_cve_csv = tmp_path / "MachineLearningCVE.csv"
    ml_cve_csv.write_text("Destination Port,Flow Duration,Label\n80,1000,BENIGN\n", encoding="utf-8")
    with pytest.raises(AppException) as cic_exc:
        validate_dataset_compatibility(ml_cve_csv, dataset_profile="cic_ids2017_traffic_labelling")
    assert cic_exc.value.error_code == "INCOMPATIBLE_DATASET_SCHEMA"

    unsw_split_csv = tmp_path / "UNSW_NB15_training-set.csv"
    unsw_split_csv.write_text(
        ",".join(f"col{i}" for i in range(45)) + "\n" + ",".join("0" for _ in range(45)) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AppException) as unsw_exc:
        validate_dataset_compatibility(unsw_split_csv, dataset_profile="unsw_nb15_raw")
    assert unsw_exc.value.error_code == "INCOMPATIBLE_DATASET_SCHEMA"

def test_k_shot_support_validation_fails_closed_when_insufficient() -> None:
    dist = {"BENIGN": 40, "DoS": 30, "RareZeroDay": 6}
    with pytest.raises(AppException) as exc_info:
        validate_k_shot_support_distribution(
            dist,
            withheld_classes=("RareZeroDay",),
            k_shots=(1, 5),
            adaptation_pool_ratio=0.3,
            strict=True,
        )
    assert exc_info.value.error_code == "INSUFFICIENT_K_SHOT_SUPPORT"

    non_strict = validate_k_shot_support_distribution(
        dist,
        withheld_classes=("RareZeroDay",),
        k_shots=(1, 5),
        adaptation_pool_ratio=0.3,
        strict=False,
    )
    assert non_strict["all_sufficient"] is False
    assert non_strict["withheld_classes"]["RareZeroDay"]["k_shot_sufficient"]["5"] is False

def test_os_resource_measurement_captures_timing_and_peak_rss() -> None:
    mem = get_os_process_memory_mb()
    assert mem["current_rss_mb"] > 0.0
    assert mem["peak_rss_mb"] >= mem["current_rss_mb"]

    val, telemetry = measure_stage("alloc_check", lambda: sum(range(10_000)))
    assert val == 49_995_000
    assert telemetry.stage_name == "alloc_check"
    assert telemetry.duration_sec >= 0.0
    assert telemetry.os_peak_rss_mb > 0.0
    assert telemetry.tracemalloc_peak_mb >= 0.0

def test_single_and_cross_dataset_synthetic_benchmark_determinism_and_leakage(
    tmp_path: Path,
) -> None:
    src_csv = _write_synthetic_canonical_csv(
        tmp_path / "src_synthetic.csv",
        [("BENIGN", 20, 0), ("DoS", 20, 100), ("PortScan", 18, 200)],
    )
    tgt_csv = _write_synthetic_canonical_csv(
        tmp_path / "tgt_synthetic.csv",
        [("BENIGN", 12, 1000), ("DoS", 12, 1100), ("NovelWorms", 12, 1200)],
    )

    exp_dir = tmp_path / "experiments"
    ckpt_dir = tmp_path / "checkpoints"

    def _run_once(tag: str) -> dict:
        cfg = BaselineTrainingConfig(
            csv_path=src_csv,
            dataset_profile="canonical_csv",
            label_column="label",
            experiment_name="m46_smoke",
            experiment_id="exp_m46_smoke",
            normal_labels=("BENIGN",),
            withheld_classes=("PortScan",),
            zero_day_protocol="strict_unseen",
            max_window_flows=20_000,
            min_window_flows=10,
            target_min_window_flows=10,
            min_distinct_classes=2,
            required_classes=("BENIGN", "DoS"),
            seed=42,
            split_seed=42,
            episode_seeds=(42, 43),
            epochs=2,
            max_negatives=64,
            k_shots=(1, 3),
            experiments_dir=exp_dir,
            checkpoints_dir=ckpt_dir,
            overwrite=True,
        )
        single = run_single_dataset_benchmark(
            training_config=cfg,
            benchmark_tier="synthetic_smoke",
            work_dir=tmp_path / f"work_{tag}",
            strict_k_shot_validation=True,
        )
        out_path = tmp_path / f"report_{tag}.json"
        write_benchmark_report({"result": single}, out_path)
        return json.loads(out_path.read_text(encoding="utf-8"))

    run_a = _run_once("a")
    run_b = _run_once("b")

    res_a = run_a["result"]
    assert res_a["benchmark_tier"] == "synthetic_smoke"
    assert res_a["is_synthetic"] is True
    assert res_a["split_validation"]["disjoint_verified"] is True
    assert res_a["k_shot_support_validation"]["all_sufficient"] is True
    assert res_a["runtime_telemetry"]["max_os_peak_rss_mb"] > 0.0
    assert res_a["stage_a"]["unknown_detection"]["zero_day_recall"] is not None
    assert _strip_runtime_telemetry(run_a) == _strip_runtime_telemetry(run_b)

    cross = run_cross_dataset_benchmark(
        source_experiment_id="exp_m46_smoke",
        target_csv_path=tgt_csv,
        target_profile="canonical_csv",
        target_normal_labels=("BENIGN",),
        work_dir=tmp_path / "cross_work",
        benchmark_tier="synthetic_smoke",
        experiments_dir=exp_dir,
        checkpoints_dir=ckpt_dir,
        k_shots=(2,),
        seeds=(42,),
    )
    assert cross["is_synthetic"] is True
    assert cross["paired_query_integrity_verified"] is True
    assert len(cross["paired_comparisons"]) == 1
    paired = cross["paired_comparisons"][0]
    assert paired["zero_shot"]["target_query_flow_ids"] == paired["few_shot"]["target_query_flow_ids"]
    assert set(paired["few_shot"]["target_support_flow_ids"]).isdisjoint(
        set(paired["few_shot"]["target_query_flow_ids"])
    )
