"""Reproducible M4.6 benchmark runner for AEGISNET (single-dataset, cross-dataset, and smoke)."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes
import json
import os
import sys
import time
import tracemalloc
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi import status

from app.core.exceptions import AppException
from app.ml.baseline_artifacts import load_baseline_artifacts
from app.ml.baseline_pipeline import (
    BaselineTrainingConfig,
    BaselineTrainingResult,
    run_baseline_training,
)
from app.ml.dataset_profiles import (
    DatasetProfileName,
    GraphWindowConfig,
    get_dataset_profile,
    select_representative_graph_window,
)
from app.ml.embedding_extractor import extract_partition_embeddings
from app.ml.evaluator import (
    CrossDatasetPairedComparisonResult,
    _to_json_safe,
    evaluate_cross_dataset_comparison,
)
from app.ml.experiment_registry import collect_environment_versions
from app.ml.few_shot_episodes import NormalLabelConfig, normalize_label
from app.ml.graph_dataset import (
    load_edge_labels,
    load_graph_artifacts,
)
from app.ml.splits import ZeroDayProtocol
from app.services.graph_builder import build_graph_from_canonical_dir
from app.services.preprocessing_service import canonicalize_local_csv

T = TypeVar("T")
BenchmarkTier = Literal["synthetic_smoke", "real_dataset"]


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_os_process_memory_mb() -> dict[str, float]:
    """Read current and peak process RSS directly from the OS without extra dependencies."""
    if os.name == "nt":
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        k32_get_mem = kernel32.K32GetProcessMemoryInfo
        k32_get_mem.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            ctypes.wintypes.DWORD,
        ]
        k32_get_mem.restype = ctypes.wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if k32_get_mem(handle, ctypes.byref(counters), counters.cb):
            return {
                "current_rss_mb": round(counters.WorkingSetSize / (1024 * 1024), 3),
                "peak_rss_mb": round(counters.PeakWorkingSetSize / (1024 * 1024), 3),
            }
    else:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        # Linux reports ru_maxrss in KiB; macOS reports bytes.
        divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
        peak_mb = round(float(usage.ru_maxrss) / divisor, 3)
        return {"current_rss_mb": peak_mb, "peak_rss_mb": peak_mb}

    return {"current_rss_mb": 0.0, "peak_rss_mb": 0.0}


@dataclass(frozen=True)
class StageResourceMetrics:
    """Wall-clock timing, OS-level RSS, and supplemental tracemalloc telemetry for one stage."""

    stage_name: str
    duration_sec: float
    rss_before_mb: float
    rss_after_mb: float
    os_peak_rss_mb: float
    tracemalloc_peak_mb: float


def measure_stage(stage_name: str, fn: Callable[[], T]) -> tuple[T, StageResourceMetrics]:
    """Execute *fn* while recording wall-clock runtime, OS RSS, and tracemalloc peak."""
    before = get_os_process_memory_mb()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()

    t0 = time.perf_counter()
    try:
        result = fn()
    finally:
        duration_sec = round(time.perf_counter() - t0, 6)
        _, tm_peak = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

    after = get_os_process_memory_mb()
    metrics = StageResourceMetrics(
        stage_name=stage_name,
        duration_sec=duration_sec,
        rss_before_mb=before["current_rss_mb"],
        rss_after_mb=after["current_rss_mb"],
        os_peak_rss_mb=max(before["peak_rss_mb"], after["peak_rss_mb"]),
        tracemalloc_peak_mb=round(tm_peak / (1024 * 1024), 3),
    )
    return result, metrics


def validate_dataset_compatibility(
    csv_path: Path,
    *,
    dataset_profile: DatasetProfileName,
    encoding: str | None = None,
) -> dict[str, Any]:
    """Verify raw CSV existence and profile compatibility before running any benchmark."""
    resolved = csv_path.resolve()
    if not resolved.exists() or not resolved.is_file():
        raise AppException(
            message=f"Dataset CSV file not found: {resolved}",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="DATASET_FILE_NOT_FOUND",
        )
    if resolved.stat().st_size == 0:
        raise AppException(
            message=f"Dataset CSV file is empty: {resolved}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INCOMPATIBLE_DATASET_SCHEMA",
        )

    profile = get_dataset_profile(dataset_profile)
    used_encoding = encoding or profile.encoding
    if profile.source_format != "csv":
        raise AppException(
            message=f"Benchmark runner requires a CSV dataset profile, got '{dataset_profile}'.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INCOMPATIBLE_DATASET_SCHEMA",
        )

    try:
        if profile.has_header:
            header_df = pd.read_csv(resolved, nrows=0, encoding=used_encoding)
        else:
            header_df = pd.read_csv(resolved, nrows=1, header=None, encoding=used_encoding)
    except UnicodeDecodeError:
        if profile.fallback_encodings:
            used_encoding = profile.fallback_encodings[0]
            if profile.has_header:
                header_df = pd.read_csv(resolved, nrows=0, encoding=used_encoding)
            else:
                header_df = pd.read_csv(resolved, nrows=1, header=None, encoding=used_encoding)
        else:
            raise
    except Exception as exc:
        raise AppException(
            message=f"Failed to read dataset CSV header '{resolved.name}': {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INCOMPATIBLE_DATASET_SCHEMA",
        ) from exc

    if dataset_profile == "cic_ids2017_traffic_labelling":
        cols = {str(c).strip() for c in header_df.columns}
        required_cic = {"Source IP", "Destination IP", "Timestamp", "Label"}
        missing = sorted(required_cic - cols)
        if missing:
            raise AppException(
                message=(
                    f"CSV '{resolved.name}' is incompatible with 'cic_ids2017_traffic_labelling' "
                    f"(missing columns: {missing}). Note: CIC-IDS2017 MachineLearningCVE CSVs omit IP/timestamp columns."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INCOMPATIBLE_DATASET_SCHEMA",
            )
    elif dataset_profile == "unsw_nb15_raw":
        col_count = int(header_df.shape[1])
        expected_count = len(profile.explicit_headers or ())
        if col_count != expected_count:
            raise AppException(
                message=(
                    f"CSV '{resolved.name}' has {col_count} columns; 'unsw_nb15_raw' requires "
                    f"{expected_count} headerless columns (UNSW-NB15_1..4.csv, not pre-split training/testing CSVs)."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INCOMPATIBLE_DATASET_SCHEMA",
            )
    else:
        cols = {str(c).strip() for c in header_df.columns}
        if not {"src_ip", "dst_ip"}.issubset(cols):
            raise AppException(
                message=f"CSV '{resolved.name}' is missing required canonical IP columns ('src_ip', 'dst_ip').",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INCOMPATIBLE_DATASET_SCHEMA",
            )

    return {
        "csv_path": str(resolved),
        "file_size_bytes": int(resolved.stat().st_size),
        "dataset_profile": dataset_profile,
        "encoding_checked": used_encoding,
        "label_column": profile.label_column,
        "binary_label_column": profile.binary_label_column,
        "empty_benign_attack_cat_to_normal": profile.empty_benign_attack_cat_to_normal,
        "duration_unit": profile.duration_unit,
        "iat_unit": profile.iat_unit,
    }


def validate_k_shot_support_distribution(
    label_distribution: dict[str, int],
    *,
    withheld_classes: Sequence[str],
    k_shots: Sequence[int],
    adaptation_pool_ratio: float,
    strict: bool = True,
) -> dict[str, Any]:
    """Validate whether withheld classes have enough adaptation-pool samples for each K-shot."""
    norm_counts = {normalize_label(k): int(v) for k, v in label_distribution.items()}
    norm_names = {normalize_label(k): k for k in label_distribution}
    max_k = max(k_shots) if k_shots else 1

    per_withheld: dict[str, dict[str, Any]] = {}
    insufficient_reasons: list[str] = []

    for w_cls in withheld_classes:
        w_norm = normalize_label(w_cls)
        total_in_window = norm_counts.get(w_norm, 0)
        resolved_name = norm_names.get(w_norm, w_cls)
        est_pool = round(total_in_window * adaptation_pool_ratio) if total_in_window >= 3 else 0

        k_checks = {
            str(k): (est_pool >= k)
            for k in k_shots
        }
        if total_in_window == 0:
            insufficient_reasons.append(
                f"Withheld class '{w_cls}' has 0 samples in the selected window."
            )
        elif est_pool < max_k:
            insufficient_reasons.append(
                f"Withheld class '{resolved_name}' has {total_in_window} window samples "
                f"(estimated adaptation_pool={est_pool} < required max k_shot={max_k})."
            )

        per_withheld[resolved_name] = {
            "window_count": total_in_window,
            "estimated_adaptation_pool": est_pool,
            "k_shot_sufficient": k_checks,
        }

    report = {
        "k_shots_requested": [int(k) for k in k_shots],
        "adaptation_pool_ratio": float(adaptation_pool_ratio),
        "withheld_classes": per_withheld,
        "all_sufficient": len(insufficient_reasons) == 0,
        "insufficient_reasons": insufficient_reasons,
    }
    if strict and insufficient_reasons:
        raise AppException(
            message="; ".join(insufficient_reasons),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INSUFFICIENT_K_SHOT_SUPPORT",
            details=report,
        )
    return report


def validate_single_dataset_splits(result: BaselineTrainingResult) -> dict[str, Any]:
    """Verify leakage-free partition invariants from a completed BaselineTrainingResult."""
    counts = result.split_counts
    required_keys = (
        "window_edges",
        "pretrain_edges",
        "train_edges",
        "val_edges",
        "known_test_edges",
        "zero_day_eval_edges",
        "novel_adaptation_pool_edges",
        "novel_query_edges",
        "known_support_edges",
    )
    missing = [k for k in required_keys if k not in counts]
    if missing:
        raise AppException(
            message=f"BaselineTrainingResult is missing split counts: {missing}",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="INVALID_SPLIT_PROVENANCE",
        )

    raw_support_ids = result.loaded_bundle.manifest.split_provenance.get("support_flow_ids")
    if not isinstance(raw_support_ids, list) or not raw_support_ids:
        raise AppException(
            message="Baseline manifest split_provenance is missing support_flow_ids.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="INVALID_SPLIT_PROVENANCE",
        )
    support_ids = [int(fid) for fid in raw_support_ids]
    if len(support_ids) != len(set(support_ids)):
        raise AppException(
            message="Duplicate flow_ids found in baseline support_flow_ids.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="SPLIT_LEAKAGE_DETECTED",
        )

    if result.stage_a_result is not None:
        stage_a_eval_fids = {int(p.flow_id) for p in result.stage_a_result.predictions.predictions}
        overlap = set(support_ids) & stage_a_eval_fids
        if overlap:
            raise AppException(
                message=f"Support/Stage-A query flow_id leakage detected: {sorted(overlap)[:5]}",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="SPLIT_LEAKAGE_DETECTED",
            )

    return {
        "disjoint_verified": True,
        "split_counts": dict(counts),
        "support_flow_count": len(support_ids),
    }


def _preflight_window_distribution(
    csv_path: Path,
    *,
    config: BaselineTrainingConfig,
    scratch_dir: Path,
) -> dict[str, Any]:
    """Inspect bounded chronological window label distribution before training."""
    canon_dir = scratch_dir / "preflight_canonical"
    graph_dir = scratch_dir / "preflight_graph"
    canonicalize_local_csv(
        csv_path=csv_path,
        output_dir=canon_dir,
        dataset_profile=config.dataset_profile,
        encoding=config.encoding,
        column_mapping=config.column_mapping,
        label_column=config.label_column,
        deduplicate=config.deduplicate,
        track_duplicates=config.track_duplicates,
        csv_chunk_size=config.csv_chunk_size,
        overwrite=True,
    )
    build_graph_from_canonical_dir(
        canonical_dir=canon_dir,
        graph_dir=graph_dir,
        overwrite=True,
    )
    artifacts = load_graph_artifacts(graph_dir)
    edge_labels = load_edge_labels(
        canon_dir / "labels.parquet",
        artifacts.edge_traceability,
        label_column=config.label_column,
    )
    win_cfg = GraphWindowConfig(
        max_flows=config.max_window_flows,
        min_flows=config.min_window_flows,
        target_min_flows=config.target_min_window_flows,
        min_distinct_classes=config.min_distinct_classes,
        min_samples_per_class=config.min_samples_per_class,
        required_classes=config.required_classes,
        withheld_classes=config.withheld_classes,
        strict_coverage=config.strict_window_coverage,
    )
    window_res = select_representative_graph_window(
        artifacts,
        config=win_cfg,
        edge_labels=edge_labels,
    )
    return {
        "total_candidate_flows": int(window_res.summary.total_candidate_flows),
        "valid_timestamp_flows": int(window_res.summary.valid_timestamp_flows),
        "selected_flows": int(window_res.summary.selected_flows),
        "label_distribution": dict(window_res.summary.label_distribution),
        "coverage_achieved": bool(window_res.summary.coverage_achieved),
        "warnings": list(window_res.summary.warnings),
    }


def run_single_dataset_benchmark(
    *,
    training_config: BaselineTrainingConfig,
    benchmark_tier: BenchmarkTier,
    work_dir: Path,
    strict_k_shot_validation: bool = True,
) -> dict[str, Any]:
    """Execute preflight validation, M4.1.2 baseline training/eval, and resource capture."""
    if benchmark_tier not in ("synthetic_smoke", "real_dataset"):
        raise ValueError(f"Unsupported benchmark_tier: {benchmark_tier!r}")

    stage_timings: list[StageResourceMetrics] = []

    compat, m_compat = measure_stage(
        "schema_compatibility_check",
        lambda: validate_dataset_compatibility(
            training_config.csv_path,
            dataset_profile=training_config.dataset_profile,
            encoding=training_config.encoding,
        ),
    )
    stage_timings.append(m_compat)

    preflight_dir = work_dir / f"preflight_{training_config.experiment_id or 'run'}"
    preflight, m_preflight = measure_stage(
        "preflight_window_and_class_audit",
        lambda: _preflight_window_distribution(
            training_config.csv_path,
            config=training_config,
            scratch_dir=preflight_dir,
        ),
    )
    stage_timings.append(m_preflight)

    k_shot_report = validate_k_shot_support_distribution(
        preflight["label_distribution"],
        withheld_classes=training_config.withheld_classes,
        k_shots=training_config.k_shots,
        adaptation_pool_ratio=training_config.adaptation_pool_ratio,
        strict=strict_k_shot_validation,
    )

    train_res, m_train = measure_stage(
        "baseline_training_and_evaluation",
        lambda: run_baseline_training(training_config),
    )
    stage_timings.append(m_train)

    split_validation = validate_single_dataset_splits(train_res)

    return {
        "benchmark_tier": benchmark_tier,
        "is_synthetic": benchmark_tier == "synthetic_smoke",
        "dataset_compatibility": compat,
        "preflight_window_audit": preflight,
        "k_shot_support_validation": k_shot_report,
        "split_validation": split_validation,
        "experiment_id": train_res.experiment_id,
        "selected_checkpoint": train_res.selected_checkpoint_filename,
        "selected_checkpoint_reason": train_res.selected_checkpoint_reason,
        "window_summary": _to_json_safe(train_res.window_summary),
        "calibration": _to_json_safe(train_res.calibration),
        "stage_a": _to_json_safe(train_res.stage_a_result)
        if train_res.stage_a_result is not None
        else None,
        "stage_b": _to_json_safe(train_res.stage_b_summary)
        if train_res.stage_b_summary is not None
        else None,
        "skipped_stages": dict(train_res.skipped_stages),
        "runtime_telemetry": {
            "stages": [asdict(s) for s in stage_timings],
            "total_duration_sec": round(sum(s.duration_sec for s in stage_timings), 6),
            "max_os_peak_rss_mb": max(s.os_peak_rss_mb for s in stage_timings),
        },
    }


def run_cross_dataset_benchmark(
    *,
    source_experiment_id: str,
    target_csv_path: Path,
    target_profile: DatasetProfileName,
    target_normal_labels: tuple[str, ...],
    work_dir: Path,
    benchmark_tier: BenchmarkTier,
    experiments_dir: Path | None = None,
    checkpoints_dir: Path | None = None,
    k_shots: tuple[int, ...] = (5,),
    seeds: tuple[int, ...] = (42, 43, 44),
    max_window_flows: int = 20_000,
    min_window_flows: int = 10,
    target_min_window_flows: int = 10,
    target_support_ratio: float = 0.3,
    target_dataset_id: int = 2,
    source_dataset_id: int = 1,
) -> dict[str, Any]:
    """Evaluate paired zero-shot and few-shot transfer from a trained source bundle to a target CSV."""
    stage_timings: list[StageResourceMetrics] = []

    compat, m_compat = measure_stage(
        "target_schema_compatibility_check",
        lambda: validate_dataset_compatibility(
            target_csv_path,
            dataset_profile=target_profile,
        ),
    )
    stage_timings.append(m_compat)

    bundle, m_bundle = measure_stage(
        "load_source_baseline_bundle",
        lambda: load_baseline_artifacts(
            experiment_id=source_experiment_id,
            experiments_dir=experiments_dir,
            checkpoints_dir=checkpoints_dir,
        ),
    )
    stage_timings.append(m_bundle)

    target_canon_dir = work_dir / "target_canonical"
    target_graph_dir = work_dir / "target_graph"

    def _prepare_target_graph() -> tuple[dict[str, Any], Any, Any]:
        canonicalize_local_csv(
            csv_path=target_csv_path,
            output_dir=target_canon_dir,
            dataset_profile=target_profile,
            overwrite=True,
        )
        build_graph_from_canonical_dir(
            canonical_dir=target_canon_dir,
            graph_dir=target_graph_dir,
            overwrite=True,
        )
        tgt_artifacts = load_graph_artifacts(target_graph_dir)
        tgt_labels = load_edge_labels(
            target_canon_dir / "labels.parquet",
            tgt_artifacts.edge_traceability,
        )
        win_res = select_representative_graph_window(
            tgt_artifacts,
            config=GraphWindowConfig(
                max_flows=max_window_flows,
                min_flows=min_window_flows,
                target_min_flows=target_min_window_flows,
                min_distinct_classes=1,
                min_samples_per_class=1,
            ),
            edge_labels=tgt_labels,
        )
        return (
            {
                "selected_flows": int(win_res.summary.selected_flows),
                "label_distribution": dict(win_res.summary.label_distribution),
            },
            win_res.window_view,
            tgt_labels,
        )

    (target_prep_info, tgt_window_view, tgt_labels), m_prep = measure_stage(
        "prepare_target_graph", _prepare_target_graph
    )
    stage_timings.append(m_prep)

    def _extract_target_embeddings() -> Any:
        # Strict contract: transform target features using SOURCE preprocessor only.
        return extract_partition_embeddings(
            partition_view=tgt_window_view,
            preprocessor=bundle.preprocessor,
            encoder=bundle.encoder,
        )

    tgt_emb, m_embed = measure_stage(
        "extract_target_embeddings",
        _extract_target_embeddings,
    )
    src_known_bank = bundle.prototype_bank
    stage_timings.append(m_embed)

    comparisons: list[dict[str, Any]] = []
    normal_cfg = NormalLabelConfig(normal_labels=target_normal_labels)

    def _run_paired_evals() -> None:
        for k_shot in k_shots:
            for seed in seeds:
                paired: CrossDatasetPairedComparisonResult = evaluate_cross_dataset_comparison(
                    source_dataset_id=source_dataset_id,
                    target_dataset_id=target_dataset_id,
                    source_known_bank=src_known_bank,
                    source_threshold=float(bundle.threshold_calibration.threshold),
                    target_embeddings=tgt_emb,
                    target_labels=tgt_labels,
                    normal_label_config=normal_cfg,
                    k_shot=int(k_shot),
                    seed=int(seed),
                    target_support_ratio=target_support_ratio,
                )
                if paired.zero_shot.target_query_flow_ids != paired.few_shot.target_query_flow_ids:
                    raise AppException(
                        message="Cross-dataset zero-shot and few-shot query IDs do not match.",
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        error_code="CROSS_DATASET_QUERY_MISMATCH",
                    )
                if not set(paired.few_shot.target_support_flow_ids).isdisjoint(
                    set(paired.few_shot.target_query_flow_ids)
                ):
                    raise AppException(
                        message="Cross-dataset target support overlaps target query flow_ids.",
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        error_code="SPLIT_LEAKAGE_DETECTED",
                    )
                comparisons.append(_to_json_safe(paired))

    _, m_eval = measure_stage("evaluate_cross_dataset_paired", _run_paired_evals)
    stage_timings.append(m_eval)

    return {
        "benchmark_tier": benchmark_tier,
        "is_synthetic": benchmark_tier == "synthetic_smoke",
        "source_experiment_id": source_experiment_id,
        "target_compatibility": compat,
        "target_preparation": target_prep_info,
        "paired_comparisons": comparisons,
        "paired_query_integrity_verified": True,
        "runtime_telemetry": {
            "stages": [asdict(s) for s in stage_timings],
            "total_duration_sec": round(sum(s.duration_sec for s in stage_timings), 6),
            "max_os_peak_rss_mb": max(s.os_peak_rss_mb for s in stage_timings),
        },
    }


def write_benchmark_report(
    report: dict[str, Any],
    output_path: Path,
) -> Path:
    """Atomically write reproducible sorted-key JSON benchmark output."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.{uuid.uuid4().hex}.tmp")
    payload = _to_json_safe(report)
    try:
        tmp_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return output_path


def _parse_csv_list(raw: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _parse_int_list(raw: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in raw.split(",") if item.strip())


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AEGISNET M4.6 deterministic benchmark runner."
    )
    parser.add_argument(
        "--mode",
        choices=("single", "cross-dataset"),
        required=True,
        help="Benchmark execution mode.",
    )
    parser.add_argument("--csv-path", type=Path, help="Source CSV path (for single mode).")
    parser.add_argument(
        "--dataset-profile",
        default="cic_ids2017_traffic_labelling",
        choices=("canonical_csv", "cic_ids2017_traffic_labelling", "unsw_nb15_raw"),
    )
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--experiment-name", default="m46_benchmark")
    parser.add_argument("--normal-labels", default="BENIGN")
    parser.add_argument("--withheld-classes", default="")
    parser.add_argument(
        "--protocol",
        default="strict_unseen",
        choices=("strict_unseen", "unlabeled_exposure"),
    )
    parser.add_argument("--max-window-flows", type=int, default=20_000)
    parser.add_argument("--min-window-flows", type=int, default=10)
    parser.add_argument("--target-min-window-flows", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k-shots", default="1,5")
    parser.add_argument("--episode-seeds", default="42,43,44")
    parser.add_argument("--allow-insufficient-k-shot", action="store_true")
    parser.add_argument("--is-synthetic", action="store_true")
    parser.add_argument("--source-experiment-id", default=None)
    parser.add_argument("--target-csv-path", type=Path, default=None)
    parser.add_argument(
        "--target-profile",
        default="unsw_nb15_raw",
        choices=("canonical_csv", "cic_ids2017_traffic_labelling", "unsw_nb15_raw"),
    )
    parser.add_argument("--target-normal-labels", default="BENIGN")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--experiments-dir", type=Path, default=None)
    parser.add_argument("--checkpoints-dir", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    tier: BenchmarkTier = "synthetic_smoke" if args.is_synthetic else "real_dataset"
    protocol: ZeroDayProtocol = args.protocol

    if args.mode == "single":
        if args.csv_path is None:
            parser.error("--csv-path is required for --mode single")
        cfg = BaselineTrainingConfig(
            csv_path=args.csv_path,
            dataset_profile=args.dataset_profile,
            experiment_name=args.experiment_name,
            experiment_id=args.experiment_id,
            normal_labels=_parse_csv_list(args.normal_labels) or ("BENIGN",),
            withheld_classes=_parse_csv_list(args.withheld_classes),
            zero_day_protocol=protocol,
            max_window_flows=args.max_window_flows,
            min_window_flows=args.min_window_flows,
            target_min_window_flows=args.target_min_window_flows,
            epochs=args.epochs,
            seed=args.seed,
            split_seed=args.seed,
            episode_seeds=_parse_int_list(args.episode_seeds),
            k_shots=_parse_int_list(args.k_shots),
            experiments_dir=args.experiments_dir,
            checkpoints_dir=args.checkpoints_dir,
            overwrite=True,
        )
        result = run_single_dataset_benchmark(
            training_config=cfg,
            benchmark_tier=tier,
            work_dir=args.work_dir,
            strict_k_shot_validation=not args.allow_insufficient_k_shot,
        )
    else:
        if not args.source_experiment_id or args.target_csv_path is None:
            parser.error(
                "--source-experiment-id and --target-csv-path are required for --mode cross-dataset"
            )
        result = run_cross_dataset_benchmark(
            source_experiment_id=args.source_experiment_id,
            target_csv_path=args.target_csv_path,
            target_profile=args.target_profile,
            target_normal_labels=_parse_csv_list(args.target_normal_labels) or ("BENIGN",),
            work_dir=args.work_dir,
            benchmark_tier=tier,
            experiments_dir=args.experiments_dir,
            checkpoints_dir=args.checkpoints_dir,
            k_shots=_parse_int_list(args.k_shots),
            seeds=_parse_int_list(args.episode_seeds),
            max_window_flows=args.max_window_flows,
            min_window_flows=args.min_window_flows,
            target_min_window_flows=args.target_min_window_flows,
        )

    payload = {
        "schema_version": "1.0.0",
        "mode": args.mode,
        "environment": collect_environment_versions(),
        "result": result,
    }
    write_benchmark_report(payload, args.output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
