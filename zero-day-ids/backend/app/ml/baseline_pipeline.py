
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import threading
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import status
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.ml.augmentations import AugmentationConfig
from app.ml.baseline_artifacts import (
    BaselineArtifactStore,
    LoadedBaselineArtifacts,
    ThresholdCalibrationArtifact,
    load_baseline_artifacts,
)
from app.ml.checkpoint_manager import (
    DEFAULT_CHECKPOINTS_DIR,
    CheckpointCompatibilitySpec,
    CheckpointManager,
)
from app.ml.contrastive_loss import MIN_TEMPERATURE
from app.ml.dataset_profiles import (
    DatasetProfileName,
    GraphWindowConfig,
    GraphWindowSelectionResult,
    build_window_selection_metadata,
    get_dataset_profile,
    list_dataset_profiles,
    select_representative_graph_window,
)
from app.ml.embedding_extractor import (
    ExtractedEmbeddings,
    extract_partition_embeddings,
    load_frozen_encoder,
)
from app.ml.evaluator import (
    EvaluationConfig,
    RepeatedEpisodeSummary,
    StageAEvaluationResult,
    _lookup_labels_for_flow_ids,
    _slice_extracted_embeddings,
    evaluate_stage_a_discovery,
    record_evaluation_to_registry,
    run_repeated_stage_b_episodes,
)
from app.ml.experiment_registry import (
    DEFAULT_EXPERIMENTS_DIR,
    ExperimentConfig,
    ExperimentRegistry,
    FeatureSchemaMetadata,
    _validate_experiment_id,
    collect_environment_versions,
    generate_experiment_id,
    set_global_seed,
)
from app.ml.few_shot_episodes import NormalLabelConfig, resolve_normal_labels
from app.ml.graph_dataset import (
    ScalerType,
    build_partition_graph_view,
    fit_graph_preprocessor,
    load_edge_labels,
    load_graph_artifacts,
    transform_graph_features,
)
from app.ml.graph_transformer import GraphTransformerConfig
from app.ml.model_version_store import compute_file_sha256
from app.ml.prototype_classifier import PrototypeBank, build_known_prototype_bank
from app.ml.pyg_adapter import prepare_pyg_bundle
from app.ml.splits import (
    ZeroDayProtocol,
    build_two_stage_protocol_graph_views,
    generate_two_stage_zero_day_splits,
)
from app.ml.ssl_trainer import (
    SelfSupervisedTrainer,
    SSLTrainingConfig,
    SSLTrainingResult,
)
from app.ml.zero_day_detector import (
    ThresholdCalibrationResult,
    calibrate_rejection_threshold,
)
from app.services.graph_builder import build_graph_from_canonical_dir
from app.services.preprocessing_service import canonicalize_local_csv

logger = get_logger(__name__)

class BaselineTrainingConfig(BaseModel):

    model_config = ConfigDict(extra="forbid")

    csv_path: Path
    dataset_profile: DatasetProfileName = "cic_ids2017_traffic_labelling"
    experiment_name: str = Field(default="aegisnet_baseline", min_length=1, max_length=80)
    experiment_id: str | None = None
    encoding: str | None = None
    column_mapping: dict[str, str] | None = None
    label_column: str | None = None
    deduplicate: bool = False
    track_duplicates: bool = False
    csv_chunk_size: int = Field(default=50_000, ge=1)

    normal_labels: tuple[str, ...] = Field(default=("BENIGN",), min_length=1)
    withheld_classes: tuple[str, ...] = Field(default=())
    zero_day_protocol: ZeroDayProtocol = "strict_unseen"

    max_window_flows: int = Field(default=20_000, ge=1)
    min_window_flows: int = Field(default=10, ge=1)
    target_min_window_flows: int = Field(default=15_000, ge=1)
    min_distinct_classes: int = Field(default=2, ge=1)
    min_samples_per_class: int = Field(default=1, ge=1)
    required_classes: tuple[str, ...] = Field(default=())
    strict_window_coverage: bool = False
    min_expected_window_span_sec: float = Field(default=60.0, ge=0.0)
    burst_dominance_threshold: float = Field(default=0.80, gt=0.0, le=1.0)

    train_ratio: float = Field(default=0.6, gt=0.0, lt=1.0)
    val_ratio: float = Field(default=0.2, gt=0.0, lt=1.0)
    test_ratio: float = Field(default=0.2, gt=0.0, lt=1.0)
    stage_a_eval_ratio: float = Field(default=0.4, ge=0.0, le=1.0)
    adaptation_pool_ratio: float = Field(default=0.3, ge=0.0, le=1.0)
    stage_b_query_ratio: float = Field(default=0.3, ge=0.0, le=1.0)
    support_per_class: int = Field(default=5, ge=1)
    min_k_shot: int = Field(default=1, ge=1)
    scaler_type: ScalerType = "standard"

    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    split_seed: int = Field(default=42, ge=0, le=2**31 - 1)
    episode_seeds: tuple[int, ...] = Field(default=(42, 43, 44), min_length=1)
    local_registry_dataset_id: int = Field(default=1, ge=1)
    local_registry_graph_id: int = Field(default=1, ge=1)

    hidden_dim: int = Field(default=64, ge=4)
    edge_hidden_dim: int = Field(default=64, ge=4)
    embedding_dim: int = Field(default=64, ge=4)
    proj_dim: int = Field(default=64, ge=4)
    num_layers: int = Field(default=2, ge=1)
    heads: int = Field(default=4, ge=1)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    attn_dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    beta: bool = True

    epochs: int = Field(default=10, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    grad_clip_norm: float = Field(default=1.0, gt=0.0)
    temperature: float = Field(default=0.2, ge=MIN_TEMPERATURE)
    use_scheduler: bool = True
    early_stopping_patience: int = Field(default=5, ge=1)
    early_stopping_min_delta: float = Field(default=1e-4, ge=0.0)
    max_negatives: int = Field(default=128, ge=1)
    augmentation: AugmentationConfig = Field(default_factory=AugmentationConfig)

    target_false_rejection_rate: float = Field(default=0.05, ge=0.0, lt=1.0)
    k_shots: tuple[int, ...] = Field(default=(1, 5), min_length=1)
    require_best_checkpoint: bool = False
    experiments_dir: Path | None = None
    checkpoints_dir: Path | None = None
    overwrite: bool = False

    @model_validator(mode="after")
    def _validate_pipeline_config(self) -> BaselineTrainingConfig:
        if self.experiment_id is not None:
            _validate_experiment_id(self.experiment_id)
        if not math.isclose(
            self.train_ratio + self.val_ratio + self.test_ratio, 1.0, rel_tol=0.0, abs_tol=1e-6
        ):
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")
        if not math.isclose(
            self.stage_a_eval_ratio + self.adaptation_pool_ratio + self.stage_b_query_ratio,
            1.0,
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            raise ValueError(
                "stage_a_eval_ratio + adaptation_pool_ratio + stage_b_query_ratio must equal 1.0."
            )
        if self.min_window_flows > self.max_window_flows:
            raise ValueError("min_window_flows cannot exceed max_window_flows.")
        if self.hidden_dim % self.heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by heads ({self.heads})."
            )
        clean_withheld = {w.strip() for w in self.withheld_classes if w.strip()}
        clean_required = {r.strip() for r in self.required_classes if r.strip()}
        if clean_withheld & clean_required:
            raise ValueError(
                f"withheld_classes cannot overlap required_classes: {sorted(clean_withheld & clean_required)}"
            )
        clean_normal = {n.strip().casefold() for n in self.normal_labels if n.strip()}
        norm_overlap = {w for w in clean_withheld if w.casefold() in clean_normal}
        if norm_overlap:
            raise ValueError(
                f"withheld_classes cannot contain configured normal_labels: {sorted(norm_overlap)}"
            )
        return self

@dataclass(frozen=True)
class BaselineTrainingResult:

    experiment_id: str
    experiment_dir: Path
    artifacts_dir: Path
    checkpoints_dir: Path
    selected_checkpoint_filename: str
    selected_checkpoint_reason: str
    ssl_result: SSLTrainingResult
    window_summary: dict[str, Any]
    split_counts: dict[str, int]
    calibration: ThresholdCalibrationResult
    stage_a_result: StageAEvaluationResult | None
    stage_b_summary: RepeatedEpisodeSummary | None
    skipped_stages: dict[str, str]
    loaded_bundle: LoadedBaselineArtifacts

def _hash_int_sequence(values: Sequence[int] | np.ndarray) -> str:
    hasher = hashlib.sha256()
    for v in values:
        hasher.update(f"{int(v)},".encode("ascii"))
    return hasher.hexdigest()

def _select_checkpoint_for_frozen_eval(
    *,
    ssl_result: SSLTrainingResult,
    require_best_checkpoint: bool,
) -> tuple[str, str]:
    if ssl_result.best_checkpoint_path is not None and ssl_result.best_checkpoint_path.exists():
        return "best.pt", "BEST_VALIDATION_CONTRASTIVE_LOSS"
    if require_best_checkpoint:
        raise AppException(
            message="No improving validation checkpoint (best.pt) was saved and require_best_checkpoint=True.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="BEST_CHECKPOINT_UNAVAILABLE",
        )
    if ssl_result.last_checkpoint_path is not None and ssl_result.last_checkpoint_path.exists():
        return "last.pt", "FALLBACK_TO_LAST_NO_IMPROVING_VAL_CHECKPOINT"
    raise AppException(
        message="Self-supervised trainer completed without saving any usable checkpoint.",
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code="CHECKPOINT_NOT_FOUND",
    )

def _compute_window_diagnostics(
    window_res: GraphWindowSelectionResult,
    *,
    config: BaselineTrainingConfig,
) -> dict[str, Any]:
    meta = build_window_selection_metadata(window_res)
    summary = window_res.summary
    window_duration_sec = max(0.0, float(summary.window_end_ts - summary.window_start_ts))

    dist = summary.label_distribution
    total_labeled = sum(dist.values())
    dominant_class: str | None = None
    dominant_class_ratio = 0.0
    if total_labeled > 0 and dist:
        dominant_class, dom_count = max(dist.items(), key=lambda kv: (kv[1], kv[0]))
        dominant_class_ratio = float(dom_count / total_labeled)

    warnings = list(meta["warnings"])
    if window_duration_sec < config.min_expected_window_span_sec:
        warnings.append(
            f"Selected chronological window time span ({window_duration_sec:.3f}s) is narrower than "
            f"min_expected_window_span_sec ({config.min_expected_window_span_sec:.3f}s); traffic may reflect a narrow burst."
        )
    if dominant_class is not None and dominant_class_ratio > config.burst_dominance_threshold:
        warnings.append(
            f"Class '{dominant_class}' accounts for {dominant_class_ratio:.1%} of labeled window flows "
            f"(exceeds burst_dominance_threshold={config.burst_dominance_threshold:.0%})."
        )

    meta.update(
        {
            "window_duration_sec": window_duration_sec,
            "dominant_class": dominant_class,
            "dominant_class_ratio": dominant_class_ratio,
            "warnings": warnings,
            "representative_disclaimer": (
                "Single bounded chronological window (max_flows <= configured bound). "
                "Does not represent the entire underlying capture or dataset distribution."
            ),
        }
    )
    return meta

def _json_safe(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        fval = float(obj)
        return None if not math.isfinite(fval) else fval
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _json_safe(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj

def _resolve_known_support_embeddings(
    *,
    window_view: Any,
    split_result: Any,
    train_embeddings: ExtractedEmbeddings,
    preprocessor: Any,
    frozen_encoder: Any,
    ckpt_payload: dict[str, Any],
) -> tuple[ExtractedEmbeddings, str]:
    support_fids = split_result.support_flow_ids.astype(np.int64)
    if len(support_fids) == 0:
        raise AppException(
            message="No known-class support flows were assigned in the two-stage split.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="EMPTY_SUPPORT_SET",
        )

    support_set = set(support_fids.tolist())
    if len(support_set) != len(support_fids):
        raise AppException(
            message="Duplicate flow_id detected in split support_flow_ids.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="SPLIT_INVARIANT_VIOLATION",
        )

    forbidden_overlap = support_set & (
        set(split_result.val_flow_ids.tolist())
        | set(split_result.known_test_flow_ids.tolist())
        | set(split_result.zero_day_eval_flow_ids.tolist())
        | set(split_result.novel_adaptation_pool_flow_ids.tolist())
        | set(split_result.novel_query_flow_ids.tolist())
    )
    if forbidden_overlap:
        raise AppException(
            message="Support provenance violated: support_flow_ids overlap held-out evaluation partitions.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="SPLIT_INVARIANT_VIOLATION",
        )

    train_fid_set = set(train_embeddings.flow_ids.tolist())
    if support_set.issubset(train_fid_set):
        sliced = _slice_extracted_embeddings(train_embeddings, support_fids)
        source_desc = "train_view_slice"
    else:
        support_view = build_partition_graph_view(
            window_view,
            split_result.support_indices,
            view_name="known_support",
        )
        sliced = extract_partition_embeddings(
            partition_view=support_view,
            preprocessor=preprocessor,
            encoder=frozen_encoder,
            device="cpu",
            checkpoint_metadata=ckpt_payload,
        )
        source_desc = "dedicated_support_partition"

    if not np.array_equal(sliced.flow_ids.astype(np.int64), support_fids):
        raise AppException(
            message="Extracted support embeddings flow_ids do not align with split support_flow_ids.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="SUPPORT_PROVENANCE_MISMATCH",
        )
    return sliced, source_desc

_OVERWRITE_TX_DIRNAME = ".overwrite_tx"
_OVERWRITE_TX_SCHEMA_VERSION = "1.0.0"
_SAFE_RUN_TOKEN_RE = re.compile(r"^[A-Za-z0-9]{6,32}$")
_VALID_ROLLBACK_ORIGIN_PHASES = frozenset({"preparing_backup", "promoting", "verifying"})
_ACTIVE_ROOT_LOCKS_GUARD = threading.Lock()
_ACTIVE_ROOT_LOCKS: set[tuple[str, str]] = set()

def _norm_root_key(root: Path) -> str:
    return os.path.normcase(str(root.resolve()))

def _tx_lock_path(root: Path, experiment_id: str) -> Path:
    safe_id = _validate_experiment_id(experiment_id)
    resolved_root = root.resolve()
    lock_dir = (resolved_root / _OVERWRITE_TX_DIRNAME).resolve()
    lock_path = (lock_dir / f"{safe_id}.lock").resolve()
    if lock_dir.parent != resolved_root or lock_path.parent != lock_dir:
        raise AppException(
            message="Experiment lock path escapes approved storage root.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_EXPERIMENT_PATH",
        )
    return lock_path

def _acquire_single_os_lock(lock_path: Path) -> int:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        if os.name == "nt":
            import msvcrt

            if os.fstat(fd).st_size == 0:
                os.write(fd, b"1")
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        raise AppException(
            message=f"Concurrent baseline operation already in progress for '{lock_path.stem}'.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="OVERWRITE_IN_PROGRESS",
        ) from exc
    return fd

def _release_single_os_lock(fd: int) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError as exc:
        logger.warning("Failed to release OS lock fd %s cleanly: %s", fd, exc)
    finally:
        os.close(fd)

@contextmanager
def _experiment_operation_locks(
    experiments_root: Path,
    checkpoints_root: Path,
    experiment_id: str,
) -> Iterator[None]:
    safe_id = _validate_experiment_id(experiment_id)
    unique_targets: dict[str, tuple[Path, Path]] = {}
    for root in (experiments_root.resolve(), checkpoints_root.resolve()):
        norm = _norm_root_key(root)
        if norm not in unique_targets:
            unique_targets[norm] = (root, _tx_lock_path(root, safe_id))
    ordered_targets = sorted(unique_targets.items(), key=lambda item: item[0])

    acquired_inproc: list[tuple[str, str]] = []
    acquired_os: list[int] = []
    try:
        for norm_root, (root_path, lock_path) in ordered_targets:
            lock_key = (norm_root, safe_id)
            with _ACTIVE_ROOT_LOCKS_GUARD:
                if lock_key in _ACTIVE_ROOT_LOCKS:
                    raise AppException(
                        message=(
                            f"Concurrent baseline operation already in progress for '{safe_id}' "
                            f"on storage root '{root_path}'."
                        ),
                        status_code=status.HTTP_409_CONFLICT,
                        error_code="OVERWRITE_IN_PROGRESS",
                    )
                _ACTIVE_ROOT_LOCKS.add(lock_key)
                acquired_inproc.append(lock_key)

            fd = _acquire_single_os_lock(lock_path)
            acquired_os.append(fd)

        yield
    finally:
        for fd in reversed(acquired_os):
            _release_single_os_lock(fd)
        if acquired_inproc:
            with _ACTIVE_ROOT_LOCKS_GUARD:
                for key in reversed(acquired_inproc):
                    _ACTIVE_ROOT_LOCKS.discard(key)

def _tx_journal_path(experiments_root: Path, experiment_id: str) -> Path:
    safe_id = _validate_experiment_id(experiment_id)
    resolved_root = experiments_root.resolve()
    tx_dir = (resolved_root / _OVERWRITE_TX_DIRNAME).resolve()
    tx_path = (tx_dir / f"{safe_id}.json").resolve()
    if tx_dir.parent != resolved_root or tx_path.parent != tx_dir:
        raise AppException(
            message="Overwrite transaction journal path escapes approved experiments root.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_EXPERIMENT_PATH",
        )
    return tx_path

def _write_tx_journal(tx_path: Path, payload: dict[str, Any]) -> None:
    tx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = tx_path.with_name(f".{tx_path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_path, tx_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

def _remove_tx_journal(tx_path: Path) -> None:
    tx_path.unlink(missing_ok=True)

def _validate_run_token(raw_token: Any, *, experiment_id: str) -> str:
    if not isinstance(raw_token, str) or not _SAFE_RUN_TOKEN_RE.match(raw_token):
        raise AppException(
            message=f"Invalid or missing run_token in overwrite transaction journal for '{experiment_id}'.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="CORRUPT_OVERWRITE_TRANSACTION",
        )
    return raw_token

def _resolve_managed_tx_path(
    raw_path: Any,
    *,
    root: Path,
    expected_parent: Path,
    expected_name: str | None = None,
    name_pattern: re.Pattern[str] | None = None,
    forbidden: tuple[Path, ...] = (),
) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise AppException(
            message="Incomplete overwrite transaction journal contains an invalid managed path.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="CORRUPT_OVERWRITE_TRANSACTION",
        )
    resolved_root = root.resolve()
    resolved_parent = expected_parent.resolve()
    candidate = Path(raw_path).resolve()
    if (
        candidate == resolved_root
        or not candidate.is_relative_to(resolved_root)
        or (resolved_parent != resolved_root and not resolved_parent.is_relative_to(resolved_root))
        or candidate.parent != resolved_parent
    ):
        raise AppException(
            message="Transaction path escapes approved root or unexpected parent directory.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="CORRUPT_OVERWRITE_TRANSACTION",
        )
    if expected_name is not None and candidate.name != expected_name:
        raise AppException(
            message=f"Transaction path '{candidate.name}' does not match expected ownership.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="CORRUPT_OVERWRITE_TRANSACTION",
        )
    if name_pattern is not None and not name_pattern.match(candidate.name):
        raise AppException(
            message=f"Transaction path '{candidate.name}' failed strict ownership pattern validation.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="CORRUPT_OVERWRITE_TRANSACTION",
        )
    for bad in forbidden:
        if candidate == bad.resolve():
            raise AppException(
                message="Transaction backup or staging path conflicts with live target directory.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="CORRUPT_OVERWRITE_TRANSACTION",
            )
    return candidate

def _quarantine_name_pattern(side: Literal["exp", "ckpt"], run_token: str) -> re.Pattern[str]:
    return re.compile(rf"^\.quarantine_{side}_{re.escape(run_token)}_[A-Za-z0-9]{{6,32}}$")

def _scan_root_quarantines(root: Path, pattern: re.Pattern[str]) -> list[Path]:
    resolved_root = root.resolve()
    found: list[Path] = []
    if not resolved_root.exists():
        return found
    for entry in sorted(resolved_root.iterdir()):
        if entry.is_symlink():
            continue
        if not entry.is_dir() or not pattern.match(entry.name):
            continue
        resolved_entry = entry.resolve()
        if resolved_entry.parent != resolved_root:
            continue
        found.append(resolved_entry)
    return found

def _discover_tx_quarantine_dirs(
    experiments_root: Path,
    checkpoints_root: Path,
    run_token: str,
) -> tuple[list[Path], list[Path]]:
    exp_pat = _quarantine_name_pattern("exp", run_token)
    ckpt_pat = _quarantine_name_pattern("ckpt", run_token)
    return (
        _scan_root_quarantines(experiments_root, exp_pat),
        _scan_root_quarantines(checkpoints_root, ckpt_pat),
    )

def _displace_live_dir(
    *,
    side: Literal["exp", "ckpt"],
    live_dir: Path,
    stage_dir: Path,
    root: Path,
    run_token: str,
    tx_path: Path,
    tx_payload: dict[str, Any],
    side_quarantines: list[Path],
) -> None:
    if not live_dir.exists():
        return
    if not stage_dir.exists():
        stage_dir.parent.mkdir(parents=True, exist_ok=True)
        live_dir.replace(stage_dir)
        return

    q_path = (root.resolve() / f".quarantine_{side}_{run_token}_{uuid.uuid4().hex[:8]}").resolve()
    q_list = list(tx_payload.get("quarantine_dirs") or [])
    if str(q_path) not in q_list:
        q_list.append(str(q_path))
    tx_payload["quarantine_dirs"] = q_list
    tx_payload["updated_at"] = datetime.now(UTC).isoformat()
    _write_tx_journal(tx_path, tx_payload)
    side_quarantines.append(q_path)
    live_dir.replace(q_path)

def _persist_restored_flag(
    tx_path: Path,
    tx_payload: dict[str, Any],
    restored_key: str,
) -> None:
    if not bool(tx_payload.get(restored_key)):
        tx_payload[restored_key] = True
        tx_payload["updated_at"] = datetime.now(UTC).isoformat()
        _write_tx_journal(tx_path, tx_payload)

def _reconcile_tx_directory_pair(
    *,
    side: Literal["exp", "ckpt"],
    live_dir: Path,
    backup_dir: Path,
    stage_dir: Path,
    root: Path,
    run_token: str,
    had_backup: bool,
    recorded_restored: bool,
    phase: str,
    rollback_origin_phase: str | None,
    tx_path: Path,
    tx_payload: dict[str, Any],
    side_quarantines: list[Path],
    label: str,
) -> None:
    restored_key = "exp_restored" if side == "exp" else "ckpt_restored"

    if backup_dir.exists():
        if not had_backup:
            raise AppException(
                message=f"Inconsistent {label} backup directory '{backup_dir.name}' for transaction without prior backup.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="INCOMPLETE_OVERWRITE_RECOVERY_FAILED",
            )
        if live_dir.exists():
            _displace_live_dir(
                side=side,
                live_dir=live_dir,
                stage_dir=stage_dir,
                root=root,
                run_token=run_token,
                tx_path=tx_path,
                tx_payload=tx_payload,
                side_quarantines=side_quarantines,
            )
        live_dir.parent.mkdir(parents=True, exist_ok=True)
        backup_dir.replace(live_dir)
        _persist_restored_flag(tx_path, tx_payload, restored_key)
        return

    if had_backup:
        if not live_dir.exists():
            raise AppException(
                message=(
                    f"Cannot recover incomplete overwrite: expected {label} backup directory "
                    f"'{backup_dir.name}' is missing."
                ),
                status_code=status.HTTP_409_CONFLICT,
                error_code="INCOMPLETE_OVERWRITE_RECOVERY_FAILED",
            )
        origin = rollback_origin_phase or phase
        if recorded_restored or origin == "preparing_backup":
            _persist_restored_flag(tx_path, tx_payload, restored_key)
            return
        if phase == "rolling_back" and (stage_dir.exists() or any(q.exists() for q in side_quarantines)):
            _persist_restored_flag(tx_path, tx_payload, restored_key)
            return
        raise AppException(
            message=(
                f"Cannot recover incomplete overwrite: expected {label} backup directory "
                f"'{backup_dir.name}' is missing."
            ),
            status_code=status.HTTP_409_CONFLICT,
            error_code="INCOMPLETE_OVERWRITE_RECOVERY_FAILED",
        )

    if live_dir.exists():
        _displace_live_dir(
            side=side,
            live_dir=live_dir,
            stage_dir=stage_dir,
            root=root,
            run_token=run_token,
            tx_path=tx_path,
            tx_payload=tx_payload,
            side_quarantines=side_quarantines,
        )
    _persist_restored_flag(tx_path, tx_payload, restored_key)

def _cleanup_post_verification_dirs(paths: Sequence[Path]) -> None:
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            if resolved.exists():
                shutil.rmtree(resolved, ignore_errors=True)

def _recover_incomplete_overwrite_transaction(
    *,
    experiment_id: str,
    experiments_root: Path,
    checkpoints_root: Path,
) -> dict[str, Any] | None:
    tx_path = _tx_journal_path(experiments_root, experiment_id)
    if not tx_path.exists():
        return None

    try:
        tx = json.loads(tx_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise AppException(
            message=f"Corrupt overwrite transaction journal for '{experiment_id}': {exc}",
            status_code=status.HTTP_409_CONFLICT,
            error_code="CORRUPT_OVERWRITE_TRANSACTION",
        ) from exc

    if (
        not isinstance(tx, dict)
        or tx.get("schema_version") != _OVERWRITE_TX_SCHEMA_VERSION
        or tx.get("experiment_id") != experiment_id
    ):
        raise AppException(
            message=f"Invalid overwrite transaction journal metadata for '{experiment_id}'.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="CORRUPT_OVERWRITE_TRANSACTION",
        )

    run_token = _validate_run_token(tx.get("run_token"), experiment_id=experiment_id)

    resolved_exp_root = experiments_root.resolve()
    resolved_ckpt_root = checkpoints_root.resolve()
    exp_dir = (resolved_exp_root / experiment_id).resolve()
    ckpt_dir = (resolved_ckpt_root / experiment_id).resolve()

    backup_exp_dir = _resolve_managed_tx_path(
        tx.get("backup_exp_dir"),
        root=resolved_exp_root,
        expected_parent=resolved_exp_root,
        expected_name=f".bk_exp_{run_token}",
        forbidden=(exp_dir,),
    )
    backup_ckpt_dir = _resolve_managed_tx_path(
        tx.get("backup_ckpt_dir"),
        root=resolved_ckpt_root,
        expected_parent=resolved_ckpt_root,
        expected_name=f".bk_ckpt_{run_token}",
        forbidden=(ckpt_dir,),
    )
    stage_exp_root = resolved_exp_root / f".rw_exp_{run_token}"
    stage_ckpt_root = resolved_ckpt_root / f".rw_ckpt_{run_token}"
    stage_exp_dir = _resolve_managed_tx_path(
        tx.get("stage_exp_dir"),
        root=resolved_exp_root,
        expected_parent=stage_exp_root,
        expected_name=experiment_id,
        forbidden=(exp_dir,),
    )
    stage_ckpt_dir = _resolve_managed_tx_path(
        tx.get("stage_ckpt_dir"),
        root=resolved_ckpt_root,
        expected_parent=stage_ckpt_root,
        expected_name=experiment_id,
        forbidden=(ckpt_dir,),
    )
    prep_work_dir = _resolve_managed_tx_path(
        tx.get("prep_work_dir"),
        root=resolved_exp_root,
        expected_parent=resolved_exp_root,
        expected_name=f".prep_{experiment_id}_{run_token}",
        forbidden=(exp_dir,),
    )

    raw_quarantines = tx.get("quarantine_dirs")
    exp_q_pat = _quarantine_name_pattern("exp", run_token)
    ckpt_q_pat = _quarantine_name_pattern("ckpt", run_token)
    persisted_exp_q: list[Path] = []
    persisted_ckpt_q: list[Path] = []
    if raw_quarantines is not None:
        if not isinstance(raw_quarantines, list):
            raise AppException(
                message="Invalid quarantine_dirs type in overwrite transaction journal.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="CORRUPT_OVERWRITE_TRANSACTION",
            )
        for q_raw in raw_quarantines:
            if not isinstance(q_raw, str) or not q_raw.strip():
                raise AppException(
                    message="Invalid quarantine path entry in overwrite transaction journal.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="CORRUPT_OVERWRITE_TRANSACTION",
                )
            q_name = Path(q_raw).name
            if exp_q_pat.match(q_name):
                persisted_exp_q.append(
                    _resolve_managed_tx_path(
                        q_raw,
                        root=resolved_exp_root,
                        expected_parent=resolved_exp_root,
                        name_pattern=exp_q_pat,
                        forbidden=(exp_dir,),
                    )
                )
            elif ckpt_q_pat.match(q_name):
                persisted_ckpt_q.append(
                    _resolve_managed_tx_path(
                        q_raw,
                        root=resolved_ckpt_root,
                        expected_parent=resolved_ckpt_root,
                        name_pattern=ckpt_q_pat,
                        forbidden=(ckpt_dir,),
                    )
                )
            else:
                raise AppException(
                    message=f"Quarantine path '{q_name}' failed transaction ownership validation.",
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="CORRUPT_OVERWRITE_TRANSACTION",
                )

    for required_bool_key in ("had_exp_backup", "had_ckpt_backup"):
        raw_bool = tx.get(required_bool_key)
        if not isinstance(raw_bool, bool):
            raise AppException(
                message=f"Invalid or missing boolean '{required_bool_key}' in overwrite transaction journal.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="CORRUPT_OVERWRITE_TRANSACTION",
            )

    for bool_key in ("exp_restored", "ckpt_restored"):
        if bool_key in tx and not isinstance(tx[bool_key], bool):
            raise AppException(
                message=f"Invalid '{bool_key}' type in overwrite transaction journal.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="CORRUPT_OVERWRITE_TRANSACTION",
            )

    rollback_origin_raw = tx.get("rollback_origin_phase")
    if rollback_origin_raw is not None and (
        not isinstance(rollback_origin_raw, str)
        or rollback_origin_raw not in _VALID_ROLLBACK_ORIGIN_PHASES
    ):
        raise AppException(
            message=f"Invalid 'rollback_origin_phase' value in overwrite transaction journal for '{experiment_id}'.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="CORRUPT_OVERWRITE_TRANSACTION",
        )

    had_exp_backup = tx["had_exp_backup"]
    had_ckpt_backup = tx["had_ckpt_backup"]
    phase = tx.get("phase")
    if not isinstance(phase, str):
        raise AppException(
            message=f"Invalid transaction 'phase' type in overwrite journal for '{experiment_id}'.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="CORRUPT_OVERWRITE_TRANSACTION",
        )

    discovered_exp_q, discovered_ckpt_q = _discover_tx_quarantine_dirs(
        resolved_exp_root, resolved_ckpt_root, run_token
    )
    exp_quarantines = list(dict.fromkeys([*persisted_exp_q, *discovered_exp_q]))
    ckpt_quarantines = list(dict.fromkeys([*persisted_ckpt_q, *discovered_ckpt_q]))

    if phase == "committed":
        try:
            load_baseline_artifacts(
                experiment_id,
                experiments_dir=resolved_exp_root,
                checkpoints_dir=resolved_ckpt_root,
                expected_zero_day_protocol=tx.get("zero_day_protocol"),
                verify_checksums=True,
                device="cpu",
            )
        except Exception as exc:
            raise AppException(
                message=(
                    f"Committed overwrite transaction for '{experiment_id}' failed verification; "
                    f"preserving recovery backups: {exc}"
                ),
                status_code=status.HTTP_409_CONFLICT,
                error_code="INCOMPLETE_OVERWRITE_RECOVERY_FAILED",
            ) from exc

        _cleanup_post_verification_dirs(
            (
                backup_exp_dir,
                backup_ckpt_dir,
                stage_exp_dir.parent,
                stage_ckpt_dir.parent,
                prep_work_dir,
                *exp_quarantines,
                *ckpt_quarantines,
            )
        )
        if not backup_exp_dir.exists() and not backup_ckpt_dir.exists():
            _remove_tx_journal(tx_path)
        return {"action": "finalized_committed_cleanup", "prior_phase": phase}

    if phase == "staging":
        if (exp_dir / "artifacts").exists():
            try:
                load_baseline_artifacts(
                    experiment_id,
                    experiments_dir=resolved_exp_root,
                    checkpoints_dir=resolved_ckpt_root,
                    verify_checksums=True,
                    device="cpu",
                )
            except Exception as exc:
                raise AppException(
                    message=(
                        f"Existing baseline '{experiment_id}' failed verification after interrupted staging: {exc}"
                    ),
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="INCOMPLETE_OVERWRITE_RECOVERY_FAILED",
                ) from exc

        _cleanup_post_verification_dirs(
            (stage_exp_dir.parent, stage_ckpt_dir.parent, prep_work_dir, *exp_quarantines, *ckpt_quarantines)
        )
        _remove_tx_journal(tx_path)
        return {"action": "cleaned_interrupted_staging", "prior_phase": phase}

    if phase in {"preparing_backup", "promoting", "verifying", "rolling_back"}:
        rollback_origin = tx.get("rollback_origin_phase")
        if rollback_origin is None:
            rollback_origin = phase if phase != "rolling_back" else None
            tx["rollback_origin_phase"] = rollback_origin
        if phase != "rolling_back":
            tx["phase"] = "rolling_back"
        tx["quarantine_dirs"] = [str(p) for p in [*exp_quarantines, *ckpt_quarantines]]
        tx["updated_at"] = datetime.now(UTC).isoformat()
        _write_tx_journal(tx_path, tx)

        _reconcile_tx_directory_pair(
            side="exp",
            live_dir=exp_dir,
            backup_dir=backup_exp_dir,
            stage_dir=stage_exp_dir,
            root=resolved_exp_root,
            run_token=run_token,
            had_backup=had_exp_backup,
            recorded_restored=bool(tx.get("exp_restored", False)),
            phase="rolling_back",
            rollback_origin_phase=rollback_origin,
            tx_path=tx_path,
            tx_payload=tx,
            side_quarantines=exp_quarantines,
            label="experiment",
        )
        _reconcile_tx_directory_pair(
            side="ckpt",
            live_dir=ckpt_dir,
            backup_dir=backup_ckpt_dir,
            stage_dir=stage_ckpt_dir,
            root=resolved_ckpt_root,
            run_token=run_token,
            had_backup=had_ckpt_backup,
            recorded_restored=bool(tx.get("ckpt_restored", False)),
            phase="rolling_back",
            rollback_origin_phase=rollback_origin,
            tx_path=tx_path,
            tx_payload=tx,
            side_quarantines=ckpt_quarantines,
            label="checkpoint",
        )

        if (exp_dir.exists() != had_exp_backup) or (ckpt_dir.exists() != had_ckpt_backup):
            raise AppException(
                message=f"Recovered state for '{experiment_id}' is incomplete; preserving recovery artifacts.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="INCOMPLETE_OVERWRITE_RECOVERY_FAILED",
            )
        if backup_exp_dir.exists() or backup_ckpt_dir.exists():
            raise AppException(
                message=f"Recovery backup directories remain un-restored for '{experiment_id}'.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="INCOMPLETE_OVERWRITE_RECOVERY_FAILED",
            )
        if (exp_dir / "artifacts").exists():
            try:
                load_baseline_artifacts(
                    experiment_id,
                    experiments_dir=resolved_exp_root,
                    checkpoints_dir=resolved_ckpt_root,
                    verify_checksums=True,
                    device="cpu",
                )
            except Exception as exc:
                raise AppException(
                    message=(
                        f"Restored baseline '{experiment_id}' failed verification; "
                        f"preserving staging/quarantine artifacts: {exc}"
                    ),
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="INCOMPLETE_OVERWRITE_RECOVERY_FAILED",
                ) from exc

        _cleanup_post_verification_dirs(
            (stage_exp_dir.parent, stage_ckpt_dir.parent, prep_work_dir, *exp_quarantines, *ckpt_quarantines)
        )
        _remove_tx_journal(tx_path)
        return {"action": "rolled_back_incomplete_transaction", "prior_phase": phase}

    raise AppException(
        message=f"Unsupported overwrite transaction phase '{phase}' for '{experiment_id}'.",
        status_code=status.HTTP_409_CONFLICT,
        error_code="CORRUPT_OVERWRITE_TRANSACTION",
    )

def _promote_and_verify_replacement(
    *,
    experiment_id: str,
    exp_dir: Path,
    ckpt_dir: Path,
    stage_exp_dir: Path,
    stage_ckpt_dir: Path,
    backup_exp_dir: Path,
    backup_ckpt_dir: Path,
    tx_path: Path,
    tx_payload: dict[str, Any],
    expected_zero_day_protocol: ZeroDayProtocol,
    experiments_root: Path,
    checkpoints_root: Path,
    run_token: str,
    tx_state: dict[str, bool],
) -> LoadedBaselineArtifacts:
    had_exp_backup = bool(tx_payload["had_exp_backup"])
    had_ckpt_backup = bool(tx_payload["had_ckpt_backup"])
    current_phase = "preparing_backup"
    exp_quarantines: list[Path] = []
    ckpt_quarantines: list[Path] = []

    def _update_phase(phase: str) -> None:
        nonlocal current_phase
        current_phase = phase
        tx_payload["phase"] = phase
        tx_payload["updated_at"] = datetime.now(UTC).isoformat()
        _write_tx_journal(tx_path, tx_payload)

    try:
        _update_phase("preparing_backup")
        if had_exp_backup and exp_dir.exists():
            exp_dir.replace(backup_exp_dir)
        if had_ckpt_backup and ckpt_dir.exists():
            ckpt_dir.replace(backup_ckpt_dir)

        _update_phase("promoting")
        checkpoints_root.mkdir(parents=True, exist_ok=True)
        stage_ckpt_dir.replace(ckpt_dir)
        experiments_root.mkdir(parents=True, exist_ok=True)
        stage_exp_dir.replace(exp_dir)

        _update_phase("verifying")
        loaded_bundle = load_baseline_artifacts(
            experiment_id,
            experiments_dir=experiments_root,
            checkpoints_dir=checkpoints_root,
            expected_zero_day_protocol=expected_zero_day_protocol,
            verify_checksums=True,
            device="cpu",
        )

        _update_phase("committed")
        tx_state["committed"] = True
        _cleanup_post_verification_dirs(
            (backup_exp_dir, backup_ckpt_dir, stage_exp_dir.parent, stage_ckpt_dir.parent)
        )
        if not backup_exp_dir.exists() and not backup_ckpt_dir.exists():
            _remove_tx_journal(tx_path)
        return loaded_bundle
    except Exception:
        if current_phase != "committed":
            try:
                rollback_origin = current_phase
                tx_payload["rollback_origin_phase"] = rollback_origin
                _update_phase("rolling_back")

                _reconcile_tx_directory_pair(
                    side="exp",
                    live_dir=exp_dir,
                    backup_dir=backup_exp_dir,
                    stage_dir=stage_exp_dir,
                    root=experiments_root,
                    run_token=run_token,
                    had_backup=had_exp_backup,
                    recorded_restored=bool(tx_payload.get("exp_restored", False)),
                    phase="rolling_back",
                    rollback_origin_phase=rollback_origin,
                    tx_path=tx_path,
                    tx_payload=tx_payload,
                    side_quarantines=exp_quarantines,
                    label="experiment",
                )
                _reconcile_tx_directory_pair(
                    side="ckpt",
                    live_dir=ckpt_dir,
                    backup_dir=backup_ckpt_dir,
                    stage_dir=stage_ckpt_dir,
                    root=checkpoints_root,
                    run_token=run_token,
                    had_backup=had_ckpt_backup,
                    recorded_restored=bool(tx_payload.get("ckpt_restored", False)),
                    phase="rolling_back",
                    rollback_origin_phase=rollback_origin,
                    tx_path=tx_path,
                    tx_payload=tx_payload,
                    side_quarantines=ckpt_quarantines,
                    label="checkpoint",
                )
                restored_ok = (
                    (exp_dir.exists() if had_exp_backup else not exp_dir.exists())
                    and (ckpt_dir.exists() if had_ckpt_backup else not ckpt_dir.exists())
                    and not backup_exp_dir.exists()
                    and not backup_ckpt_dir.exists()
                )
                if not restored_ok:
                    raise AppException(
                        message=f"Rollback verification failed for '{experiment_id}'; preserving recovery state.",
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                        error_code="OVERWRITE_ROLLBACK_FAILED",
                    )
                _cleanup_post_verification_dirs(
                    (stage_exp_dir.parent, stage_ckpt_dir.parent, *exp_quarantines, *ckpt_quarantines)
                )
                _remove_tx_journal(tx_path)
                tx_state["rollback_clean"] = True
            except (AppException, OSError) as rollback_exc:
                logger.error(
                    "Overwrite rollback failed for '%s'; recovery journal/backups preserved at '%s': %s",
                    experiment_id,
                    tx_path,
                    rollback_exc,
                )
        raise

def run_baseline_training(config: BaselineTrainingConfig) -> BaselineTrainingResult:
    experiments_root = (config.experiments_dir or DEFAULT_EXPERIMENTS_DIR).resolve()
    checkpoints_root = (config.checkpoints_dir or DEFAULT_CHECKPOINTS_DIR).resolve()

    if config.experiment_id is not None:
        experiment_id = _validate_experiment_id(config.experiment_id)
    else:
        experiment_id = _validate_experiment_id(generate_experiment_id(config.experiment_name))

    with _experiment_operation_locks(experiments_root, checkpoints_root, experiment_id):
        return _execute_locked_baseline_training(
            config=config,
            experiment_id=experiment_id,
            experiments_root=experiments_root,
            checkpoints_root=checkpoints_root,
        )

def _execute_locked_baseline_training(
    *,
    config: BaselineTrainingConfig,
    experiment_id: str,
    experiments_root: Path,
    checkpoints_root: Path,
) -> BaselineTrainingResult:
    _recover_incomplete_overwrite_transaction(
        experiment_id=experiment_id,
        experiments_root=experiments_root,
        checkpoints_root=checkpoints_root,
    )

    source_path = Path(config.csv_path).resolve()
    if not source_path.exists() or not source_path.is_file():
        raise AppException(
            message=f"Input dataset CSV file not found: {source_path.name}",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="RAW_FILE_MISSING",
        )

    profile = get_dataset_profile(config.dataset_profile)
    if profile.source_format != "csv":
        raise AppException(
            message=f"Baseline CSV pipeline requires a CSV profile, got '{profile.profile_name}'.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_DATASET_PROFILE",
        )

    exp_dir = (experiments_root / experiment_id).resolve()
    ckpt_dir = (checkpoints_root / experiment_id).resolve()

    if not config.overwrite and (exp_dir.exists() or ckpt_dir.exists()):
        raise AppException(
            message=f"Experiment '{experiment_id}' already exists; refusing to overwrite silently.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="EXPERIMENT_ALREADY_EXISTS",
        )

    experiments_root.mkdir(parents=True, exist_ok=True)
    checkpoints_root.mkdir(parents=True, exist_ok=True)

    set_global_seed(config.seed)

    replacing_existing = bool(config.overwrite and (exp_dir.exists() or ckpt_dir.exists()))
    had_exp_before = exp_dir.exists()
    had_ckpt_before = ckpt_dir.exists()
    run_token = uuid.uuid4().hex[:8]
    prep_work_dir = (experiments_root / f".prep_{experiment_id}_{run_token}").resolve()
    canonical_dir = prep_work_dir / "canonical"
    graph_dir = prep_work_dir / "graph"

    tx_path = _tx_journal_path(experiments_root, experiment_id)
    stage_experiments_root = (experiments_root / f".rw_exp_{run_token}").resolve()
    stage_checkpoints_root = (checkpoints_root / f".rw_ckpt_{run_token}").resolve()
    backup_exp_dir = (experiments_root / f".bk_exp_{run_token}").resolve()
    backup_ckpt_dir = (checkpoints_root / f".bk_ckpt_{run_token}").resolve()

    active_experiments_root = stage_experiments_root if replacing_existing else experiments_root
    active_checkpoints_root = stage_checkpoints_root if replacing_existing else checkpoints_root

    registry = ExperimentRegistry(base_dir=active_experiments_root)
    ckpt_manager = CheckpointManager(base_dir=active_checkpoints_root)
    artifact_store = BaselineArtifactStore(
        experiments_dir=active_experiments_root,
        checkpoints_dir=active_checkpoints_root,
    )
    tx_payload: dict[str, Any] = {
        "schema_version": _OVERWRITE_TX_SCHEMA_VERSION,
        "experiment_id": experiment_id,
        "run_token": run_token,
        "phase": "staging",
        "rollback_origin_phase": None,
        "exp_restored": False,
        "ckpt_restored": False,
        "quarantine_dirs": [],
        "zero_day_protocol": config.zero_day_protocol,
        "had_exp_backup": had_exp_before,
        "had_ckpt_backup": had_ckpt_before,
        "backup_exp_dir": str(backup_exp_dir),
        "backup_ckpt_dir": str(backup_ckpt_dir),
        "stage_exp_dir": str((stage_experiments_root / experiment_id).resolve()),
        "stage_ckpt_dir": str((stage_checkpoints_root / experiment_id).resolve()),
        "prep_work_dir": str(prep_work_dir),
        "created_at": datetime.now(UTC).isoformat(),
        "updated_at": datetime.now(UTC).isoformat(),
    }
    tx_state: dict[str, bool] = {
        "staging_tx_active": False,
        "promotion_started": False,
        "promotion_succeeded": False,
        "rollback_clean": False,
        "committed": False,
    }
    experiment_created = False

    try:
        source_sha256, source_size_bytes = compute_file_sha256(source_path)
        canon_res = canonicalize_local_csv(
            source_path,
            canonical_dir,
            dataset_profile=profile,
            encoding=config.encoding,
            column_mapping=config.column_mapping,
            label_column=config.label_column,
            deduplicate=config.deduplicate,
            track_duplicates=config.track_duplicates,
            csv_chunk_size=config.csv_chunk_size,
            overwrite=False,
        )
        build_graph_from_canonical_dir(canonical_dir, graph_dir, overwrite=False)

        full_artifacts = load_graph_artifacts(graph_dir)
        resolved_label_col = config.label_column or profile.label_column
        labels_path = canonical_dir / "labels.parquet"
        full_labels = load_edge_labels(
            labels_path,
            full_artifacts.edge_traceability,
            label_column=resolved_label_col,
        )

        available_full_classes = set(full_labels.label_to_id.keys())
        normal_cfg = NormalLabelConfig(normal_labels=config.normal_labels)
        resolve_normal_labels(normal_cfg, available_full_classes)

        missing_req_full = sorted(
            r for r in config.required_classes if r.strip() and r.strip() not in available_full_classes
        )
        if missing_req_full:
            raise AppException(
                message=f"Required classes missing from dataset labels: {missing_req_full}",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="MISSING_REQUIRED_CLASSES",
                details={"missing_required_classes": missing_req_full},
            )

        withheld_clean = tuple(w.strip() for w in config.withheld_classes if w.strip())
        missing_withheld_full = sorted(w for w in withheld_clean if w not in available_full_classes)
        if missing_withheld_full:
            raise AppException(
                message=f"Configured withheld_classes missing from dataset labels: {missing_withheld_full}",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="MISSING_WITHHELD_CLASSES",
                details={"missing_withheld_classes": missing_withheld_full},
            )

        window_cfg = GraphWindowConfig(
            max_flows=config.max_window_flows,
            min_flows=config.min_window_flows,
            target_min_flows=config.target_min_window_flows,
            min_distinct_classes=config.min_distinct_classes,
            min_samples_per_class=config.min_samples_per_class,
            required_classes=config.required_classes,
            withheld_classes=withheld_clean,
            strict_coverage=config.strict_window_coverage,
        )
        window_res = select_representative_graph_window(
            full_artifacts,
            config=window_cfg,
            edge_labels=full_labels,
            view_name="baseline_window",
        )
        window_diag = _compute_window_diagnostics(window_res, config=config)

        win_labels = load_edge_labels(
            labels_path,
            window_res.window_view.edge_traceability,
            label_column=full_labels.label_column,
        )
        window_classes = set(win_labels.label_to_id.keys())
        resolve_normal_labels(normal_cfg, window_classes)

        missing_withheld_win = sorted(w for w in withheld_clean if w not in window_classes)
        if missing_withheld_win:
            raise AppException(
                message=(
                    f"Configured withheld_classes not present in selected chronological window: "
                    f"{missing_withheld_win}"
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="MISSING_WITHHELD_CLASSES",
                details={"missing_withheld_classes": missing_withheld_win},
            )

        split_res = generate_two_stage_zero_day_splits(
            win_labels,
            withheld_classes=withheld_clean,
            protocol=config.zero_day_protocol,
            train_ratio=config.train_ratio,
            val_ratio=config.val_ratio,
            test_ratio=config.test_ratio,
            stage_a_eval_ratio=config.stage_a_eval_ratio,
            adaptation_pool_ratio=config.adaptation_pool_ratio,
            stage_b_query_ratio=config.stage_b_query_ratio,
            min_k_shot=config.min_k_shot,
            support_per_class=config.support_per_class,
            seed=config.split_seed,
        )
        views = build_two_stage_protocol_graph_views(window_res.window_view, split_res)

        if (
            views.pretrain_view is None
            or views.train_view is None
            or views.val_view is None
            or views.known_test_view is None
        ):
            raise AppException(
                message="Selected window lacks sufficient labeled samples across train/val/known_test/pretrain partitions.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INSUFFICIENT_SPLIT_DATA",
            )

        preprocessor = fit_graph_preprocessor(views.train_view, scaler_type=config.scaler_type)
        feature_schema = FeatureSchemaMetadata.from_preprocessor(preprocessor)

        pretrain_prepared = transform_graph_features(views.pretrain_view, preprocessor)
        pretrain_bundle = prepare_pyg_bundle(pretrain_prepared)
        val_prepared = transform_graph_features(views.val_view, preprocessor)
        val_bundle = prepare_pyg_bundle(val_prepared)

        model_config = GraphTransformerConfig(
            node_dim=feature_schema.node_dim,
            edge_dim=feature_schema.edge_dim,
            hidden_dim=config.hidden_dim,
            edge_hidden_dim=config.edge_hidden_dim,
            embedding_dim=config.embedding_dim,
            proj_dim=config.proj_dim,
            num_layers=config.num_layers,
            heads=config.heads,
            dropout=config.dropout,
            attn_dropout=config.attn_dropout,
            beta=config.beta,
        )
        ssl_config = SSLTrainingConfig(
            epochs=config.epochs,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            grad_clip_norm=config.grad_clip_norm,
            temperature=config.temperature,
            use_scheduler=config.use_scheduler,
            early_stopping_patience=config.early_stopping_patience,
            early_stopping_min_delta=config.early_stopping_min_delta,
            max_negatives=config.max_negatives,
        )
        exp_config = ExperimentConfig(
            experiment_name=config.experiment_name,
            seed=config.seed,
            device="cpu",
            dataset_id=config.local_registry_dataset_id,
            graph_id=config.local_registry_graph_id,
            zero_day_protocol=config.zero_day_protocol,
            split_seed=config.split_seed,
            withheld_attack_classes=list(withheld_clean),
            augmentation=config.augmentation,
            hyperparameters={
                **model_config.model_dump(mode="json"),
                **ssl_config.model_dump(mode="json"),
                "dataset_profile": profile.profile_name,
                "source_mode": "local_file",
                "is_db_registered": False,
            },
        )

        if replacing_existing:
            _write_tx_journal(tx_path, tx_payload)
            tx_state["staging_tx_active"] = True

        trainer = SelfSupervisedTrainer(
            experiment_config=exp_config,
            model_config=model_config,
            training_config=ssl_config,
            feature_schema=feature_schema,
            registry=registry,
            checkpoint_manager=ckpt_manager,
        )
        experiment_created = True
        ssl_result = trainer.fit(
            pretrain_bundle,
            val_bundle=val_bundle,
            experiment_id=experiment_id,
        )

        registry.update_status(experiment_id, "running")

        selected_ckpt_name, selected_ckpt_reason = _select_checkpoint_for_frozen_eval(
            ssl_result=ssl_result,
            require_best_checkpoint=config.require_best_checkpoint,
        )
        compat_spec = CheckpointCompatibilitySpec(
            node_feature_names=tuple(feature_schema.node_feature_names),
            edge_feature_names=tuple(feature_schema.edge_feature_names),
            zero_day_protocol=config.zero_day_protocol,
            withheld_attack_classes=withheld_clean,
            experiment_id=experiment_id,
        )
        frozen_encoder, ckpt_payload = load_frozen_encoder(
            checkpoint_manager=ckpt_manager,
            experiment_id=experiment_id,
            filename=selected_ckpt_name,
            model_config=model_config,
            compatibility=compat_spec,
            device="cpu",
        )

        train_emb = extract_partition_embeddings(
            partition_view=views.train_view,
            preprocessor=preprocessor,
            encoder=frozen_encoder,
            device="cpu",
            checkpoint_metadata=ckpt_payload,
        )
        known_support_emb, support_source_view = _resolve_known_support_embeddings(
            window_view=window_res.window_view,
            split_result=split_res,
            train_embeddings=train_emb,
            preprocessor=preprocessor,
            frozen_encoder=frozen_encoder,
            ckpt_payload=ckpt_payload,
        )
        val_emb = extract_partition_embeddings(
            partition_view=views.val_view,
            preprocessor=preprocessor,
            encoder=frozen_encoder,
            device="cpu",
            checkpoint_metadata=ckpt_payload,
        )
        known_test_emb = extract_partition_embeddings(
            partition_view=views.known_test_view,
            preprocessor=preprocessor,
            encoder=frozen_encoder,
            device="cpu",
            checkpoint_metadata=ckpt_payload,
        )

        support_labels = _lookup_labels_for_flow_ids(win_labels, known_support_emb.flow_ids)
        known_bank: PrototypeBank = build_known_prototype_bank(
            known_support_emb,
            support_labels,
            expected_dim=model_config.embedding_dim,
            withheld_classes=withheld_clean,
        )
        resolved_normal = tuple(sorted(resolve_normal_labels(normal_cfg, known_bank.known_classes)))

        val_labels = _lookup_labels_for_flow_ids(win_labels, val_emb.flow_ids)
        calibration = calibrate_rejection_threshold(
            known_bank,
            val_emb,
            val_labels=val_labels,
            target_false_rejection_rate=config.target_false_rejection_rate,
            withheld_classes=withheld_clean,
        )
        cal_artifact = ThresholdCalibrationArtifact.from_calibration_result(
            experiment_id=experiment_id,
            calibration=calibration,
            normal_labels_configured=normal_cfg.normal_labels,
            normal_classes_resolved=resolved_normal,
            withheld_classes=withheld_clean,
        )

        eval_cfg = EvaluationConfig(
            normal_labels=normal_cfg,
            target_false_rejection_rate=config.target_false_rejection_rate,
            k_shots=config.k_shots,
            seeds=config.episode_seeds,
        )

        skipped_stages: dict[str, str] = {}
        stage_a_result: StageAEvaluationResult | None = None
        if views.zero_day_eval_view is not None:
            zd_eval_emb = extract_partition_embeddings(
                partition_view=views.zero_day_eval_view,
                preprocessor=preprocessor,
                encoder=frozen_encoder,
                device="cpu",
                checkpoint_metadata=ckpt_payload,
            )
            stage_a_result = evaluate_stage_a_discovery(
                protocol=config.zero_day_protocol,
                known_support_embeddings=known_support_emb,
                val_embeddings=val_emb,
                known_test_embeddings=known_test_emb,
                zero_day_eval_embeddings=zd_eval_emb,
                edge_labels=win_labels,
                config=eval_cfg,
                withheld_classes=withheld_clean,
            )
            record_evaluation_to_registry(
                registry,
                experiment_id,
                stage_a_result,
                stage_name="stage_a_discovery",
                scalar_metrics={
                    k: v
                    for k, v in {
                        "stage_a_known_accuracy": stage_a_result.known_classification.accuracy,
                        "stage_a_known_macro_f1": stage_a_result.known_classification.macro_f1,
                        "stage_a_auroc": stage_a_result.unknown_detection.auroc,
                        "stage_a_zero_day_recall": stage_a_result.unknown_detection.zero_day_recall,
                    }.items()
                    if v is not None
                },
                step=ssl_result.global_step,
            )
        else:
            skipped_stages["stage_a_zero_day_discovery"] = (
                "NO_WITHHELD_FLOWS_FOR_DISCOVERY"
                if withheld_clean
                else "NO_WITHHELD_CLASSES_CONFIGURED"
            )

        stage_b_summary: RepeatedEpisodeSummary | None = None
        if views.novel_adaptation_pool_view is not None and views.novel_query_view is not None:
            adapt_pool_emb = extract_partition_embeddings(
                partition_view=views.novel_adaptation_pool_view,
                preprocessor=preprocessor,
                encoder=frozen_encoder,
                device="cpu",
                checkpoint_metadata=ckpt_payload,
            )
            novel_query_emb = extract_partition_embeddings(
                partition_view=views.novel_query_view,
                preprocessor=preprocessor,
                encoder=frozen_encoder,
                device="cpu",
                checkpoint_metadata=ckpt_payload,
            )
            stage_b_summary = run_repeated_stage_b_episodes(
                split_result=split_res,
                known_bank=known_bank,
                threshold=calibration.threshold,
                novel_adaptation_embeddings=adapt_pool_emb,
                known_query_embeddings=known_test_emb,
                novel_query_embeddings=novel_query_emb,
                edge_labels=win_labels,
                config=eval_cfg,
            )
            scalar_b: dict[str, float | int | str] = {
                "stage_b_episodes_succeeded": stage_b_summary.num_episodes_succeeded,
                "stage_b_episodes_skipped": stage_b_summary.num_episodes_skipped,
            }
            for metric_name in ("overall_macro_f1", "novel_macro_f1", "novel_accuracy"):
                m_val = (stage_b_summary.aggregated_metrics.get(metric_name) or {}).get("mean")
                if m_val is not None:
                    scalar_b[f"stage_b_{metric_name}_mean"] = float(m_val)
            record_evaluation_to_registry(
                registry,
                experiment_id,
                stage_b_summary,
                stage_name="stage_b_adaptation",
                scalar_metrics=scalar_b,
                step=ssl_result.global_step,
            )
            if stage_b_summary.status == "NO_SUCCESSFUL_EPISODES":
                skipped_stages["stage_b_adaptation"] = "NO_ELIGIBLE_NOVEL_CLASSES_FOR_CONFIGURED_K"
        else:
            skipped_stages["stage_b_adaptation"] = (
                "INSUFFICIENT_WITHHELD_POOL_FOR_TWO_STAGE_ADAPTATION"
                if withheld_clean
                else "NO_WITHHELD_CLASSES_CONFIGURED"
            )

        split_counts = {
            "window_edges": len(window_res.selected_flow_ids),
            "pretrain_edges": len(split_res.pretrain_flow_ids),
            "train_edges": len(split_res.train_flow_ids),
            "val_edges": len(split_res.val_flow_ids),
            "known_test_edges": len(split_res.known_test_flow_ids),
            "zero_day_eval_edges": len(split_res.zero_day_eval_flow_ids),
            "novel_adaptation_pool_edges": len(split_res.novel_adaptation_pool_flow_ids),
            "novel_query_edges": len(split_res.novel_query_flow_ids),
            "unlabeled_edges": len(split_res.unlabeled_indices),
            "known_support_edges": len(known_support_emb.flow_ids),
        }

        dataset_source_meta = {
            "source_mode": "local_file",
            "is_db_registered": False,
            "surrogate_ids_for_registry_contract_only": True,
            "registry_surrogate_dataset_id": config.local_registry_dataset_id,
            "registry_surrogate_graph_id": config.local_registry_graph_id,
            "source_filename": source_path.name,
            "source_sha256": source_sha256,
            "source_size_bytes": source_size_bytes,
            "dataset_profile": profile.profile_name,
            "label_column": win_labels.label_column,
            "canonical_input_rows": canon_res.input_record_count,
            "canonical_valid_rows": canon_res.output_record_count,
            "canonical_skipped_rows": canon_res.skipped_record_count,
        }

        split_provenance_meta = {
            "zero_day_protocol": config.zero_day_protocol,
            "withheld_classes": list(withheld_clean),
            "split_counts": split_counts,
            "support_source_view": support_source_view,
            "support_flow_id_count": len(known_support_emb.flow_ids),
            "support_flow_ids_sha256": _hash_int_sequence(known_support_emb.flow_ids),
            "support_flow_ids": [int(v) for v in known_support_emb.flow_ids.tolist()],
            "known_classes": list(known_bank.known_classes),
            "skipped_stage_b_classes": _json_safe(split_res.skipped_stage_b_classes),
        }

        reproducibility_meta = {
            "seed": config.seed,
            "split_seed": config.split_seed,
            "episode_seeds": list(config.episode_seeds),
            "environment": collect_environment_versions(),
            "nondeterminism_notes": (
                "Global Python, NumPy, and CPU PyTorch RNG seeds plus explicit per-epoch/per-episode "
                "generators control initialization, splitting, augmentations, and sampling. "
                "torch.use_deterministic_algorithms(True) is not globally enabled for CPU PyG scatter compatibility."
            ),
        }

        evaluation_summary_meta: dict[str, Any] = {
            "stage_a": (
                {
                    "status": "COMPLETED",
                    "known_classification": _json_safe(stage_a_result.known_classification),
                    "unknown_detection": _json_safe(stage_a_result.unknown_detection),
                }
                if stage_a_result is not None
                else {"status": "SKIPPED", "reason": skipped_stages.get("stage_a_zero_day_discovery")}
            ),
            "stage_b": (
                {
                    "status": stage_b_summary.status,
                    "total_episodes_attempted": stage_b_summary.total_episodes_attempted,
                    "num_episodes_succeeded": stage_b_summary.num_episodes_succeeded,
                    "num_episodes_skipped": stage_b_summary.num_episodes_skipped,
                    "aggregated_metrics": _json_safe(stage_b_summary.aggregated_metrics),
                    "skipped_novel_classes": _json_safe(stage_b_summary.skipped_novel_classes),
                }
                if stage_b_summary is not None
                else {"status": "SKIPPED", "reason": skipped_stages.get("stage_b_adaptation")}
            ),
            "skipped_stages": skipped_stages,
            "validation_origin": "local_csv_offline_pipeline",
            "benchmark_disclaimer": (
                "Metrics reflect the selected local CSV or synthetic fixture window only and must not be "
                "reported as full-dataset CIC-IDS2017 or UNSW-NB15 benchmark results unless run on full official data."
            ),
        }

        training_meta = {
            "ssl": ssl_config.model_dump(mode="json"),
            "augmentation": config.augmentation.model_dump(mode="json"),
            "completed_epochs": ssl_result.completed_epochs,
            "global_step": ssl_result.global_step,
            "stopped_early": ssl_result.stopped_early,
            "final_train_loss": ssl_result.history[-1]["train_loss"] if ssl_result.history else None,
            "final_val_loss": ssl_result.history[-1].get("val_loss") if ssl_result.history else None,
        }

        artifact_store.save_baseline_artifacts(
            experiment_id=experiment_id,
            experiment_name=config.experiment_name,
            preprocessor=preprocessor,
            prototype_bank=known_bank,
            threshold_calibration=cal_artifact,
            model_config=model_config,
            selected_checkpoint_filename=selected_ckpt_name,
            selected_checkpoint_reason=selected_ckpt_reason,
            best_checkpoint_available=ssl_result.best_checkpoint_path is not None,
            last_checkpoint_available=ssl_result.last_checkpoint_path is not None,
            best_val_loss=ssl_result.best_metric,
            dataset_source=dataset_source_meta,
            training_config=training_meta,
            split_provenance=split_provenance_meta,
            window_selection=window_diag,
            reproducibility=reproducibility_meta,
            evaluation_summary=evaluation_summary_meta,
            overwrite=False,
        )

        completion_metadata = {
            "baseline_artifacts_dir": "artifacts",
            "selected_checkpoint": selected_ckpt_name,
            "threshold": calibration.threshold,
            "window_selected_flows": window_res.summary.selected_flows,
            "skipped_stages": skipped_stages,
        }

        if replacing_existing:
            load_baseline_artifacts(
                experiment_id,
                experiments_dir=active_experiments_root,
                checkpoints_dir=active_checkpoints_root,
                expected_zero_day_protocol=config.zero_day_protocol,
                verify_checksums=True,
                device="cpu",
            )
            registry.update_status(
                experiment_id,
                "completed",
                metadata=completion_metadata,
            )
            tx_state["promotion_started"] = True
            loaded_bundle = _promote_and_verify_replacement(
                experiment_id=experiment_id,
                exp_dir=exp_dir,
                ckpt_dir=ckpt_dir,
                stage_exp_dir=(active_experiments_root / experiment_id).resolve(),
                stage_ckpt_dir=(active_checkpoints_root / experiment_id).resolve(),
                backup_exp_dir=backup_exp_dir,
                backup_ckpt_dir=backup_ckpt_dir,
                tx_path=tx_path,
                tx_payload=tx_payload,
                expected_zero_day_protocol=config.zero_day_protocol,
                experiments_root=experiments_root,
                checkpoints_root=checkpoints_root,
                run_token=run_token,
                tx_state=tx_state,
            )
            tx_state["promotion_succeeded"] = True
        else:
            loaded_bundle = load_baseline_artifacts(
                experiment_id,
                experiments_dir=experiments_root,
                checkpoints_dir=checkpoints_root,
                expected_zero_day_protocol=config.zero_day_protocol,
                verify_checksums=True,
                device="cpu",
            )
            registry.update_status(
                experiment_id,
                "completed",
                metadata=completion_metadata,
            )

        return BaselineTrainingResult(
            experiment_id=experiment_id,
            experiment_dir=exp_dir,
            artifacts_dir=loaded_bundle.artifacts_dir,
            checkpoints_dir=ckpt_dir,
            selected_checkpoint_filename=selected_ckpt_name,
            selected_checkpoint_reason=selected_ckpt_reason,
            ssl_result=ssl_result,
            window_summary=window_diag,
            split_counts=split_counts,
            calibration=calibration,
            stage_a_result=stage_a_result,
            stage_b_summary=stage_b_summary,
            skipped_stages=skipped_stages,
            loaded_bundle=loaded_bundle,
        )
    except Exception as exc:
        if not replacing_existing and experiment_created and (exp_dir / "summary.json").exists():
            try:
                registry.update_status(experiment_id, "failed", error_message=str(exc))
            except (AppException, OSError) as status_exc:
                logger.warning(
                    "Failed to update registry status to 'failed' for %s: %s",
                    experiment_id,
                    status_exc,
                )
        raise
    finally:
        if prep_work_dir.exists():
            shutil.rmtree(prep_work_dir, ignore_errors=True)
        if replacing_existing:
            should_clean_stage = (
                not tx_state["promotion_started"]
                or tx_state["promotion_succeeded"]
                or tx_state["rollback_clean"]
            )
            if should_clean_stage:
                _cleanup_post_verification_dirs((stage_experiments_root, stage_checkpoints_root))
                if tx_state["staging_tx_active"] and not tx_state["committed"]:
                    _remove_tx_journal(tx_path)

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run AEGISNET M4.1.2 offline baseline Graph Transformer + SSL training."
    )
    parser.add_argument("--csv-path", type=Path, required=True, help="Path to local input CSV dataset.")
    parser.add_argument(
        "--profile",
        default="cic_ids2017_traffic_labelling",
        choices=list_dataset_profiles(),
        help="Explicit dataset ingestion profile.",
    )
    parser.add_argument("--experiment-name", default="aegisnet_baseline", help="Experiment display name.")
    parser.add_argument("--experiment-id", default=None, help="Optional explicit experiment_id.")
    parser.add_argument("--label-column", default=None, help="Override dataset label column.")
    parser.add_argument(
        "--normal-labels",
        nargs="+",
        default=["BENIGN"],
        help="Normal/benign class label name(s).",
    )
    parser.add_argument(
        "--withheld-classes",
        nargs="*",
        default=[],
        help="Zero-day attack classes withheld for Stage A discovery and Stage B adaptation.",
    )
    parser.add_argument(
        "--zero-day-protocol",
        default="strict_unseen",
        choices=("strict_unseen", "unlabeled_exposure"),
        help="Zero-day evaluation protocol.",
    )
    parser.add_argument("--epochs", type=int, default=10, help="SSL training epochs.")
    parser.add_argument("--max-window-flows", type=int, default=20_000, help="Bounded window flow cap.")
    parser.add_argument("--max-negatives", type=int, default=128, help="Negative samples per anchor.")
    parser.add_argument("--seed", type=int, default=42, help="Global training & model init seed.")
    parser.add_argument("--split-seed", type=int, default=42, help="Two-stage split seed.")
    parser.add_argument(
        "--k-shots",
        type=int,
        nargs="+",
        default=[1, 5],
        help="Stage B K-shot adaptation evaluation values.",
    )
    parser.add_argument(
        "--target-frr",
        type=float,
        default=0.05,
        help="Target validation false rejection rate for unknown threshold calibration.",
    )
    parser.add_argument("--experiments-dir", type=Path, default=None, help="Custom experiments output root.")
    parser.add_argument("--checkpoints-dir", type=Path, default=None, help="Custom checkpoints output root.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace existing experiment directory with the same experiment_id.",
    )
    return parser

def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = BaselineTrainingConfig(
        csv_path=args.csv_path,
        dataset_profile=args.profile,
        experiment_name=args.experiment_name,
        experiment_id=args.experiment_id,
        label_column=args.label_column,
        normal_labels=tuple(args.normal_labels),
        withheld_classes=tuple(args.withheld_classes),
        zero_day_protocol=args.zero_day_protocol,
        epochs=args.epochs,
        max_window_flows=args.max_window_flows,
        max_negatives=args.max_negatives,
        seed=args.seed,
        split_seed=args.split_seed,
        k_shots=tuple(args.k_shots),
        target_false_rejection_rate=args.target_frr,
        experiments_dir=args.experiments_dir,
        checkpoints_dir=args.checkpoints_dir,
        overwrite=bool(args.overwrite),
    )
    result = run_baseline_training(cfg)
    payload: dict[str, Any] = {
        "experiment_id": result.experiment_id,
        "selected_checkpoint": result.selected_checkpoint_filename,
        "selected_checkpoint_reason": result.selected_checkpoint_reason,
        "completed_epochs": result.ssl_result.completed_epochs,
        "threshold": result.calibration.threshold,
        "split_counts": result.split_counts,
        "skipped_stages": result.skipped_stages,
        "artifacts_dir": str(result.artifacts_dir),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
