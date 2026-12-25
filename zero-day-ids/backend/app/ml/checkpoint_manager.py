
from __future__ import annotations

import os
import random
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import status

from app.core.config import PROJECT_ROOT
from app.core.exceptions import AppException
from app.ml.experiment_registry import ExperimentConfig, FeatureSchemaMetadata
from app.ml.splits import ZeroDayProtocol

DEFAULT_CHECKPOINTS_DIR = PROJECT_ROOT / "models" / "checkpoints"
CHECKPOINT_SCHEMA_VERSION = "1.0"

_SAFE_EXPERIMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.pt$")

@dataclass(frozen=True)
class CheckpointCompatibilitySpec:

    node_feature_names: tuple[str, ...]
    edge_feature_names: tuple[str, ...]
    zero_day_protocol: ZeroDayProtocol
    withheld_attack_classes: tuple[str, ...] = ()
    experiment_id: str | None = None

def capture_rng_state() -> dict[str, Any]:
    py_version, py_internal, py_gauss = random.getstate()
    np_algo, np_keys, np_pos, np_has_gauss, np_cached_gauss = np.random.get_state()
    return {
        "python": [int(py_version), [int(x) for x in py_internal], py_gauss],
        "numpy": [str(np_algo), [int(x) for x in np_keys.tolist()], int(np_pos), int(np_has_gauss), float(np_cached_gauss)],
        "torch": torch.get_rng_state(),
    }

def restore_rng_state(rng_state: dict[str, Any]) -> None:
    try:
        py_version, py_internal, py_gauss = rng_state["python"]
        random.setstate((int(py_version), tuple(int(x) for x in py_internal), py_gauss))

        np_algo, np_keys, np_pos, np_has_gauss, np_cached_gauss = rng_state["numpy"]
        np.random.set_state(
            (
                str(np_algo),
                np.asarray(np_keys, dtype=np.uint32),
                int(np_pos),
                int(np_has_gauss),
                float(np_cached_gauss),
            )
        )

        torch_state = rng_state["torch"]
        if not isinstance(torch_state, torch.Tensor):
            torch_state = torch.tensor(torch_state, dtype=torch.uint8)
        torch.set_rng_state(torch_state.to(dtype=torch.uint8))
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise AppException(
            message=f"Corrupt RNG state in checkpoint: {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_CHECKPOINT_RNG_STATE",
        ) from exc

def _resolve_checkpoint_path(
    base_dir: Path,
    experiment_id: str,
    filename: str,
) -> Path:
    if not _SAFE_EXPERIMENT_RE.match(experiment_id) or ".." in experiment_id:
        raise AppException(
            message="Invalid experiment_id for checkpoint path.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_CHECKPOINT_PATH",
        )
    if not _SAFE_FILENAME_RE.match(filename) or ".." in filename or "/" in filename or "\\" in filename:
        raise AppException(
            message="Invalid checkpoint filename; must be a safe '<name>.pt' filename.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_CHECKPOINT_PATH",
        )

    resolved_base = base_dir.resolve()
    exp_dir = (resolved_base / experiment_id).resolve()
    if exp_dir.parent != resolved_base:
        raise AppException(
            message="Checkpoint experiment directory escapes approved checkpoint root.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_CHECKPOINT_PATH",
        )
    target = (exp_dir / filename).resolve()
    if target.parent != exp_dir:
        raise AppException(
            message="Checkpoint file path escapes approved experiment directory.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_CHECKPOINT_PATH",
        )
    return target

class CheckpointManager:

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = (base_dir or DEFAULT_CHECKPOINTS_DIR).resolve()

    def save_checkpoint(
        self,
        *,
        experiment_id: str,
        filename: str,
        config: ExperimentConfig,
        feature_schema: FeatureSchemaMetadata,
        epoch: int,
        global_step: int,
        model_state_dict: dict[str, Any],
        optimizer_state_dict: dict[str, Any] | None = None,
        scheduler_state_dict: dict[str, Any] | None = None,
        pretrain_edge_count: int = 0,
        metrics: dict[str, Any] | None = None,
        include_rng_state: bool = True,
    ) -> Path:
        if epoch < 0 or global_step < 0:
            raise AppException(
                message="epoch and global_step must be non-negative.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_CHECKPOINT_METADATA",
            )

        target_path = _resolve_checkpoint_path(self.base_dir, experiment_id, filename)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        payload: dict[str, Any] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "experiment_id": experiment_id,
            "saved_at": datetime.now(UTC).isoformat(),
            "epoch": int(epoch),
            "global_step": int(global_step),
            "model_state_dict": model_state_dict,
            "optimizer_state_dict": optimizer_state_dict,
            "scheduler_state_dict": scheduler_state_dict,
            "rng_state": capture_rng_state() if include_rng_state else None,
            "config_snapshot": config.model_dump(mode="json"),
            "feature_schema": feature_schema.model_dump(mode="json"),
            "split_metadata": {
                "dataset_id": config.dataset_id,
                "graph_id": config.graph_id,
                "zero_day_protocol": config.zero_day_protocol,
                "split_seed": config.split_seed,
                "withheld_attack_classes": list(config.withheld_attack_classes),
                "pretrain_edge_count": int(pretrain_edge_count),
            },
            "metrics": dict(metrics or {}),
        }

        tmp_path = target_path.with_name(f".{target_path.name}.{uuid.uuid4().hex}.tmp")
        try:
            torch.save(payload, tmp_path)
            os.replace(tmp_path, target_path)
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise AppException(
                message=f"Failed to save checkpoint atomically: {exc}",
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                error_code="CHECKPOINT_SAVE_FAILED",
            ) from exc

        return target_path

    def load_checkpoint(
        self,
        *,
        experiment_id: str,
        filename: str,
        compatibility: CheckpointCompatibilitySpec | None = None,
        restore_rng: bool = False,
    ) -> dict[str, Any]:
        target_path = _resolve_checkpoint_path(self.base_dir, experiment_id, filename)
        if not target_path.exists():
            raise AppException(
                message=f"Checkpoint '{filename}' not found for experiment '{experiment_id}'.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="CHECKPOINT_NOT_FOUND",
            )

        try:
            payload = torch.load(target_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise AppException(
                message=f"Checkpoint file is corrupt or unreadable: {exc}",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="CORRUPT_CHECKPOINT",
            ) from exc

        if not isinstance(payload, dict):
            raise AppException(
                message="Checkpoint payload must be a dictionary.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="CORRUPT_CHECKPOINT",
            )

        version = payload.get("schema_version")
        if version != CHECKPOINT_SCHEMA_VERSION:
            raise AppException(
                message=f"Incompatible checkpoint schema version '{version}' (expected '{CHECKPOINT_SCHEMA_VERSION}').",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INCOMPATIBLE_CHECKPOINT_VERSION",
            )

        for required_key in (
            "experiment_id",
            "epoch",
            "global_step",
            "model_state_dict",
            "config_snapshot",
            "feature_schema",
            "split_metadata",
        ):
            if required_key not in payload:
                raise AppException(
                    message=f"Checkpoint missing required key '{required_key}'.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="CORRUPT_CHECKPOINT",
                )

        if compatibility is not None:
            self._validate_compatibility(payload, compatibility)

        if restore_rng and payload.get("rng_state") is not None:
            restore_rng_state(payload["rng_state"])

        return payload

    @staticmethod
    def _validate_compatibility(
        payload: dict[str, Any],
        spec: CheckpointCompatibilitySpec,
    ) -> None:
        if spec.experiment_id is not None and payload.get("experiment_id") != spec.experiment_id:
            raise AppException(
                message=(
                    f"Checkpoint experiment_id '{payload.get('experiment_id')}' "
                    f"does not match '{spec.experiment_id}'."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INCOMPATIBLE_CHECKPOINT",
            )

        schema = payload.get("feature_schema") or {}
        ckpt_node_names = tuple(schema.get("node_feature_names") or ())
        ckpt_edge_names = tuple(schema.get("edge_feature_names") or ())
        if ckpt_node_names != spec.node_feature_names or int(schema.get("node_dim", -1)) != len(spec.node_feature_names):
            raise AppException(
                message="Checkpoint node feature schema or dimension does not match current graph.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INCOMPATIBLE_CHECKPOINT_SCHEMA",
            )
        if ckpt_edge_names != spec.edge_feature_names or int(schema.get("edge_dim", -1)) != len(spec.edge_feature_names):
            raise AppException(
                message="Checkpoint edge feature schema or dimension does not match current graph.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INCOMPATIBLE_CHECKPOINT_SCHEMA",
            )

        split_meta = payload.get("split_metadata") or {}
        if split_meta.get("zero_day_protocol") != spec.zero_day_protocol:
            raise AppException(
                message=(
                    f"Checkpoint zero_day_protocol '{split_meta.get('zero_day_protocol')}' "
                    f"does not match '{spec.zero_day_protocol}'."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INCOMPATIBLE_CHECKPOINT_SPLIT",
            )
        ckpt_withheld = tuple(split_meta.get("withheld_attack_classes") or ())
        if ckpt_withheld != tuple(spec.withheld_attack_classes):
            raise AppException(
                message="Checkpoint withheld_attack_classes do not match current split configuration.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INCOMPATIBLE_CHECKPOINT_SPLIT",
            )

    def list_checkpoints(self, experiment_id: str) -> list[str]:
        if not _SAFE_EXPERIMENT_RE.match(experiment_id) or ".." in experiment_id:
            raise AppException(
                message="Invalid experiment_id.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_CHECKPOINT_PATH",
            )
        exp_dir = (self.base_dir / experiment_id).resolve()
        if exp_dir.parent != self.base_dir or not exp_dir.exists():
            return []
        return sorted(p.name for p in exp_dir.iterdir() if p.is_file() and p.suffix == ".pt")
