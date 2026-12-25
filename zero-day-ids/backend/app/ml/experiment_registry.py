
from __future__ import annotations

import json
import os
import platform
import random
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import networkx
import numpy as np
import pandas as pd
import sklearn
import torch
import torch_geometric
from fastapi import status
from pydantic import BaseModel, Field, field_validator

from app.core.config import PROJECT_ROOT
from app.core.exceptions import AppException
from app.ml.augmentations import AugmentationConfig
from app.ml.graph_dataset import GraphFeaturePreprocessor
from app.ml.splits import ZeroDayProtocol

DEFAULT_EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
ExperimentStatus = Literal["initialized", "running", "completed", "failed"]

_SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

class ExperimentConfig(BaseModel):

    experiment_name: str = Field(min_length=1, max_length=80)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    device: Literal["cpu"] = Field(default="cpu")
    dataset_id: int = Field(ge=1)
    graph_id: int = Field(ge=1)
    zero_day_protocol: ZeroDayProtocol
    split_seed: int = Field(default=42, ge=0, le=2**31 - 1)
    withheld_attack_classes: list[str] = Field(default_factory=list)
    augmentation: AugmentationConfig = Field(default_factory=AugmentationConfig)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("experiment_name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("experiment_name must not be empty.")
        return stripped

    @field_validator("withheld_attack_classes")
    @classmethod
    def _normalize_withheld_classes(cls, values: list[str]) -> list[str]:
        return [str(v).strip() for v in values if str(v).strip()]

class FeatureSchemaMetadata(BaseModel):

    node_feature_names: list[str]
    edge_feature_names: list[str]
    node_dim: int = Field(ge=1)
    edge_dim: int = Field(ge=1)
    scaler_type: str
    protocol_categories: list[str]
    fitted_edge_count: int = Field(ge=0)
    fitted_node_count: int = Field(ge=0)

    @classmethod
    def from_preprocessor(cls, preprocessor: GraphFeaturePreprocessor) -> FeatureSchemaMetadata:
        return cls(
            node_feature_names=list(preprocessor.node_feature_names),
            edge_feature_names=list(preprocessor.edge_feature_names),
            node_dim=len(preprocessor.node_feature_names),
            edge_dim=len(preprocessor.edge_feature_names),
            scaler_type=preprocessor.scaler_type,
            protocol_categories=list(preprocessor.protocol_categories),
            fitted_edge_count=int(preprocessor.fitted_edge_count),
            fitted_node_count=int(preprocessor.fitted_node_count),
        )

def set_global_seed(seed: int) -> None:
    if seed < 0:
        raise AppException(
            message="Seed must be non-negative.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_SEED",
        )
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def collect_environment_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_available": str(torch.cuda.is_available()),
        "torch_geometric": torch_geometric.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "networkx": networkx.__version__,
    }

def _atomic_write_json(target_path: Path, payload: dict[str, Any]) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

def _validate_experiment_id(experiment_id: str) -> str:
    if not _SAFE_ID_PATTERN.match(experiment_id) or ".." in experiment_id:
        raise AppException(
            message="Invalid experiment_id format.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_EXPERIMENT_ID",
        )
    return experiment_id

def _resolve_run_dir(base_dir: Path, experiment_id: str) -> Path:
    _validate_experiment_id(experiment_id)
    resolved_base = base_dir.resolve()
    run_dir = (resolved_base / experiment_id).resolve()
    if run_dir.parent != resolved_base:
        raise AppException(
            message="Experiment path escapes approved experiments directory.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_EXPERIMENT_PATH",
        )
    return run_dir

def generate_experiment_id(experiment_name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", experiment_name.strip()).strip("-")[:32] or "exp"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    short_uid = uuid.uuid4().hex[:8]
    return f"{slug}_{stamp}_{short_uid}"

class ExperimentRegistry:

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = (base_dir or DEFAULT_EXPERIMENTS_DIR).resolve()

    def create_experiment(
        self,
        config: ExperimentConfig,
        *,
        feature_schema: FeatureSchemaMetadata | None = None,
        split_counts: dict[str, int] | None = None,
        experiment_id: str | None = None,
    ) -> str:
        exp_id = experiment_id or generate_experiment_id(config.experiment_name)
        run_dir = _resolve_run_dir(self.base_dir, exp_id)
        if run_dir.exists():
            raise AppException(
                message=f"Experiment '{exp_id}' already exists.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="EXPERIMENT_ALREADY_EXISTS",
            )

        run_dir.mkdir(parents=True, exist_ok=False)
        now = datetime.now(UTC).isoformat()

        _atomic_write_json(run_dir / "config.json", config.model_dump(mode="json"))

        manifest: dict[str, Any] = {
            "experiment_id": exp_id,
            "dataset_id": config.dataset_id,
            "graph_id": config.graph_id,
            "zero_day_protocol": config.zero_day_protocol,
            "split_seed": config.split_seed,
            "withheld_attack_classes": config.withheld_attack_classes,
            "split_counts": dict(split_counts or {}),
            "environment": collect_environment_versions(),
            "created_at": now,
        }
        _atomic_write_json(run_dir / "dataset_manifest.json", manifest)

        if feature_schema is not None:
            _atomic_write_json(
                run_dir / "preprocessor_meta.json",
                feature_schema.model_dump(mode="json"),
            )

        summary: dict[str, Any] = {
            "experiment_id": exp_id,
            "experiment_name": config.experiment_name,
            "status": "initialized",
            "created_at": now,
            "updated_at": now,
            "error_message": None,
            "metadata": {},
        }
        _atomic_write_json(run_dir / "summary.json", summary)
        (run_dir / "metrics.jsonl").touch(exist_ok=True)
        return exp_id

    def get_run_dir(self, experiment_id: str) -> Path:
        run_dir = _resolve_run_dir(self.base_dir, experiment_id)
        if not run_dir.exists():
            raise AppException(
                message=f"Experiment '{experiment_id}' not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="EXPERIMENT_NOT_FOUND",
            )
        return run_dir

    def load_config(self, experiment_id: str) -> ExperimentConfig:
        run_dir = self.get_run_dir(experiment_id)
        config_path = run_dir / "config.json"
        if not config_path.exists():
            raise AppException(
                message=f"Config file missing for experiment '{experiment_id}'.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="EXPERIMENT_CONFIG_MISSING",
            )
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        return ExperimentConfig.model_validate(raw)

    def load_summary(self, experiment_id: str) -> dict[str, Any]:
        run_dir = self.get_run_dir(experiment_id)
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            raise AppException(
                message=f"Summary file missing for experiment '{experiment_id}'.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="EXPERIMENT_SUMMARY_MISSING",
            )
        return json.loads(summary_path.read_text(encoding="utf-8"))

    def load_feature_schema(self, experiment_id: str) -> FeatureSchemaMetadata | None:
        run_dir = self.get_run_dir(experiment_id)
        meta_path = run_dir / "preprocessor_meta.json"
        if not meta_path.exists():
            return None
        return FeatureSchemaMetadata.model_validate(json.loads(meta_path.read_text(encoding="utf-8")))

    def log_metrics(
        self,
        experiment_id: str,
        *,
        step: int,
        metrics: dict[str, float | int | str],
        epoch: int | None = None,
    ) -> None:
        run_dir = self.get_run_dir(experiment_id)
        record: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "step": int(step),
            "epoch": int(epoch) if epoch is not None else None,
            "metrics": dict(metrics),
        }
        metrics_path = run_dir / "metrics.jsonl"
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    def read_metrics(self, experiment_id: str) -> list[dict[str, Any]]:
        run_dir = self.get_run_dir(experiment_id)
        metrics_path = run_dir / "metrics.jsonl"
        if not metrics_path.exists():
            return []
        entries: list[dict[str, Any]] = []
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                entries.append(json.loads(stripped))
        return entries

    def update_status(
        self,
        experiment_id: str,
        new_status: ExperimentStatus,
        *,
        error_message: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        run_dir = self.get_run_dir(experiment_id)
        summary = self.load_summary(experiment_id)
        summary["status"] = new_status
        summary["updated_at"] = datetime.now(UTC).isoformat()
        summary["error_message"] = error_message
        if metadata:
            existing_meta = dict(summary.get("metadata") or {})
            existing_meta.update(metadata)
            summary["metadata"] = existing_meta
        _atomic_write_json(run_dir / "summary.json", summary)
        return summary
