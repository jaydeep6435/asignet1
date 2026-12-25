
from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import math
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from fastapi import Request, status
from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import AppException
from app.core.logging import get_logger
from app.ml.baseline_artifacts import (
    ARTIFACTS_DIRNAME,
    BASELINE_MANIFEST_FILENAME,
    GRAPH_PREPROCESSOR_FILENAME,
    PROTOTYPE_BANK_FILENAME,
    THRESHOLD_CALIBRATION_FILENAME,
    BaselineManifest,
    LoadedBaselineArtifacts,
    load_baseline_artifacts,
)
from app.ml.checkpoint_manager import CheckpointCompatibilitySpec
from app.ml.continual_contracts import ActiveVersionManifest, ModelVersionManifest
from app.ml.experiment_registry import FeatureSchemaMetadata
from app.ml.few_shot_episodes import NormalLabelConfig
from app.ml.graph_dataset import GraphFeaturePreprocessor
from app.ml.graph_transformer import GraphTransformerEncoder
from app.ml.model_promoter import ACTIVE_MANIFEST_FILENAME, load_active_manifest
from app.ml.model_version_store import (
    ModelVersionStore,
    compute_file_sha256,
    resolve_safe_relative_path,
)
from app.ml.prototype_classifier import PrototypeBank
from app.schemas.models import (
    BaselineExperimentListResponse,
    BaselineExperimentSummary,
    ModelStatusResponse,
    ParentModelFingerprintSchema,
)

logger = get_logger(__name__)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_LIFECYCLE_INIT_LOCK = threading.Lock()
RUNTIME_PROVENANCE_VERSION = "1.0.0"
_NUMERIC_ARRAY_KINDS = frozenset({"b", "i", "u", "f", "c"})
_STANDARD_TORCH_DTYPES = frozenset(
    {
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    }
)

def canonical_sha256_json(payload: object) -> str:
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

def _canonicalize_ndarray_for_provenance(arr: np.ndarray, *, context: str) -> dict[str, Any]:
    if arr.dtype.fields is not None:
        raise AppException(
            message=f"Structured NumPy dtype '{arr.dtype}' is unsupported for provenance hashing in {context}.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="UNSUPPORTED_PROVENANCE_DTYPE",
        )

    kind = arr.dtype.kind
    if kind in _NUMERIC_ARRAY_KINDS:
        le_dtype = arr.dtype.newbyteorder("<")
        arr_c = np.ascontiguousarray(arr, dtype=le_dtype)
        return {
            "__ndarray__": True,
            "dtype": le_dtype.str,
            "shape": [int(dim) for dim in arr.shape],
            "sha256": hashlib.sha256(arr_c.tobytes()).hexdigest(),
        }
    if kind == "S":
        return {
            "__ndarray_bytes__": True,
            "dtype": arr.dtype.str,
            "shape": [int(dim) for dim in arr.shape],
            "items": [base64.b64encode(bytes(item)).decode("ascii") for item in arr.reshape(-1).tolist()],
        }
    if kind == "U":
        return {
            "__ndarray_str__": True,
            "dtype": arr.dtype.str,
            "shape": [int(dim) for dim in arr.shape],
            "items": [str(item) for item in arr.reshape(-1).tolist()],
        }
    if kind == "O":
        return {
            "__ndarray_object__": True,
            "shape": [int(dim) for dim in arr.shape],
            "items": [
                _canonicalize_for_provenance(item, context=f"{context}.item")
                for item in arr.reshape(-1).tolist()
            ],
        }

    raise AppException(
        message=f"Unsupported NumPy dtype '{arr.dtype}' (kind='{kind}') for provenance hashing in {context}.",
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code="UNSUPPORTED_PROVENANCE_DTYPE",
    )

def _canonicalize_torch_tensor_for_provenance(
    tensor: torch.Tensor, *, context: str
) -> dict[str, Any]:
    if getattr(tensor, "is_sparse", False) or tensor.layout != torch.strided:
        raise AppException(
            message=f"Unsupported non-strided PyTorch tensor layout '{tensor.layout}' in {context}.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="UNSUPPORTED_PROVENANCE_DTYPE",
        )
    cpu_tensor = tensor.detach().cpu().contiguous()
    if cpu_tensor.dtype == torch.bfloat16:
        raw_arr = cpu_tensor.view(torch.uint16).numpy()
        return {
            "__torch_tensor__": True,
            "torch_dtype": str(cpu_tensor.dtype),
            "array": _canonicalize_ndarray_for_provenance(raw_arr, context=context),
        }
    if cpu_tensor.dtype in _STANDARD_TORCH_DTYPES:
        raw_arr = cpu_tensor.numpy()
        return {
            "__torch_tensor__": True,
            "torch_dtype": str(cpu_tensor.dtype),
            "array": _canonicalize_ndarray_for_provenance(raw_arr, context=context),
        }
    raise AppException(
        message=f"Unsupported PyTorch tensor dtype '{cpu_tensor.dtype}' for provenance hashing in {context}.",
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code="UNSUPPORTED_PROVENANCE_DTYPE",
    )

def _canonicalize_float_scalar(fval: float) -> Any:
    if math.isnan(fval):
        return {"__nonfinite_float__": "nan"}
    if math.isinf(fval):
        return {"__nonfinite_float__": "+inf" if fval > 0 else "-inf"}
    return fval

def _canonicalize_for_provenance(value: object, *, context: str = "root") -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        return {"__datetime_utc__": dt.astimezone(UTC).isoformat()}
    if isinstance(value, float):
        return _canonicalize_float_scalar(value)
    if isinstance(value, (bytes, bytearray)):
        return {"__bytes__": base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, np.bool_):
        return {"__np_scalar__": value.dtype.str, "value": bool(value)}
    if isinstance(value, np.integer):
        return {"__np_scalar__": value.dtype.str, "value": int(value)}
    if isinstance(value, np.floating):
        arr = np.asarray(value).reshape(())
        return {
            "__np_scalar__": arr.dtype.newbyteorder("<").str,
            "sha256": hashlib.sha256(
                np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("<")).tobytes()
            ).hexdigest(),
            "value": _canonicalize_float_scalar(float(value)),
        }
    if isinstance(value, np.complexfloating):
        arr = np.asarray(value).reshape(())
        le_dtype = arr.dtype.newbyteorder("<")
        return {
            "__np_scalar__": le_dtype.str,
            "sha256": hashlib.sha256(np.ascontiguousarray(arr, dtype=le_dtype).tobytes()).hexdigest(),
        }
    if isinstance(value, np.dtype):
        return {"__np_dtype__": value.str}
    if isinstance(value, torch.dtype):
        return {"__torch_dtype__": str(value)}
    if isinstance(value, type):
        return {"__type__": f"{value.__module__}.{value.__qualname__}"}
    if isinstance(value, np.ndarray):
        return _canonicalize_ndarray_for_provenance(value, context=context)
    if isinstance(value, torch.Tensor):
        return _canonicalize_torch_tensor_for_provenance(value, context=context)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            "__dataclass__": f"{type(value).__module__}.{type(value).__qualname__}",
            "fields": {
                f.name: _canonicalize_for_provenance(
                    getattr(value, f.name), context=f"{context}.{f.name}"
                )
                for f in dataclasses.fields(value)
            },
        }
    if hasattr(value, "get_params") and callable(value.get_params):
        params = value.get_params(deep=True)
        attrs: dict[str, Any] = {}
        for attr_name, attr_val in sorted(vars(value).items()):
            if attr_name == "_sklearn_output_config" or callable(attr_val):
                continue
            attrs[attr_name] = _canonicalize_for_provenance(
                attr_val, context=f"{context}.{attr_name}"
            )
        return {
            "__sklearn__": f"{type(value).__module__}.{type(value).__qualname__}",
            "params": {
                str(k): _canonicalize_for_provenance(v, context=f"{context}.param[{k}]")
                for k, v in sorted(params.items())
            },
            "attrs": attrs,
        }
    if isinstance(value, dict):
        return {
            str(k): _canonicalize_for_provenance(v, context=f"{context}[{k!r}]")
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, tuple):
        return {
            "__tuple__": [
                _canonicalize_for_provenance(item, context=f"{context}[{idx}]")
                for idx, item in enumerate(value)
            ]
        }
    if isinstance(value, list):
        return [
            _canonicalize_for_provenance(item, context=f"{context}[{idx}]")
            for idx, item in enumerate(value)
        ]
    if isinstance(value, (set, frozenset)):
        items = [_canonicalize_for_provenance(item, context=f"{context}{{set}}") for item in value]
        items_sorted = sorted(items, key=lambda x: canonical_sha256_json(x))
        return {"__set__": items_sorted}

    raise AppException(
        message=f"Unsupported object type '{type(value).__name__}' for deterministic provenance hashing in {context}.",
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code="UNSUPPORTED_PROVENANCE_DTYPE",
    )

def compute_encoder_state_sha256(encoder: GraphTransformerEncoder) -> str:
    state = encoder.state_dict()
    canonical_entries = [
        {
            "name": str(name),
            "tensor": _canonicalize_torch_tensor_for_provenance(
                tensor, context=f"encoder.{name}"
            ),
        }
        for name, tensor in sorted(state.items(), key=lambda item: str(item[0]))
    ]
    return canonical_sha256_json(
        {
            "encoder_class": f"{type(encoder).__module__}.{type(encoder).__qualname__}",
            "tensors": canonical_entries,
        }
    )

def compute_prototype_bank_state_sha256(bank: PrototypeBank) -> str:
    payload = {
        "class_names": list(bank.class_names),
        "known_classes": list(bank.known_classes),
        "novel_classes": list(bank.novel_classes),
        "support_counts": {str(k): int(v) for k, v in sorted(bank.support_counts.items())},
        "embedding_dim": int(bank.embedding_dim),
        "prototypes": _canonicalize_torch_tensor_for_provenance(
            bank.prototypes, context="prototype_bank.prototypes"
        ),
    }
    return canonical_sha256_json(payload)

def compute_preprocessor_state_sha256(preprocessor: GraphFeaturePreprocessor) -> str:
    return canonical_sha256_json(
        _canonicalize_for_provenance(preprocessor, context="preprocessor")
    )

canonicalize_for_provenance = _canonicalize_for_provenance

def _validate_safe_identifier(value: str, *, field_name: str, error_code: str) -> str:
    cleaned = value.strip() if isinstance(value, str) else ""
    if (
        not cleaned
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or _SAFE_ID_RE.fullmatch(cleaned) is None
    ):
        raise AppException(
            message=f"Invalid {field_name} format.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code=error_code,
        )
    return cleaned

def _validate_safe_experiment_id(experiment_id: str) -> str:
    return _validate_safe_identifier(
        experiment_id,
        field_name="experiment_id",
        error_code="INVALID_EXPERIMENT_ID",
    )

def _validate_safe_lineage_id(lineage_id: str) -> str:
    return _validate_safe_identifier(
        lineage_id,
        field_name="lineage_id",
        error_code="INVALID_LINEAGE_ID",
    )

@dataclass(frozen=True)
class ArtifactFileHashes:

    checkpoint_sha256: str
    preprocessor_sha256: str
    prototype_bank_sha256: str
    threshold_calibration_sha256: str

    def to_dict(self) -> dict[str, str]:
        return {
            "checkpoint_sha256": self.checkpoint_sha256,
            "preprocessor_sha256": self.preprocessor_sha256,
            "prototype_bank_sha256": self.prototype_bank_sha256,
            "threshold_calibration_sha256": self.threshold_calibration_sha256,
        }

@dataclass(frozen=True)
class RuntimeStateHashes:

    encoder_state_sha256: str
    prototype_bank_state_sha256: str
    preprocessor_state_sha256: str
    model_config_sha256: str

    def to_dict(self) -> dict[str, str]:
        return {
            "encoder_state_sha256": self.encoder_state_sha256,
            "prototype_bank_state_sha256": self.prototype_bank_state_sha256,
            "preprocessor_state_sha256": self.preprocessor_state_sha256,
            "model_config_sha256": self.model_config_sha256,
        }

@dataclass(frozen=True)
class RuntimeBundleProvenance:

    provenance_version: str
    experiment_id: str
    experiment_name: str
    lineage_id: str | None
    model_version_id: str | None
    inference_mode: Literal["stage_a", "stage_b"]
    zero_day_protocol: str
    threshold: float
    checkpoint_filename: str
    artifact_file_hashes: ArtifactFileHashes
    runtime_state_hashes: RuntimeStateHashes
    bundle_provenance_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "provenance_version": self.provenance_version,
            "experiment_id": self.experiment_id,
            "experiment_name": self.experiment_name,
            "lineage_id": self.lineage_id,
            "model_version_id": self.model_version_id,
            "inference_mode": self.inference_mode,
            "zero_day_protocol": self.zero_day_protocol,
            "threshold": float(self.threshold),
            "checkpoint_filename": self.checkpoint_filename,
            "artifact_file_hashes": self.artifact_file_hashes.to_dict(),
            "runtime_state_hashes": self.runtime_state_hashes.to_dict(),
            "bundle_provenance_sha256": self.bundle_provenance_sha256,
        }

def compute_bundle_provenance_digest(
    *,
    provenance_version: str,
    experiment_id: str,
    experiment_name: str,
    lineage_id: str | None,
    model_version_id: str | None,
    inference_mode: Literal["stage_a", "stage_b"],
    zero_day_protocol: str,
    threshold: float,
    checkpoint_filename: str,
    artifact_file_hashes: ArtifactFileHashes,
    runtime_state_hashes: RuntimeStateHashes,
) -> str:
    return canonical_sha256_json(
        {
            "provenance_version": provenance_version,
            "experiment_id": experiment_id,
            "experiment_name": experiment_name,
            "lineage_id": lineage_id,
            "model_version_id": model_version_id,
            "inference_mode": inference_mode,
            "zero_day_protocol": zero_day_protocol,
            "threshold": float(threshold),
            "checkpoint_filename": checkpoint_filename,
            "artifact_file_hashes": artifact_file_hashes.to_dict(),
            "runtime_state_hashes": runtime_state_hashes.to_dict(),
        }
    )

def compute_runtime_bundle_provenance(
    *,
    loaded_baseline: LoadedBaselineArtifacts,
    active_bank: PrototypeBank,
    lineage_id: str | None,
    model_version_id: str | None,
    inference_mode: Literal["stage_a", "stage_b"],
    active_prototype_bank_path: Path,
) -> RuntimeBundleProvenance:
    checkpoint_path, preprocessor_path, calibration_path = resolve_verified_baseline_paths(
        loaded_baseline
    )
    proto_path = active_prototype_bank_path.resolve()
    if proto_path.is_symlink() or not proto_path.is_file():
        raise AppException(
            message="Active prototype bank file is missing or invalid during provenance capture.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="MISSING_PROTOTYPE_ARTIFACT",
        )

    checkpoint_sha256, _ = compute_file_sha256(checkpoint_path)
    preprocessor_sha256, _ = compute_file_sha256(preprocessor_path)
    prototype_bank_sha256, _ = compute_file_sha256(proto_path)
    threshold_calibration_sha256, _ = compute_file_sha256(calibration_path)

    artifact_file_hashes = ArtifactFileHashes(
        checkpoint_sha256=checkpoint_sha256,
        preprocessor_sha256=preprocessor_sha256,
        prototype_bank_sha256=prototype_bank_sha256,
        threshold_calibration_sha256=threshold_calibration_sha256,
    )
    runtime_state_hashes = RuntimeStateHashes(
        encoder_state_sha256=compute_encoder_state_sha256(loaded_baseline.encoder),
        prototype_bank_state_sha256=compute_prototype_bank_state_sha256(active_bank),
        preprocessor_state_sha256=compute_preprocessor_state_sha256(
            loaded_baseline.preprocessor
        ),
        model_config_sha256=canonical_sha256_json(
            loaded_baseline.model_config.model_dump(mode="json")
        ),
    )

    zd_protocol = str(loaded_baseline.manifest.split_provenance.get("zero_day_protocol", ""))
    threshold_val = float(loaded_baseline.threshold_calibration.threshold)
    ckpt_filename = str(
        loaded_baseline.manifest.checkpoint_provenance.get("selected_checkpoint_filename") or ""
    )

    bundle_digest = compute_bundle_provenance_digest(
        provenance_version=RUNTIME_PROVENANCE_VERSION,
        experiment_id=loaded_baseline.experiment_id,
        experiment_name=loaded_baseline.manifest.experiment_name,
        lineage_id=lineage_id,
        model_version_id=model_version_id,
        inference_mode=inference_mode,
        zero_day_protocol=zd_protocol,
        threshold=threshold_val,
        checkpoint_filename=ckpt_filename,
        artifact_file_hashes=artifact_file_hashes,
        runtime_state_hashes=runtime_state_hashes,
    )

    return RuntimeBundleProvenance(
        provenance_version=RUNTIME_PROVENANCE_VERSION,
        experiment_id=loaded_baseline.experiment_id,
        experiment_name=loaded_baseline.manifest.experiment_name,
        lineage_id=lineage_id,
        model_version_id=model_version_id,
        inference_mode=inference_mode,
        zero_day_protocol=zd_protocol,
        threshold=threshold_val,
        checkpoint_filename=ckpt_filename,
        artifact_file_hashes=artifact_file_hashes,
        runtime_state_hashes=runtime_state_hashes,
        bundle_provenance_sha256=bundle_digest,
    )

@dataclass(frozen=True)
class ActiveRuntimeBundle:

    experiment_id: str
    experiment_name: str
    lineage_id: str | None
    active_version_id: str | None
    inference_mode: Literal["stage_a", "stage_b"]
    checksums_verified: bool
    baseline: LoadedBaselineArtifacts
    active_bank: PrototypeBank
    normal_label_config: NormalLabelConfig
    checkpoint_compatibility: CheckpointCompatibilitySpec
    loaded_at: datetime
    bundle_provenance: RuntimeBundleProvenance | None = None

def resolve_verified_baseline_paths(loaded: LoadedBaselineArtifacts) -> tuple[Path, Path, Path]:
    ckpt_filename = str(loaded.manifest.checkpoint_provenance.get("selected_checkpoint_filename") or "")
    if not ckpt_filename or "/" in ckpt_filename or "\\" in ckpt_filename or ".." in ckpt_filename:
        raise AppException(
            message="Baseline manifest checkpoint_provenance has an invalid checkpoint filename.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_BASELINE_MANIFEST",
        )
    ckpt_dir = loaded.checkpoints_dir.resolve()
    checkpoint_path = (ckpt_dir / ckpt_filename).resolve()
    if checkpoint_path.parent != ckpt_dir or not checkpoint_path.is_file():
        raise AppException(
            message="Verified baseline encoder checkpoint file is missing on disk.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="CHECKPOINT_NOT_FOUND",
        )
    preprocessor_path = (loaded.artifacts_dir / GRAPH_PREPROCESSOR_FILENAME).resolve()
    calibration_path = (loaded.artifacts_dir / THRESHOLD_CALIBRATION_FILENAME).resolve()
    if (
        preprocessor_path.parent != loaded.artifacts_dir
        or not preprocessor_path.is_file()
        or calibration_path.parent != loaded.artifacts_dir
        or not calibration_path.is_file()
    ):
        raise AppException(
            message="Verified baseline preprocessor or calibration artifact is missing on disk.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="MISSING_BASELINE_ARTIFACT",
        )
    return checkpoint_path, preprocessor_path, calibration_path

def _build_compat_spec(loaded: LoadedBaselineArtifacts, safe_id: str) -> tuple[CheckpointCompatibilitySpec, NormalLabelConfig]:
    calibration = loaded.threshold_calibration
    try:
        normal_cfg = NormalLabelConfig(normal_labels=tuple(calibration.normal_labels_configured))
    except (ValidationError, ValueError) as exc:
        raise AppException(
            message=f"Invalid normal_labels_configured in threshold calibration: {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_CALIBRATION_ARTIFACT",
        ) from exc

    feat_schema = FeatureSchemaMetadata.model_validate(loaded.manifest.feature_schema)
    zd_protocol = loaded.manifest.split_provenance["zero_day_protocol"]
    withheld_classes = tuple(loaded.manifest.split_provenance.get("withheld_classes") or ())
    compat_spec = CheckpointCompatibilitySpec(
        node_feature_names=tuple(feat_schema.node_feature_names),
        edge_feature_names=tuple(feat_schema.edge_feature_names),
        zero_day_protocol=zd_protocol,
        withheld_attack_classes=withheld_classes,
        experiment_id=safe_id,
    )
    return compat_spec, normal_cfg

def compute_parent_model_fingerprint(
    *,
    lineage_id: str,
    store: ModelVersionStore,
    active_manifest: ActiveVersionManifest,
    version_manifest: ModelVersionManifest,
    loaded_baseline: LoadedBaselineArtifacts,
    historical_support_ledger_sha256: str,
) -> ParentModelFingerprintSchema:
    safe_lineage = _validate_safe_lineage_id(lineage_id)
    checkpoint_path, preprocessor_path, calibration_path = resolve_verified_baseline_paths(
        loaded_baseline
    )
    version_dir = store.resolve_version_dir(safe_lineage, active_manifest.active_version_id)
    proto_path = resolve_safe_relative_path(
        version_dir,
        version_manifest.artifacts["prototype_bank"].relative_path,
    )
    active_manifest_path = store.resolve_lineage_dir(safe_lineage) / ACTIVE_MANIFEST_FILENAME
    if not active_manifest_path.is_file() or active_manifest_path.is_symlink():
        raise AppException(
            message=f"Active manifest is missing or invalid for lineage '{safe_lineage}'.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="LINEAGE_ACTIVE_MANIFEST_MISSING",
        )

    checkpoint_sha256, _ = compute_file_sha256(checkpoint_path)
    preprocessor_sha256, _ = compute_file_sha256(preprocessor_path)
    calibration_sha256, _ = compute_file_sha256(calibration_path)
    prototype_bank_sha256, _ = compute_file_sha256(proto_path)
    active_manifest_sha256, _ = compute_file_sha256(active_manifest_path)
    model_config_sha256 = canonical_sha256_json(loaded_baseline.model_config.model_dump(mode="json"))

    core_fields = {
        "experiment_id": loaded_baseline.experiment_id,
        "checkpoint_sha256": checkpoint_sha256,
        "preprocessor_sha256": preprocessor_sha256,
        "model_config_sha256": model_config_sha256,
        "prototype_bank_sha256": prototype_bank_sha256,
        "threshold_calibration_sha256": calibration_sha256,
        "lineage_id": safe_lineage,
        "active_version_id": active_manifest.active_version_id,
        "active_manifest_sha256": active_manifest_sha256,
        "historical_support_ledger_sha256": historical_support_ledger_sha256,
    }
    composite_digest = canonical_sha256_json(core_fields)
    return ParentModelFingerprintSchema(**core_fields, composite_digest=composite_digest)

def _freeze_isolated_bank(bank: PrototypeBank) -> PrototypeBank:
    return PrototypeBank(
        class_names=tuple(bank.class_names),
        prototypes=bank.prototypes.detach().cpu().clone(),
        support_counts=dict(bank.support_counts),
        known_classes=tuple(bank.known_classes),
        novel_classes=tuple(bank.novel_classes),
        embedding_dim=int(bank.embedding_dim),
    )

def _build_stage_a_runtime_bundle(
    *,
    experiment_id: str,
    settings: Settings,
    verify_checksums: bool,
) -> ActiveRuntimeBundle:
    safe_id = _validate_safe_experiment_id(experiment_id)
    experiments_dir = Path(settings.experiments_dir).resolve()
    checkpoints_dir = Path(settings.checkpoints_dir).resolve()

    loaded = load_baseline_artifacts(
        safe_id,
        experiments_dir=experiments_dir,
        checkpoints_dir=checkpoints_dir,
        verify_checksums=verify_checksums,
        device="cpu",
    )

    if loaded.prototype_bank.novel_classes:
        raise AppException(
            message="Stage A baseline prototype bank must not contain novel classes.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INCOMPATIBLE_BASELINE_ARTIFACTS",
        )

    compat_spec, normal_cfg = _build_compat_spec(loaded, safe_id)

    loaded.encoder.eval()
    for param in loaded.encoder.parameters():
        param.requires_grad_(False)

    isolated_bank = _freeze_isolated_bank(loaded.prototype_bank)
    stage_a_proto_path = (loaded.artifacts_dir / PROTOTYPE_BANK_FILENAME).resolve()
    bundle_provenance = compute_runtime_bundle_provenance(
        loaded_baseline=loaded,
        active_bank=isolated_bank,
        lineage_id=None,
        model_version_id=None,
        inference_mode="stage_a",
        active_prototype_bank_path=stage_a_proto_path,
    )

    return ActiveRuntimeBundle(
        experiment_id=safe_id,
        experiment_name=loaded.manifest.experiment_name,
        lineage_id=None,
        active_version_id=None,
        inference_mode="stage_a",
        checksums_verified=verify_checksums,
        baseline=loaded,
        active_bank=isolated_bank,
        normal_label_config=normal_cfg,
        checkpoint_compatibility=compat_spec,
        loaded_at=datetime.now(UTC),
        bundle_provenance=bundle_provenance,
    )

def build_stage_b_runtime_bundle(
    *,
    lineage_id: str,
    settings: Settings,
    expected_experiment_id: str | None = None,
    verify_checksums: bool = True,
) -> tuple[ActiveRuntimeBundle, ModelVersionManifest, ActiveVersionManifest]:
    safe_lineage = _validate_safe_lineage_id(lineage_id)
    versions_dir = Path(settings.model_versions_dir).resolve()
    store = ModelVersionStore(versions_dir)
    lineage_dir = store.resolve_lineage_dir(safe_lineage)
    if not lineage_dir.exists() or not lineage_dir.is_dir():
        raise AppException(
            message=f"Model lineage '{safe_lineage}' does not exist.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="LINEAGE_NOT_FOUND",
        )

    active_manifest = load_active_manifest(store, safe_lineage)
    if active_manifest is None:
        raise AppException(
            message=f"Active manifest is missing for lineage '{safe_lineage}'.",
            status_code=status.HTTP_409_CONFLICT,
            error_code="LINEAGE_ACTIVE_MANIFEST_MISSING",
        )

    active_version_id = active_manifest.active_version_id
    version_dir = store.resolve_version_dir(safe_lineage, active_version_id)
    pre_check = store.verify_directory_integrity(
        version_dir,
        expected_lineage_id=safe_lineage,
        expected_version_id=active_version_id,
        is_staging=False,
    )
    exp_id = _validate_safe_experiment_id(
        pre_check.manifest.encoder_compatibility.encoder_experiment_id
    )
    if expected_experiment_id is not None:
        safe_expected_exp = _validate_safe_experiment_id(expected_experiment_id)
        if exp_id != safe_expected_exp:
            raise AppException(
                message=(
                    f"Lineage '{safe_lineage}' belongs to experiment '{exp_id}', "
                    f"not requested experiment '{safe_expected_exp}'."
                ),
                status_code=status.HTTP_409_CONFLICT,
                error_code="LINEAGE_EXPERIMENT_MISMATCH",
            )

    experiments_dir = Path(settings.experiments_dir).resolve()
    checkpoints_dir = Path(settings.checkpoints_dir).resolve()
    loaded = load_baseline_artifacts(
        exp_id,
        experiments_dir=experiments_dir,
        checkpoints_dir=checkpoints_dir,
        verify_checksums=verify_checksums,
        device="cpu",
    )
    compat_spec, normal_cfg = _build_compat_spec(loaded, exp_id)
    checkpoint_path, _, _ = resolve_verified_baseline_paths(loaded)

    version_manifest, bank = store.load_verified_version(
        safe_lineage,
        active_version_id,
        model_config=loaded.model_config,
        checkpoint_payload=loaded.checkpoint_payload,
        compatibility_spec=compat_spec,
        checkpoint_path=checkpoint_path,
    )

    loaded.encoder.eval()
    for param in loaded.encoder.parameters():
        param.requires_grad_(False)

    isolated_bank = _freeze_isolated_bank(bank)
    inference_mode: Literal["stage_a", "stage_b"] = "stage_b" if isolated_bank.novel_classes else "stage_a"
    stage_b_proto_path = resolve_safe_relative_path(
        version_dir,
        version_manifest.artifacts["prototype_bank"].relative_path,
    )
    bundle_provenance = compute_runtime_bundle_provenance(
        loaded_baseline=loaded,
        active_bank=isolated_bank,
        lineage_id=safe_lineage,
        model_version_id=active_version_id,
        inference_mode=inference_mode,
        active_prototype_bank_path=stage_b_proto_path,
    )

    bundle = ActiveRuntimeBundle(
        experiment_id=exp_id,
        experiment_name=loaded.manifest.experiment_name,
        lineage_id=safe_lineage,
        active_version_id=active_version_id,
        inference_mode=inference_mode,
        checksums_verified=verify_checksums,
        baseline=loaded,
        active_bank=isolated_bank,
        normal_label_config=normal_cfg,
        checkpoint_compatibility=compat_spec,
        loaded_at=datetime.now(UTC),
        bundle_provenance=bundle_provenance,
    )
    return bundle, version_manifest, active_manifest

def bundle_to_status_response(bundle: ActiveRuntimeBundle | None) -> ModelStatusResponse:
    if bundle is None:
        return ModelStatusResponse(status="unloaded")

    cal = bundle.baseline.threshold_calibration
    manifest = bundle.baseline.manifest
    return ModelStatusResponse(
        status="loaded",
        inference_mode=bundle.inference_mode,
        experiment_id=bundle.experiment_id,
        experiment_name=bundle.experiment_name,
        lineage_id=bundle.lineage_id,
        active_version_id=bundle.active_version_id,
        zero_day_protocol=str(manifest.split_provenance.get("zero_day_protocol", "")),
        checkpoint_filename=str(
            manifest.checkpoint_provenance.get("selected_checkpoint_filename", "")
        ),
        threshold=float(cal.threshold),
        inequality=cal.inequality,
        normal_classes=list(cal.normal_classes_resolved),
        known_classes=list(bundle.active_bank.known_classes),
        novel_classes=list(bundle.active_bank.novel_classes),
        withheld_classes=list(manifest.split_provenance.get("withheld_classes") or ()),
        checksums_verified=bundle.checksums_verified,
        loaded_at=bundle.loaded_at,
    )

class ModelLifecycleManager:

    def __init__(self) -> None:
        self._lineage_locks_guard = threading.Lock()
        self._lineage_op_locks: dict[str, threading.Lock] = {}
        self._mutation_lock = threading.Lock()
        self._bundle_lock = threading.RLock()
        self._active_bundle: ActiveRuntimeBundle | None = None
        self._concurrency_lock = threading.Lock()
        self._active_inferences = 0
        self._explanation_concurrency_lock = threading.Lock()
        self._active_explanations = 0

    def get_lineage_operation_lock(self, lineage_id: str) -> threading.Lock:
        safe_lineage = _validate_safe_lineage_id(lineage_id)
        with self._lineage_locks_guard:
            lock = self._lineage_op_locks.get(safe_lineage)
            if lock is None:
                lock = threading.Lock()
                self._lineage_op_locks[safe_lineage] = lock
            return lock

    @contextmanager
    def lineage_operation_guard(self, lineage_id: str) -> Iterator[None]:
        safe_lineage = _validate_safe_lineage_id(lineage_id)
        lock = self.get_lineage_operation_lock(safe_lineage)
        if not lock.acquire(blocking=False):
            raise AppException(
                message=f"Another continual lifecycle operation is already active for lineage '{safe_lineage}'.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="LINEAGE_OPERATION_IN_PROGRESS",
            )
        try:
            yield
        finally:
            lock.release()

    @contextmanager
    def hold_mutation_lock(self) -> Iterator[None]:
        with self._mutation_lock:
            yield

    def swap_active_bundle(self, candidate_bundle: ActiveRuntimeBundle) -> ModelStatusResponse:
        with self._bundle_lock:
            self._active_bundle = candidate_bundle
        logger.info(
            "Activated verified runtime model experiment=%s lineage=%s version=%s mode=%s",
            candidate_bundle.experiment_id,
            candidate_bundle.lineage_id or "",
            candidate_bundle.active_version_id or "",
            candidate_bundle.inference_mode,
        )
        return bundle_to_status_response(candidate_bundle)

    def unload_if_lineage(self, lineage_id: str) -> None:
        with self._bundle_lock:
            if self._active_bundle is not None and self._active_bundle.lineage_id == lineage_id:
                self._active_bundle = None

    @contextmanager
    def acquire_inference_slot(self, max_concurrent: int) -> Iterator[None]:
        limit = max(1, int(max_concurrent))
        with self._concurrency_lock:
            if self._active_inferences >= limit:
                raise AppException(
                    message=(
                        f"CPU inference capacity reached ({self._active_inferences}/{limit} active). "
                        "Retry shortly."
                    ),
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    error_code="INFERENCE_CAPACITY_EXHAUSTED",
                )
            self._active_inferences += 1
        try:
            yield
        finally:
            with self._concurrency_lock:
                self._active_inferences = max(0, self._active_inferences - 1)

    @property
    def active_explanations_count(self) -> int:
        with self._explanation_concurrency_lock:
            return int(self._active_explanations)

    @contextmanager
    def acquire_explanation_slot(self, max_concurrent: int) -> Iterator[None]:
        limit = max(1, int(max_concurrent))
        with self._explanation_concurrency_lock:
            if self._active_explanations >= limit:
                raise AppException(
                    message=(
                        f"CPU SHAP explanation capacity reached ({self._active_explanations}/{limit} active). "
                        "Retry shortly."
                    ),
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    error_code="EXPLANATION_CAPACITY_EXHAUSTED",
                )
            self._active_explanations += 1
        try:
            yield
        finally:
            with self._explanation_concurrency_lock:
                self._active_explanations = max(0, self._active_explanations - 1)

    def get_active_snapshot(self) -> ActiveRuntimeBundle | None:
        with self._bundle_lock:
            return self._active_bundle

    def require_active_snapshot(self) -> ActiveRuntimeBundle:
        snapshot = self.get_active_snapshot()
        if snapshot is None:
            raise AppException(
                message="No verified model bundle is currently loaded.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="MODEL_NOT_LOADED",
            )
        return snapshot

    def get_status(self) -> ModelStatusResponse:
        return bundle_to_status_response(self.get_active_snapshot())

    def load_baseline_model(
        self,
        *,
        experiment_id: str,
        settings: Settings,
        verify_checksums: bool = True,
    ) -> ModelStatusResponse:
        with self._mutation_lock:
            candidate_bundle = _build_stage_a_runtime_bundle(
                experiment_id=experiment_id,
                settings=settings,
                verify_checksums=verify_checksums,
            )
            with self._bundle_lock:
                self._active_bundle = candidate_bundle
            logger.info(
                "Activated verified baseline model experiment=%s mode=%s checksums_verified=%s",
                candidate_bundle.experiment_id,
                candidate_bundle.inference_mode,
                verify_checksums,
            )
            return bundle_to_status_response(candidate_bundle)

    def unload_model(self) -> ModelStatusResponse:
        with self._mutation_lock:
            with self._bundle_lock:
                prev = self._active_bundle
                self._active_bundle = None
            if prev is not None:
                logger.info("Unloaded runtime model experiment=%s", prev.experiment_id)
            return ModelStatusResponse(status="unloaded")

    def load_stage_b_lineage(
        self,
        *,
        lineage_id: str,
        settings: Settings,
        expected_experiment_id: str | None = None,
        verify_checksums: bool = True,
    ) -> ModelStatusResponse:
        safe_lineage = _validate_safe_lineage_id(lineage_id)
        with self.lineage_operation_guard(safe_lineage), self.hold_mutation_lock():
            candidate_bundle, _, _ = build_stage_b_runtime_bundle(
                lineage_id=safe_lineage,
                settings=settings,
                expected_experiment_id=expected_experiment_id,
                verify_checksums=verify_checksums,
            )
            return self.swap_active_bundle(candidate_bundle)

    def load_model(
        self,
        *,
        experiment_id: str | None,
        lineage_id: str | None,
        settings: Settings,
        verify_checksums: bool = True,
    ) -> ModelStatusResponse:
        if lineage_id is not None:
            return self.load_stage_b_lineage(
                lineage_id=lineage_id,
                expected_experiment_id=experiment_id,
                settings=settings,
                verify_checksums=verify_checksums,
            )
        if experiment_id is not None:
            return self.load_baseline_model(
                experiment_id=experiment_id,
                settings=settings,
                verify_checksums=verify_checksums,
            )
        raise AppException(
            message="Either experiment_id or lineage_id must be provided.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_LOAD_REQUEST",
        )

    def load_default_if_configured(self, settings: Settings) -> None:
        default_lineage = (settings.default_model_lineage_id or "").strip()
        default_exp = (settings.default_baseline_experiment_id or "").strip()
        if default_lineage:
            try:
                self.load_stage_b_lineage(
                    lineage_id=default_lineage,
                    expected_experiment_id=default_exp or None,
                    settings=settings,
                    verify_checksums=True,
                )
            except (AppException, OSError, ValueError, RuntimeError) as exc:
                logger.error(
                    "Failed to load default model lineage '%s' during startup; "
                    "server remains unloaded: %s",
                    default_lineage,
                    exc,
                )
            return
        if not default_exp:
            return
        try:
            self.load_baseline_model(
                experiment_id=default_exp,
                settings=settings,
                verify_checksums=True,
            )
        except (AppException, OSError, ValueError, RuntimeError) as exc:
            logger.error(
                "Failed to load default baseline experiment '%s' during startup; "
                "server remains unloaded: %s",
                default_exp,
                exc,
            )

    def list_experiments(self, settings: Settings) -> BaselineExperimentListResponse:
        experiments_root = Path(settings.experiments_dir).resolve()
        if not experiments_root.exists() or not experiments_root.is_dir():
            return BaselineExperimentListResponse(total=0, experiments=[])

        summaries: list[BaselineExperimentSummary] = []
        for entry in sorted(experiments_root.iterdir(), key=lambda p: p.name):
            if entry.is_symlink() or not entry.is_dir() or entry.name.startswith("."):
                continue

            exp_id = entry.name
            manifest_path = entry / ARTIFACTS_DIRNAME / BASELINE_MANIFEST_FILENAME
            if not manifest_path.exists():
                continue
            if manifest_path.is_symlink() or not manifest_path.is_file():
                summaries.append(
                    BaselineExperimentSummary(
                        experiment_id=exp_id,
                        has_valid_manifest=False,
                        error_summary="Baseline manifest path is invalid.",
                    )
                )
                continue

            try:
                resolved_manifest = manifest_path.resolve()
                resolved_exp = entry.resolve()
                if not resolved_manifest.is_relative_to(resolved_exp):
                    raise ValueError("Manifest path escapes experiment directory.")
                raw_payload = json.loads(resolved_manifest.read_text(encoding="utf-8"))
                manifest = BaselineManifest.model_validate(raw_payload)
                cal_summary = manifest.calibration_summary or {}
                split_prov = manifest.split_provenance or {}
                ckpt_prov = manifest.checkpoint_provenance or {}
                known = list(cal_summary.get("calibration_classes") or [])
                if not known:
                    known = list(split_prov.get("known_classes") or [])
                threshold_val = cal_summary.get("threshold")
                summaries.append(
                    BaselineExperimentSummary(
                        experiment_id=manifest.experiment_id,
                        experiment_name=manifest.experiment_name,
                        created_at=manifest.created_at,
                        model_architecture=manifest.model_architecture,
                        zero_day_protocol=(
                            str(split_prov.get("zero_day_protocol"))
                            if split_prov.get("zero_day_protocol") is not None
                            else None
                        ),
                        withheld_classes=list(split_prov.get("withheld_classes") or ()),
                        known_classes=known,
                        threshold=float(threshold_val) if threshold_val is not None else None,
                        checkpoint_filename=(
                            str(ckpt_prov.get("selected_checkpoint_filename"))
                            if ckpt_prov.get("selected_checkpoint_filename") is not None
                            else None
                        ),
                        has_valid_manifest=True,
                        error_summary=None,
                    )
                )
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError, ValueError):
                summaries.append(
                    BaselineExperimentSummary(
                        experiment_id=exp_id,
                        has_valid_manifest=False,
                        error_summary="Corrupt or incompatible baseline manifest.",
                    )
                )

        summaries.sort(key=lambda item: (item.created_at or "", item.experiment_id), reverse=True)
        return BaselineExperimentListResponse(total=len(summaries), experiments=summaries)

def get_model_lifecycle_manager(request: Request) -> ModelLifecycleManager:
    manager = getattr(request.app.state, "model_lifecycle", None)
    if manager is not None:
        return manager
    with _LIFECYCLE_INIT_LOCK:
        manager = getattr(request.app.state, "model_lifecycle", None)
        if manager is None:
            manager = ModelLifecycleManager()
            request.app.state.model_lifecycle = manager
        return manager
