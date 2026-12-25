
from __future__ import annotations

import json
import math
import shutil
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import status
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.core.exceptions import AppException
from app.ml.checkpoint_manager import (
    CHECKPOINT_SCHEMA_VERSION,
    DEFAULT_CHECKPOINTS_DIR,
    CheckpointCompatibilitySpec,
    CheckpointManager,
)
from app.ml.embedding_extractor import load_frozen_encoder
from app.ml.experiment_registry import (
    DEFAULT_EXPERIMENTS_DIR,
    FeatureSchemaMetadata,
    _validate_experiment_id,
)
from app.ml.graph_dataset import (
    GraphFeaturePreprocessor,
    load_graph_preprocessor,
    save_graph_preprocessor,
)
from app.ml.graph_transformer import GraphTransformerConfig, GraphTransformerEncoder
from app.ml.model_version_store import (
    compute_file_sha256,
    load_prototype_bank_artifact,
    save_prototype_bank_artifact,
)
from app.ml.prototype_classifier import PrototypeBank
from app.ml.splits import ZeroDayProtocol
from app.ml.zero_day_detector import ThresholdCalibrationResult

BASELINE_MANIFEST_VERSION = "1.0.0"

ARTIFACTS_DIRNAME = "artifacts"
GRAPH_PREPROCESSOR_FILENAME = "graph_preprocessor.joblib"
PROTOTYPE_BANK_FILENAME = "prototype_bank.pt"
THRESHOLD_CALIBRATION_FILENAME = "threshold_calibration.json"
BASELINE_MANIFEST_FILENAME = "baseline_manifest.json"
_STAGING_PREFIX = ".staging_artifacts_"

class ArtifactFileRef(BaseModel):

    model_config = ConfigDict(extra="forbid")

    filename: str
    sha256: str = Field(min_length=64, max_length=64)
    size_bytes: int = Field(ge=1)

class ThresholdCalibrationArtifact(BaseModel):

    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default=BASELINE_MANIFEST_VERSION)
    experiment_id: str
    threshold: float
    target_false_rejection_rate: float = Field(ge=0.0, lt=1.0)
    actual_val_false_rejection_rate: float = Field(ge=0.0, le=1.0)
    num_calibration_samples: int = Field(ge=1)
    calibration_classes: list[str]
    normal_labels_configured: list[str]
    normal_classes_resolved: list[str]
    inequality: str = Field(default="max_similarity < threshold")
    withheld_classes_excluded: list[str] = Field(default_factory=list)
    calibrated_at: str

    @field_validator("threshold", "target_false_rejection_rate", "actual_val_false_rejection_rate")
    @classmethod
    def _validate_finite_float(cls, value: float) -> float:
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError("Calibration float values must be finite.")
        return fval

    @classmethod
    def from_calibration_result(
        cls,
        *,
        experiment_id: str,
        calibration: ThresholdCalibrationResult,
        normal_labels_configured: tuple[str, ...],
        normal_classes_resolved: tuple[str, ...],
        withheld_classes: tuple[str, ...],
    ) -> ThresholdCalibrationArtifact:
        return cls(
            experiment_id=experiment_id,
            threshold=float(calibration.threshold),
            target_false_rejection_rate=float(calibration.target_false_rejection_rate),
            actual_val_false_rejection_rate=float(calibration.actual_val_false_rejection_rate),
            num_calibration_samples=int(calibration.num_calibration_samples),
            calibration_classes=list(calibration.calibration_classes),
            normal_labels_configured=list(normal_labels_configured),
            normal_classes_resolved=list(normal_classes_resolved),
            inequality=calibration.inequality,
            withheld_classes_excluded=list(withheld_classes),
            calibrated_at=datetime.now(UTC).isoformat(),
        )

class BaselineManifest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    manifest_version: str = Field(default=BASELINE_MANIFEST_VERSION)
    experiment_id: str
    experiment_name: str
    status: Literal["completed"] = "completed"
    created_at: str
    dataset_source: dict[str, Any]
    model_architecture: Literal["GraphTransformerEncoder"] = "GraphTransformerEncoder"
    model_config_data: dict[str, Any]
    feature_schema: dict[str, Any]
    checkpoint_provenance: dict[str, Any]
    training_config: dict[str, Any]
    split_provenance: dict[str, Any]
    window_selection: dict[str, Any]
    reproducibility: dict[str, Any]
    calibration_summary: dict[str, Any]
    evaluation_summary: dict[str, Any]
    artifacts: dict[str, ArtifactFileRef]

@dataclass(frozen=True)
class LoadedBaselineArtifacts:

    experiment_id: str
    artifacts_dir: Path
    checkpoints_dir: Path
    manifest: BaselineManifest
    preprocessor: GraphFeaturePreprocessor
    prototype_bank: PrototypeBank
    threshold_calibration: ThresholdCalibrationArtifact
    model_config: GraphTransformerConfig
    encoder: GraphTransformerEncoder
    checkpoint_payload: dict[str, Any]

def _resolve_experiment_artifacts_dir(experiments_dir: Path, experiment_id: str) -> tuple[Path, Path]:
    safe_id = _validate_experiment_id(experiment_id)
    base = experiments_dir.resolve()
    exp_dir = (base / safe_id).resolve()
    if exp_dir.parent != base or not exp_dir.is_relative_to(base):
        raise AppException(
            message="Experiment directory escapes approved experiments root.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_EXPERIMENT_PATH",
        )
    artifacts_dir = (exp_dir / ARTIFACTS_DIRNAME).resolve()
    if artifacts_dir.parent != exp_dir:
        raise AppException(
            message="Baseline artifacts directory escapes experiment directory.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_EXPERIMENT_PATH",
        )
    return exp_dir, artifacts_dir

def _cross_validate_loaded_components(
    *,
    experiment_id: str,
    manifest: BaselineManifest,
    preprocessor: GraphFeaturePreprocessor,
    prototype_bank: PrototypeBank,
    calibration: ThresholdCalibrationArtifact,
    model_config: GraphTransformerConfig,
) -> None:
    mismatches: list[str] = []

    if manifest.manifest_version != BASELINE_MANIFEST_VERSION:
        mismatches.append(
            f"Unsupported baseline manifest_version '{manifest.manifest_version}' "
            f"(expected '{BASELINE_MANIFEST_VERSION}')."
        )
    if manifest.experiment_id != experiment_id:
        mismatches.append(
            f"Manifest experiment_id '{manifest.experiment_id}' != requested '{experiment_id}'."
        )
    if calibration.experiment_id != experiment_id:
        mismatches.append(
            f"Calibration experiment_id '{calibration.experiment_id}' != '{experiment_id}'."
        )
    if not math.isclose(
        float(calibration.threshold),
        float(manifest.calibration_summary.get("threshold", float("nan"))),
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        mismatches.append("Calibration threshold differs from baseline_manifest.json.")

    feat_schema = FeatureSchemaMetadata.model_validate(manifest.feature_schema)
    if tuple(feat_schema.node_feature_names) != preprocessor.node_feature_names:
        mismatches.append("Preprocessor node_feature_names mismatch manifest feature_schema.")
    if tuple(feat_schema.edge_feature_names) != preprocessor.edge_feature_names:
        mismatches.append("Preprocessor edge_feature_names mismatch manifest feature_schema.")
    if feat_schema.scaler_type != preprocessor.scaler_type:
        mismatches.append("Preprocessor scaler_type mismatch manifest feature_schema.")
    if tuple(feat_schema.protocol_categories) != preprocessor.protocol_categories:
        mismatches.append("Preprocessor protocol_categories mismatch manifest feature_schema.")

    if model_config.node_dim != len(preprocessor.node_feature_names):
        mismatches.append(
            f"model_config.node_dim ({model_config.node_dim}) != preprocessor node feature count ({len(preprocessor.node_feature_names)})."
        )
    if model_config.edge_dim != len(preprocessor.edge_feature_names):
        mismatches.append(
            f"model_config.edge_dim ({model_config.edge_dim}) != preprocessor edge feature count ({len(preprocessor.edge_feature_names)})."
        )
    if prototype_bank.embedding_dim != model_config.embedding_dim:
        mismatches.append(
            f"Prototype bank embedding_dim ({prototype_bank.embedding_dim}) != model_config.embedding_dim ({model_config.embedding_dim})."
        )
    if len(prototype_bank.novel_classes) > 0:
        mismatches.append("Baseline prototype_bank.pt must contain Stage A known classes only.")

    known_set = set(prototype_bank.known_classes)
    if not set(calibration.normal_classes_resolved).issubset(known_set):
        mismatches.append(
            "Calibration normal_classes_resolved are not contained in prototype_bank known_classes."
        )

    if mismatches:
        raise AppException(
            message="; ".join(mismatches),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INCOMPATIBLE_BASELINE_ARTIFACTS",
        )

class BaselineArtifactStore:

    def __init__(
        self,
        *,
        experiments_dir: Path | None = None,
        checkpoints_dir: Path | None = None,
    ) -> None:
        self.experiments_dir = (experiments_dir or DEFAULT_EXPERIMENTS_DIR).resolve()
        self.checkpoints_dir = (checkpoints_dir or DEFAULT_CHECKPOINTS_DIR).resolve()
        self.checkpoint_manager = CheckpointManager(base_dir=self.checkpoints_dir)

    def save_baseline_artifacts(
        self,
        *,
        experiment_id: str,
        experiment_name: str,
        preprocessor: GraphFeaturePreprocessor,
        prototype_bank: PrototypeBank,
        threshold_calibration: ThresholdCalibrationArtifact,
        model_config: GraphTransformerConfig,
        selected_checkpoint_filename: str,
        selected_checkpoint_reason: str,
        best_checkpoint_available: bool,
        last_checkpoint_available: bool,
        best_val_loss: float | None,
        dataset_source: dict[str, Any],
        training_config: dict[str, Any],
        split_provenance: dict[str, Any],
        window_selection: dict[str, Any],
        reproducibility: dict[str, Any],
        evaluation_summary: dict[str, Any],
        overwrite: bool = False,
    ) -> Path:
        exp_dir, final_dir = _resolve_experiment_artifacts_dir(self.experiments_dir, experiment_id)
        if final_dir.exists() and not overwrite:
            raise AppException(
                message=f"Baseline artifacts directory already exists for experiment '{experiment_id}'.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="ARTIFACT_TARGET_EXISTS",
            )

        feature_schema = FeatureSchemaMetadata.from_preprocessor(preprocessor)
        zd_protocol: ZeroDayProtocol = split_provenance["zero_day_protocol"]
        withheld_classes = tuple(split_provenance.get("withheld_classes") or ())
        compat_spec = CheckpointCompatibilitySpec(
            node_feature_names=tuple(feature_schema.node_feature_names),
            edge_feature_names=tuple(feature_schema.edge_feature_names),
            zero_day_protocol=zd_protocol,
            withheld_attack_classes=withheld_classes,
            experiment_id=experiment_id,
        )

        ckpt_path = self.checkpoint_manager.base_dir / experiment_id / selected_checkpoint_filename
        if not ckpt_path.exists():
            raise AppException(
                message=f"Selected encoder checkpoint '{selected_checkpoint_filename}' not found for '{experiment_id}'.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="CHECKPOINT_NOT_FOUND",
            )
        ckpt_payload = self.checkpoint_manager.load_checkpoint(
            experiment_id=experiment_id,
            filename=selected_checkpoint_filename,
            compatibility=compat_spec,
            restore_rng=False,
        )
        ckpt_sha256, ckpt_size = compute_file_sha256(ckpt_path)

        exp_dir.mkdir(parents=True, exist_ok=True)
        staging_dir = (exp_dir / f"{_STAGING_PREFIX}{uuid.uuid4().hex[:12]}").resolve()
        backup_dir = (exp_dir / f".backup_artifacts_{uuid.uuid4().hex[:12]}").resolve()
        staging_dir.mkdir(parents=True, exist_ok=False)

        try:
            prep_path = staging_dir / GRAPH_PREPROCESSOR_FILENAME
            save_graph_preprocessor(preprocessor, prep_path)
            prep_sha, prep_size = compute_file_sha256(prep_path)

            bank_path = staging_dir / PROTOTYPE_BANK_FILENAME
            proto_ref_raw = save_prototype_bank_artifact(
                prototype_bank,
                bank_path,
                relative_path=PROTOTYPE_BANK_FILENAME,
            )

            cal_path = staging_dir / THRESHOLD_CALIBRATION_FILENAME
            cal_path.write_text(
                json.dumps(threshold_calibration.model_dump(mode="json"), indent=2, sort_keys=True),
                encoding="utf-8",
            )
            cal_sha, cal_size = compute_file_sha256(cal_path)

            calibration_summary = {
                "threshold": threshold_calibration.threshold,
                "target_false_rejection_rate": threshold_calibration.target_false_rejection_rate,
                "actual_val_false_rejection_rate": threshold_calibration.actual_val_false_rejection_rate,
                "num_calibration_samples": threshold_calibration.num_calibration_samples,
                "calibration_classes": list(threshold_calibration.calibration_classes),
                "normal_classes_resolved": list(threshold_calibration.normal_classes_resolved),
                "inequality": threshold_calibration.inequality,
            }

            checkpoint_provenance = {
                "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
                "selected_checkpoint_filename": selected_checkpoint_filename,
                "selected_checkpoint_sha256": ckpt_sha256,
                "selected_checkpoint_size_bytes": ckpt_size,
                "selected_checkpoint_reason": selected_checkpoint_reason,
                "best_checkpoint_available": bool(best_checkpoint_available),
                "last_checkpoint_available": bool(last_checkpoint_available),
                "checkpoint_epoch": int(ckpt_payload["epoch"]),
                "checkpoint_global_step": int(ckpt_payload["global_step"]),
                "best_val_loss": best_val_loss,
            }

            manifest = BaselineManifest(
                experiment_id=experiment_id,
                experiment_name=experiment_name,
                created_at=datetime.now(UTC).isoformat(),
                dataset_source=dict(dataset_source),
                model_config_data=model_config.model_dump(mode="json"),
                feature_schema=feature_schema.model_dump(mode="json"),
                checkpoint_provenance=checkpoint_provenance,
                training_config=dict(training_config),
                split_provenance=dict(split_provenance),
                window_selection=dict(window_selection),
                reproducibility=dict(reproducibility),
                calibration_summary=calibration_summary,
                evaluation_summary=dict(evaluation_summary),
                artifacts={
                    "graph_preprocessor": ArtifactFileRef(
                        filename=GRAPH_PREPROCESSOR_FILENAME,
                        sha256=prep_sha,
                        size_bytes=prep_size,
                    ),
                    "prototype_bank": ArtifactFileRef(
                        filename=PROTOTYPE_BANK_FILENAME,
                        sha256=proto_ref_raw.sha256,
                        size_bytes=proto_ref_raw.size_bytes,
                    ),
                    "threshold_calibration": ArtifactFileRef(
                        filename=THRESHOLD_CALIBRATION_FILENAME,
                        sha256=cal_sha,
                        size_bytes=cal_size,
                    ),
                },
            )

            manifest_path = staging_dir / BASELINE_MANIFEST_FILENAME
            manifest_path.write_text(
                json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True),
                encoding="utf-8",
            )

            self._load_and_verify_from_dir(
                experiment_id=experiment_id,
                artifacts_dir=staging_dir,
                verify_checksums=True,
                device="cpu",
            )

            moved_existing = False
            if overwrite and final_dir.exists():
                final_dir.replace(backup_dir)
                moved_existing = True

            try:
                if final_dir.exists():
                    raise AppException(
                        message=f"Baseline artifacts directory already exists for experiment '{experiment_id}'.",
                        status_code=status.HTTP_409_CONFLICT,
                        error_code="ARTIFACT_TARGET_EXISTS",
                    )
                staging_dir.replace(final_dir)
            except Exception:
                if moved_existing and backup_dir.exists() and not final_dir.exists():
                    backup_dir.replace(final_dir)
                raise

            if moved_existing and backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)

            return final_dir
        except Exception:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    def load_baseline_artifacts(
        self,
        experiment_id: str,
        *,
        expected_zero_day_protocol: ZeroDayProtocol | None = None,
        verify_checksums: bool = True,
        device: str = "cpu",
    ) -> LoadedBaselineArtifacts:
        _, final_dir = _resolve_experiment_artifacts_dir(self.experiments_dir, experiment_id)
        if not final_dir.exists() or not final_dir.is_dir():
            raise AppException(
                message=f"Baseline artifacts directory not found for experiment '{experiment_id}'.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="MISSING_BASELINE_ARTIFACT",
            )
        return self._load_and_verify_from_dir(
            experiment_id=experiment_id,
            artifacts_dir=final_dir,
            expected_zero_day_protocol=expected_zero_day_protocol,
            verify_checksums=verify_checksums,
            device=device,
        )

    def _load_and_verify_from_dir(
        self,
        *,
        experiment_id: str,
        artifacts_dir: Path,
        expected_zero_day_protocol: ZeroDayProtocol | None = None,
        verify_checksums: bool = True,
        device: str = "cpu",
    ) -> LoadedBaselineArtifacts:
        manifest_path = artifacts_dir / BASELINE_MANIFEST_FILENAME
        if not manifest_path.exists():
            raise AppException(
                message=f"Missing {BASELINE_MANIFEST_FILENAME} for experiment '{experiment_id}'.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="MISSING_BASELINE_ARTIFACT",
            )
        try:
            manifest = BaselineManifest.model_validate(
                json.loads(manifest_path.read_text(encoding="utf-8"))
            )
        except (OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise AppException(
                message=f"Corrupt or invalid {BASELINE_MANIFEST_FILENAME}: {exc}",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="CORRUPT_BASELINE_MANIFEST",
            ) from exc

        expected_files = {
            "graph_preprocessor": GRAPH_PREPROCESSOR_FILENAME,
            "prototype_bank": PROTOTYPE_BANK_FILENAME,
            "threshold_calibration": THRESHOLD_CALIBRATION_FILENAME,
        }
        for key, expected_name in expected_files.items():
            ref = manifest.artifacts.get(key)
            if ref is None or ref.filename != expected_name:
                raise AppException(
                    message=f"Manifest missing valid artifact reference for '{key}'.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="CORRUPT_BASELINE_MANIFEST",
                )
            file_path = (artifacts_dir / ref.filename).resolve()
            if file_path.parent != artifacts_dir.resolve() or not file_path.exists():
                raise AppException(
                    message=f"Required baseline artifact '{ref.filename}' is missing.",
                    status_code=status.HTTP_404_NOT_FOUND,
                    error_code="MISSING_BASELINE_ARTIFACT",
                )
            if verify_checksums:
                actual_sha, actual_size = compute_file_sha256(file_path)
                if actual_sha != ref.sha256 or actual_size != ref.size_bytes:
                    raise AppException(
                        message=f"Checksum or size mismatch for artifact '{ref.filename}'.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="ARTIFACT_CHECKSUM_MISMATCH",
                    )

        preprocessor = load_graph_preprocessor(artifacts_dir / GRAPH_PREPROCESSOR_FILENAME)
        prototype_bank = load_prototype_bank_artifact(artifacts_dir / PROTOTYPE_BANK_FILENAME)

        cal_path = artifacts_dir / THRESHOLD_CALIBRATION_FILENAME
        try:
            calibration = ThresholdCalibrationArtifact.model_validate(
                json.loads(cal_path.read_text(encoding="utf-8"))
            )
        except (OSError, json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise AppException(
                message=f"Corrupt {THRESHOLD_CALIBRATION_FILENAME}: {exc}",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="CORRUPT_CALIBRATION_ARTIFACT",
            ) from exc

        try:
            model_config = GraphTransformerConfig.model_validate(manifest.model_config_data)
        except (ValidationError, ValueError) as exc:
            raise AppException(
                message=f"Invalid model_config_data in manifest: {exc}",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="CORRUPT_BASELINE_MANIFEST",
            ) from exc

        _cross_validate_loaded_components(
            experiment_id=experiment_id,
            manifest=manifest,
            preprocessor=preprocessor,
            prototype_bank=prototype_bank,
            calibration=calibration,
            model_config=model_config,
        )

        zd_protocol: ZeroDayProtocol = manifest.split_provenance["zero_day_protocol"]
        if expected_zero_day_protocol is not None and zd_protocol != expected_zero_day_protocol:
            raise AppException(
                message=(
                    f"Loaded baseline uses zero_day_protocol '{zd_protocol}', "
                    f"expected '{expected_zero_day_protocol}'."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INCOMPATIBLE_BASELINE_ARTIFACTS",
            )

        withheld_classes = tuple(manifest.split_provenance.get("withheld_classes") or ())
        ckpt_prov = manifest.checkpoint_provenance
        ckpt_filename = str(ckpt_prov.get("selected_checkpoint_filename") or "")
        if not ckpt_filename:
            raise AppException(
                message="Manifest checkpoint_provenance missing selected_checkpoint_filename.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="CORRUPT_BASELINE_MANIFEST",
            )
        ckpt_path = self.checkpoint_manager.base_dir / experiment_id / ckpt_filename
        if not ckpt_path.exists():
            raise AppException(
                message=f"Selected encoder checkpoint '{ckpt_filename}' is missing for '{experiment_id}'.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="CHECKPOINT_NOT_FOUND",
            )
        if verify_checksums:
            actual_ckpt_sha, _ = compute_file_sha256(ckpt_path)
            if actual_ckpt_sha != ckpt_prov.get("selected_checkpoint_sha256"):
                raise AppException(
                    message=f"Checksum mismatch for selected checkpoint '{ckpt_filename}'.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="ARTIFACT_CHECKSUM_MISMATCH",
                )

        compat_spec = CheckpointCompatibilitySpec(
            node_feature_names=preprocessor.node_feature_names,
            edge_feature_names=preprocessor.edge_feature_names,
            zero_day_protocol=zd_protocol,
            withheld_attack_classes=withheld_classes,
            experiment_id=experiment_id,
        )
        encoder, ckpt_payload = load_frozen_encoder(
            checkpoint_manager=self.checkpoint_manager,
            experiment_id=experiment_id,
            filename=ckpt_filename,
            model_config=model_config,
            compatibility=compat_spec,
            device=device,
        )
        if (
            int(ckpt_payload["epoch"]) != int(ckpt_prov.get("checkpoint_epoch", -1))
            or int(ckpt_payload["global_step"]) != int(ckpt_prov.get("checkpoint_global_step", -1))
        ):
            raise AppException(
                message="Selected checkpoint epoch/global_step does not match baseline_manifest.json.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INCOMPATIBLE_BASELINE_ARTIFACTS",
            )

        return LoadedBaselineArtifacts(
            experiment_id=experiment_id,
            artifacts_dir=artifacts_dir,
            checkpoints_dir=self.checkpoint_manager.base_dir / experiment_id,
            manifest=manifest,
            preprocessor=preprocessor,
            prototype_bank=prototype_bank,
            threshold_calibration=calibration,
            model_config=model_config,
            encoder=encoder,
            checkpoint_payload=ckpt_payload,
        )

def save_baseline_artifacts(**kwargs: Any) -> Path:
    experiments_dir = kwargs.pop("experiments_dir", None)
    checkpoints_dir = kwargs.pop("checkpoints_dir", None)
    store = BaselineArtifactStore(
        experiments_dir=experiments_dir,
        checkpoints_dir=checkpoints_dir,
    )
    return store.save_baseline_artifacts(**kwargs)

def load_baseline_artifacts(
    experiment_id: str,
    *,
    experiments_dir: Path | None = None,
    checkpoints_dir: Path | None = None,
    expected_zero_day_protocol: ZeroDayProtocol | None = None,
    verify_checksums: bool = True,
    device: str = "cpu",
) -> LoadedBaselineArtifacts:
    store = BaselineArtifactStore(
        experiments_dir=experiments_dir,
        checkpoints_dir=checkpoints_dir,
    )
    return store.load_baseline_artifacts(
        experiment_id,
        expected_zero_day_protocol=expected_zero_day_protocol,
        verify_checksums=verify_checksums,
        device=device,
    )
