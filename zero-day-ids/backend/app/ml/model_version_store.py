
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import torch
from fastapi import status
from pydantic import ValidationError

from app.core.config import PROJECT_ROOT
from app.core.exceptions import AppException
from app.ml.checkpoint_manager import (
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointCompatibilitySpec,
)
from app.ml.continual_contracts import (
    SAFE_LINEAGE_ID_REGEX,
    ApprovalMetadata,
    ArtifactFileReference,
    EncoderCompatibilityMetadata,
    ModelLineageMetadata,
    ModelVersionManifest,
    PrototypeBankMetadata,
    RegisteredClassEntry,
    RegressionEvaluationReference,
    VersionMetadata,
    format_version_id,
    parse_version_id,
)
from app.ml.forgetting_evaluator import VersionRegressionReport
from app.ml.graph_transformer import GraphTransformerConfig
from app.ml.prototype_classifier import PrototypeBank

DEFAULT_VERSIONS_DIR = PROJECT_ROOT / "models" / "versions"
VERSION_MANIFEST_FILENAME = "version_manifest.json"
PROTOTYPE_BANK_FILENAME = "prototype_bank.pt"
REGRESSION_REPORT_FILENAME = "regression_report.json"
STAGING_DIR_PREFIX = ".staging_"

_SAFE_STAGING_ID_REGEX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_HASH_CHUNK_BYTES = 65_536

@dataclass(frozen=True)
class VersionArtifactCheckResult:

    target_dir: Path
    lineage_id: str
    version_id: str | None
    manifest: ModelVersionManifest
    verified_artifacts: tuple[str, ...]
    verified_prototype_metadata: bool

@dataclass(frozen=True)
class StagingCleanupResult:

    lineage_id: str
    removed_staging_dirs: tuple[str, ...]
    skipped_staging_dirs: tuple[str, ...]

@dataclass(frozen=True)
class EncoderCompatibilityCheckResult:

    compatible: bool
    mismatch_reasons: tuple[str, ...]

def validate_lineage_id(lineage_id: str) -> str:
    if (
        not isinstance(lineage_id, str)
        or not lineage_id
        or lineage_id.startswith(".")
        or ".." in lineage_id
        or "/" in lineage_id
        or "\\" in lineage_id
        or "\x00" in lineage_id
        or SAFE_LINEAGE_ID_REGEX.fullmatch(lineage_id) is None
    ):
        raise AppException(
            message="Invalid lineage_id format.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_VERSION_PATH",
        )
    return lineage_id

def validate_version_id(version_id: str) -> int:
    if (
        not isinstance(version_id, str)
        or not version_id
        or "/" in version_id
        or "\\" in version_id
        or ".." in version_id
        or "\x00" in version_id
    ):
        raise AppException(
            message="Invalid version_id format.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_VERSION_PATH",
        )
    try:
        return parse_version_id(version_id)
    except ValueError as exc:
        raise AppException(
            message=str(exc),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_VERSION_PATH",
        ) from exc

def validate_staging_id(staging_id: str) -> str:
    if (
        not isinstance(staging_id, str)
        or not staging_id
        or ".." in staging_id
        or "/" in staging_id
        or "\\" in staging_id
        or "\x00" in staging_id
        or _SAFE_STAGING_ID_REGEX.fullmatch(staging_id) is None
    ):
        raise AppException(
            message="Invalid staging_id format.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_VERSION_PATH",
        )
    return staging_id

def resolve_safe_relative_path(base_dir: Path, relative_path: str) -> Path:
    if (
        not isinstance(relative_path, str)
        or not relative_path.strip()
        or "\x00" in relative_path
        or relative_path.startswith(("/", "\\"))
        or ":" in relative_path
        or "\\" in relative_path
    ):
        raise AppException(
            message=f"Unsafe relative artifact path '{relative_path}'.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_VERSION_PATH",
        )

    posix = PurePosixPath(relative_path)
    if posix.is_absolute() or any(part in ("", ".", "..") for part in posix.parts):
        raise AppException(
            message=f"Path traversal segment detected in artifact path '{relative_path}'.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_VERSION_PATH",
        )

    resolved_base = base_dir.resolve()
    candidate = resolved_base.joinpath(*posix.parts)
    if candidate.is_symlink():
        resolved_target = candidate.resolve()
        if not resolved_target.is_relative_to(resolved_base):
            raise AppException(
                message=f"Artifact symlink '{relative_path}' escapes version directory.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_VERSION_PATH",
            )
        candidate = resolved_target
    else:
        candidate = candidate.resolve()

    if candidate == resolved_base or not candidate.is_relative_to(resolved_base):
        raise AppException(
            message=f"Artifact path '{relative_path}' escapes target directory.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_VERSION_PATH",
        )
    return candidate

def compute_file_sha256(file_path: Path) -> tuple[str, int]:
    if not file_path.exists() or not file_path.is_file():
        raise AppException(
            message=f"Artifact file does not exist: '{file_path.name}'.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="MISSING_VERSION_ARTIFACT",
        )

    hasher = hashlib.sha256()
    total_bytes = 0
    try:
        with file_path.open("rb") as handle:
            while True:
                chunk = handle.read(_HASH_CHUNK_BYTES)
                if not chunk:
                    break
                hasher.update(chunk)
                total_bytes += len(chunk)
    except OSError as exc:
        raise AppException(
            message=f"Failed to read artifact '{file_path.name}' for hashing: {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_VERSION_ARTIFACT",
        ) from exc
    return hasher.hexdigest(), total_bytes

def save_prototype_bank_artifact(
    bank: PrototypeBank,
    target_path: Path,
    *,
    relative_path: str = PROTOTYPE_BANK_FILENAME,
) -> ArtifactFileReference:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "class_names": list(bank.class_names),
        "prototypes": bank.prototypes.detach().cpu().to(dtype=torch.float32).clone(),
        "support_counts": {str(k): int(v) for k, v in bank.support_counts.items()},
        "known_classes": list(bank.known_classes),
        "novel_classes": list(bank.novel_classes),
        "embedding_dim": int(bank.embedding_dim),
    }
    torch.save(payload, target_path)
    sha256, size_bytes = compute_file_sha256(target_path)
    return ArtifactFileReference(
        relative_path=relative_path,
        sha256=sha256,
        size_bytes=size_bytes,
        artifact_type="prototype_bank",
        required=True,
    )

def load_prototype_bank_artifact(artifact_path: Path) -> PrototypeBank:
    if not artifact_path.exists() or not artifact_path.is_file():
        raise AppException(
            message=f"Missing prototype bank artifact '{artifact_path.name}'.",
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="MISSING_VERSION_ARTIFACT",
        )

    try:
        payload = torch.load(artifact_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise AppException(
            message=f"Prototype bank artifact '{artifact_path.name}' is corrupt or unreadable: {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_VERSION_ARTIFACT",
        ) from exc

    required_keys = {
        "class_names",
        "prototypes",
        "support_counts",
        "known_classes",
        "novel_classes",
        "embedding_dim",
    }
    if not isinstance(payload, dict) or not required_keys.issubset(payload.keys()):
        raise AppException(
            message="Prototype bank artifact payload is missing required fields.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_VERSION_ARTIFACT",
        )

    try:
        class_names = tuple(str(x) for x in payload["class_names"])
        known_classes = tuple(str(x) for x in payload["known_classes"])
        novel_classes = tuple(str(x) for x in payload["novel_classes"])
        embedding_dim = int(payload["embedding_dim"])
        support_counts = {str(k): int(v) for k, v in dict(payload["support_counts"]).items()}
        prototypes = payload["prototypes"]
    except (TypeError, ValueError) as exc:
        raise AppException(
            message=f"Prototype bank artifact contains malformed fields: {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_VERSION_ARTIFACT",
        ) from exc

    if (
        not isinstance(prototypes, torch.Tensor)
        or prototypes.ndim != 2
        or int(prototypes.shape[0]) != len(class_names)
        or int(prototypes.shape[1]) != embedding_dim
        or not torch.isfinite(prototypes).all()
    ):
        raise AppException(
            message="Prototype bank tensor shape or finite-value check failed.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="CORRUPT_VERSION_ARTIFACT",
        )

    return PrototypeBank(
        class_names=class_names,
        prototypes=prototypes.detach().cpu().to(dtype=torch.float32).clone(),
        support_counts=support_counts,
        known_classes=known_classes,
        novel_classes=novel_classes,
        embedding_dim=embedding_dim,
    )

def _serialize_regression_report(
    report: VersionRegressionReport | dict[str, Any],
) -> dict[str, Any]:
    if dataclasses.is_dataclass(report) and not isinstance(report, type):
        return dataclasses.asdict(report)
    if isinstance(report, dict):
        return dict(report)
    raise AppException(
        message="Regression report payload must be a VersionRegressionReport or dict.",
        status_code=status.HTTP_400_BAD_REQUEST,
        error_code="INVALID_VERSION_MANIFEST",
    )

def _validate_prototype_metadata_matches_bank(
    manifest_meta: PrototypeBankMetadata,
    loaded_bank: PrototypeBank,
) -> None:
    mismatches: list[str] = []
    if manifest_meta.embedding_dim != loaded_bank.embedding_dim:
        mismatches.append(
            f"embedding_dim mismatch (manifest={manifest_meta.embedding_dim}, artifact={loaded_bank.embedding_dim})"
        )
    if manifest_meta.num_classes != len(loaded_bank.class_names):
        mismatches.append(
            f"num_classes mismatch (manifest={manifest_meta.num_classes}, artifact={len(loaded_bank.class_names)})"
        )
    if manifest_meta.class_names != loaded_bank.class_names:
        mismatches.append("class_names order or membership does not match loaded prototype_bank.pt")
    if manifest_meta.known_classes != loaded_bank.known_classes:
        mismatches.append("known_classes does not match loaded prototype_bank.pt")
    if manifest_meta.novel_classes != loaded_bank.novel_classes:
        mismatches.append("novel_classes does not match loaded prototype_bank.pt")
    if manifest_meta.support_counts != loaded_bank.support_counts:
        mismatches.append("support_counts does not match loaded prototype_bank.pt")

    if mismatches:
        raise AppException(
            message="; ".join(mismatches),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="PROTOTYPE_METADATA_MISMATCH",
        )

def validate_encoder_compatibility(
    manifest_compat: EncoderCompatibilityMetadata,
    *,
    model_config: GraphTransformerConfig | None = None,
    checkpoint_payload: dict[str, Any] | None = None,
    compatibility_spec: CheckpointCompatibilitySpec | None = None,
    checkpoint_path: Path | None = None,
    expected_prototype_embedding_dim: int | None = None,
) -> EncoderCompatibilityCheckResult:
    mismatches: list[str] = []

    if manifest_compat.checkpoint_schema_version != CHECKPOINT_SCHEMA_VERSION:
        mismatches.append(
            f"checkpoint_schema_version '{manifest_compat.checkpoint_schema_version}' != '{CHECKPOINT_SCHEMA_VERSION}'"
        )
    if manifest_compat.frozen is not True:
        mismatches.append("Encoder must be frozen in M3.4 continual learning.")
    if manifest_compat.model_architecture != "GraphTransformerEncoder":
        mismatches.append(f"Unsupported model_architecture '{manifest_compat.model_architecture}'.")

    if (
        expected_prototype_embedding_dim is not None
        and manifest_compat.embedding_dim != expected_prototype_embedding_dim
    ):
        mismatches.append(
            f"encoder embedding_dim ({manifest_compat.embedding_dim}) != prototype embedding_dim ({expected_prototype_embedding_dim})"
        )

    if model_config is not None:
        arch_pairs = (
            ("node_dim", manifest_compat.node_dim, int(model_config.node_dim)),
            ("edge_dim", manifest_compat.edge_dim, int(model_config.edge_dim)),
            ("embedding_dim", manifest_compat.embedding_dim, int(model_config.embedding_dim)),
            ("hidden_dim", manifest_compat.hidden_dim, int(model_config.hidden_dim)),
            ("edge_hidden_dim", manifest_compat.edge_hidden_dim, int(model_config.edge_hidden_dim)),
            ("proj_dim", manifest_compat.proj_dim, int(model_config.proj_dim)),
            ("num_layers", manifest_compat.num_layers, int(model_config.num_layers)),
            ("heads", manifest_compat.heads, int(model_config.heads)),
        )
        for field_name, m_val, c_val in arch_pairs:
            if m_val != c_val:
                mismatches.append(f"model_config.{field_name} mismatch (manifest={m_val}, actual={c_val})")

    if compatibility_spec is not None:
        if (
            compatibility_spec.experiment_id is not None
            and manifest_compat.encoder_experiment_id != compatibility_spec.experiment_id
        ):
            mismatches.append(
                f"encoder_experiment_id mismatch (manifest={manifest_compat.encoder_experiment_id}, expected={compatibility_spec.experiment_id})"
            )
        if manifest_compat.node_feature_names != compatibility_spec.node_feature_names:
            mismatches.append("node_feature_names mismatch against CheckpointCompatibilitySpec.")
        if manifest_compat.edge_feature_names != compatibility_spec.edge_feature_names:
            mismatches.append("edge_feature_names mismatch against CheckpointCompatibilitySpec.")
        if manifest_compat.zero_day_protocol != compatibility_spec.zero_day_protocol:
            mismatches.append(
                f"zero_day_protocol mismatch (manifest={manifest_compat.zero_day_protocol}, expected={compatibility_spec.zero_day_protocol})"
            )
        if manifest_compat.withheld_attack_classes != tuple(compatibility_spec.withheld_attack_classes):
            mismatches.append("withheld_attack_classes mismatch against CheckpointCompatibilitySpec.")

    if checkpoint_payload is not None:
        if checkpoint_payload.get("schema_version") != manifest_compat.checkpoint_schema_version:
            mismatches.append("checkpoint_payload schema_version mismatch.")
        if str(checkpoint_payload.get("experiment_id") or "") != manifest_compat.encoder_experiment_id:
            mismatches.append("checkpoint_payload experiment_id mismatch.")

        f_schema = checkpoint_payload.get("feature_schema") or {}
        if tuple(f_schema.get("node_feature_names") or ()) != manifest_compat.node_feature_names:
            mismatches.append("checkpoint_payload node_feature_names mismatch.")
        if tuple(f_schema.get("edge_feature_names") or ()) != manifest_compat.edge_feature_names:
            mismatches.append("checkpoint_payload edge_feature_names mismatch.")
        if int(f_schema.get("node_dim", -1)) != manifest_compat.node_dim:
            mismatches.append("checkpoint_payload node_dim mismatch.")
        if int(f_schema.get("edge_dim", -1)) != manifest_compat.edge_dim:
            mismatches.append("checkpoint_payload edge_dim mismatch.")

        split_meta = checkpoint_payload.get("split_metadata") or {}
        if split_meta.get("zero_day_protocol") != manifest_compat.zero_day_protocol:
            mismatches.append("checkpoint_payload zero_day_protocol mismatch.")
        if tuple(split_meta.get("withheld_attack_classes") or ()) != manifest_compat.withheld_attack_classes:
            mismatches.append("checkpoint_payload withheld_attack_classes mismatch.")

    if checkpoint_path is not None:
        if not checkpoint_path.exists() or not checkpoint_path.is_file():
            mismatches.append(f"Checkpoint file does not exist: '{checkpoint_path.name}'.")
        else:
            if checkpoint_path.name != manifest_compat.checkpoint_filename:
                mismatches.append(
                    f"checkpoint_filename mismatch (manifest={manifest_compat.checkpoint_filename}, path={checkpoint_path.name})"
                )
            if manifest_compat.checkpoint_sha256 is not None:
                actual_sha, _ = compute_file_sha256(checkpoint_path)
                if actual_sha != manifest_compat.checkpoint_sha256:
                    mismatches.append("checkpoint_sha256 does not match checkpoint file on disk.")

    if mismatches:
        raise AppException(
            message="; ".join(mismatches),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INCOMPATIBLE_ENCODER",
        )

    return EncoderCompatibilityCheckResult(compatible=True, mismatch_reasons=())

class ModelVersionStore:

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = (base_dir or DEFAULT_VERSIONS_DIR).resolve()

    def resolve_lineage_dir(self, lineage_id: str) -> Path:
        safe_lineage = validate_lineage_id(lineage_id)
        candidate = (self.base_dir / safe_lineage).resolve()
        if candidate.parent != self.base_dir or not candidate.is_relative_to(self.base_dir):
            raise AppException(
                message="Lineage directory escapes versions root.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_VERSION_PATH",
            )
        return candidate

    def resolve_version_dir(self, lineage_id: str, version_id: str) -> Path:
        lineage_path = self.resolve_lineage_dir(lineage_id)
        validate_version_id(version_id)
        candidate = (lineage_path / version_id).resolve()
        if candidate.parent != lineage_path or not candidate.is_relative_to(lineage_path):
            raise AppException(
                message="Version directory escapes lineage directory.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_VERSION_PATH",
            )
        return candidate

    def resolve_staging_dir(self, lineage_id: str, staging_id: str) -> Path:
        lineage_path = self.resolve_lineage_dir(lineage_id)
        safe_staging = validate_staging_id(staging_id)
        dirname = f"{STAGING_DIR_PREFIX}{safe_staging}"
        candidate = (lineage_path / dirname).resolve()
        if candidate.parent != lineage_path or not candidate.is_relative_to(lineage_path):
            raise AppException(
                message="Staging directory escapes lineage directory.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_VERSION_PATH",
            )
        return candidate

    def list_versions(self, lineage_id: str) -> tuple[str, ...]:
        lineage_path = self.resolve_lineage_dir(lineage_id)
        if not lineage_path.exists():
            return ()

        numbered: list[tuple[int, str]] = []
        for entry in lineage_path.iterdir():
            if not entry.is_dir():
                continue
            if entry.name.startswith(STAGING_DIR_PREFIX) or entry.name.startswith("."):
                continue
            try:
                num = parse_version_id(entry.name)
            except ValueError:
                continue
            numbered.append((num, entry.name))

        numbered.sort(key=lambda item: item[0])
        return tuple(name for _, name in numbered)

    def next_version_id(self, lineage_id: str) -> str:
        existing = self.list_versions(lineage_id)
        if not existing:
            return format_version_id(1)
        max_num = max(parse_version_id(v_id) for v_id in existing)
        return format_version_id(max_num + 1)

    def ensure_version_slot_available(self, lineage_id: str, version_id: str) -> Path:
        target = self.resolve_version_dir(lineage_id, version_id)
        if target.exists():
            raise AppException(
                message=f"Immutable version '{version_id}' already exists in lineage '{lineage_id}'.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="VERSION_ALREADY_EXISTS",
            )
        return target

    def _reserve_version_dir(self, lineage_id: str, version_id: str) -> Path:
        version_path = self.ensure_version_slot_available(lineage_id, version_id)
        version_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            version_path.mkdir(parents=False, exist_ok=False)
        except FileExistsError as exc:
            raise AppException(
                message=f"Immutable version '{version_id}' already exists in lineage '{lineage_id}'.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="VERSION_ALREADY_EXISTS",
            ) from exc
        return version_path

    def write_immutable_version(
        self,
        *,
        manifest: ModelVersionManifest,
        prototype_bank: PrototypeBank,
        regression_report_payload: VersionRegressionReport | dict[str, Any] | None = None,
    ) -> Path:
        lineage_id = manifest.lineage.lineage_id
        version_id = manifest.version.version_id

        _validate_prototype_metadata_matches_bank(manifest.prototype_bank, prototype_bank)
        version_path = self._reserve_version_dir(lineage_id, version_id)

        try:
            proto_ref = manifest.artifacts["prototype_bank"]
            proto_path = resolve_safe_relative_path(version_path, proto_ref.relative_path)
            actual_proto_ref = save_prototype_bank_artifact(
                prototype_bank,
                proto_path,
                relative_path=proto_ref.relative_path,
            )
            if (
                actual_proto_ref.sha256 != proto_ref.sha256
                or actual_proto_ref.size_bytes != proto_ref.size_bytes
            ):
                raise AppException(
                    message="Written prototype_bank artifact hash does not match manifest reference.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="ARTIFACT_INTEGRITY_MISMATCH",
                )

            report_rel = manifest.regression_evaluation.report_artifact_path
            if report_rel is not None:
                if regression_report_payload is None:
                    raise AppException(
                        message=f"Manifest declares report artifact '{report_rel}', but no payload was provided.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code="MISSING_VERSION_ARTIFACT",
                    )
                report_path = resolve_safe_relative_path(version_path, report_rel)
                report_path.parent.mkdir(parents=True, exist_ok=True)
                serialized = _serialize_regression_report(regression_report_payload)
                report_path.write_text(json.dumps(serialized, indent=2, sort_keys=True), encoding="utf-8")

            manifest_path = version_path / VERSION_MANIFEST_FILENAME
            manifest_path.write_text(manifest.to_canonical_json(), encoding="utf-8")

            self.verify_directory_integrity(
                version_path,
                expected_lineage_id=lineage_id,
                expected_version_id=version_id,
                is_staging=False,
            )
        except Exception:
            if version_path.exists():
                shutil.rmtree(version_path, ignore_errors=True)
            raise

        return version_path

    def list_staging_dirs(self, lineage_id: str) -> tuple[str, ...]:
        lineage_path = self.resolve_lineage_dir(lineage_id)
        if not lineage_path.exists():
            return ()
        return tuple(
            sorted(
                entry.name[len(STAGING_DIR_PREFIX) :]
                for entry in lineage_path.iterdir()
                if entry.is_dir() and entry.name.startswith(STAGING_DIR_PREFIX)
            )
        )

    def create_staging_dir(self, lineage_id: str, staging_id: str | None = None) -> tuple[str, Path]:
        resolved_id = staging_id if staging_id is not None else f"cand_{uuid.uuid4().hex[:12]}"
        target = self.resolve_staging_dir(lineage_id, resolved_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            target.mkdir(parents=False, exist_ok=False)
        except FileExistsError as exc:
            raise AppException(
                message=f"Staging directory '{target.name}' already exists in lineage '{lineage_id}'.",
                status_code=status.HTTP_409_CONFLICT,
                error_code="STAGING_COLLISION",
            ) from exc
        return resolved_id, target

    @staticmethod
    def _populate_directory_from_components(
        *,
        target_dir: Path,
        lineage: ModelLineageMetadata,
        version: VersionMetadata,
        encoder_compatibility: EncoderCompatibilityMetadata,
        prototype_bank: PrototypeBank,
        approval: ApprovalMetadata,
        regression_evaluation: RegressionEvaluationReference,
        regression_report_payload: VersionRegressionReport | dict[str, Any] | None = None,
        class_registry: tuple[RegisteredClassEntry, ...] | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> ModelVersionManifest:
        proto_ref = save_prototype_bank_artifact(
            prototype_bank,
            target_dir / PROTOTYPE_BANK_FILENAME,
            relative_path=PROTOTYPE_BANK_FILENAME,
        )
        artifacts: dict[str, ArtifactFileReference] = {"prototype_bank": proto_ref}

        updated_reg_eval = regression_evaluation
        if regression_report_payload is not None:
            report_rel = regression_evaluation.report_artifact_path or REGRESSION_REPORT_FILENAME
            report_path = resolve_safe_relative_path(target_dir, report_rel)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            serialized_report = _serialize_regression_report(regression_report_payload)
            report_path.write_text(json.dumps(serialized_report, indent=2, sort_keys=True), encoding="utf-8")
            report_sha, report_size = compute_file_sha256(report_path)
            artifacts["regression_report"] = ArtifactFileReference(
                relative_path=report_rel,
                sha256=report_sha,
                size_bytes=report_size,
                artifact_type="regression_report",
                required=True,
            )
            updated_reg_eval = regression_evaluation.model_copy(
                update={"report_artifact_path": report_rel, "report_sha256": report_sha}
            )

        proto_meta = PrototypeBankMetadata.from_prototype_bank(
            prototype_bank,
            class_registry=class_registry,
        )

        try:
            manifest = ModelVersionManifest(
                lineage=lineage,
                version=version,
                encoder_compatibility=encoder_compatibility,
                prototype_bank=proto_meta,
                regression_evaluation=updated_reg_eval,
                approval=approval,
                artifacts=artifacts,
                metadata=dict(extra_metadata or {}),
            )
        except (ValidationError, ValueError) as exc:
            raise AppException(
                message=f"Invalid ModelVersionManifest: {exc}",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_VERSION_MANIFEST",
            ) from exc

        manifest_path = target_dir / VERSION_MANIFEST_FILENAME
        manifest_path.write_text(manifest.to_canonical_json(), encoding="utf-8")
        return manifest

    def create_immutable_version(
        self,
        *,
        lineage: ModelLineageMetadata,
        version: VersionMetadata,
        encoder_compatibility: EncoderCompatibilityMetadata,
        prototype_bank: PrototypeBank,
        approval: ApprovalMetadata,
        regression_evaluation: RegressionEvaluationReference,
        regression_report_payload: VersionRegressionReport | dict[str, Any] | None = None,
        class_registry: tuple[RegisteredClassEntry, ...] | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> tuple[Path, ModelVersionManifest]:
        version_path = self._reserve_version_dir(lineage.lineage_id, version.version_id)

        try:
            manifest = self._populate_directory_from_components(
                target_dir=version_path,
                lineage=lineage,
                version=version,
                encoder_compatibility=encoder_compatibility,
                prototype_bank=prototype_bank,
                approval=approval,
                regression_evaluation=regression_evaluation,
                regression_report_payload=regression_report_payload,
                class_registry=class_registry,
                extra_metadata=extra_metadata,
            )
            self.verify_directory_integrity(
                version_path,
                expected_lineage_id=lineage.lineage_id,
                expected_version_id=version.version_id,
                is_staging=False,
            )
        except Exception:
            if version_path.exists():
                shutil.rmtree(version_path, ignore_errors=True)
            raise

        return version_path, manifest

    def prepare_staged_candidate(
        self,
        *,
        lineage: ModelLineageMetadata,
        version: VersionMetadata,
        encoder_compatibility: EncoderCompatibilityMetadata,
        prototype_bank: PrototypeBank,
        approval: ApprovalMetadata,
        regression_evaluation: RegressionEvaluationReference,
        regression_report_payload: VersionRegressionReport | dict[str, Any] | None = None,
        class_registry: tuple[RegisteredClassEntry, ...] | None = None,
        staging_id: str | None = None,
        extra_metadata: dict[str, Any] | None = None,
    ) -> tuple[str, Path, ModelVersionManifest]:
        resolved_staging_id, staging_path = self.create_staging_dir(lineage.lineage_id, staging_id=staging_id)
        try:
            manifest = self._populate_directory_from_components(
                target_dir=staging_path,
                lineage=lineage,
                version=version,
                encoder_compatibility=encoder_compatibility,
                prototype_bank=prototype_bank,
                approval=approval,
                regression_evaluation=regression_evaluation,
                regression_report_payload=regression_report_payload,
                class_registry=class_registry,
                extra_metadata=extra_metadata,
            )
            self.validate_staging_dir(lineage.lineage_id, resolved_staging_id)
        except Exception:
            if staging_path.exists():
                shutil.rmtree(staging_path, ignore_errors=True)
            raise

        return resolved_staging_id, staging_path, manifest

    def validate_staging_dir(self, lineage_id: str, staging_id: str) -> VersionArtifactCheckResult:
        staging_path = self.resolve_staging_dir(lineage_id, staging_id)
        return self.verify_directory_integrity(
            staging_path,
            expected_lineage_id=lineage_id,
            expected_version_id=None,
            is_staging=True,
        )

    def cleanup_staging_dir(self, lineage_id: str, staging_id: str) -> bool:
        staging_path = self.resolve_staging_dir(lineage_id, staging_id)
        if not staging_path.exists():
            return False
        if staging_path.is_symlink() or not staging_path.name.startswith(STAGING_DIR_PREFIX):
            raise AppException(
                message="Refusing to clean up non-staging or symlinked directory.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_VERSION_PATH",
            )
        shutil.rmtree(staging_path, ignore_errors=False)
        return True

    def cleanup_abandoned_staging_dirs(
        self,
        lineage_id: str,
        *,
        max_age_seconds: float | None = None,
        exclude_staging_ids: set[str] | tuple[str, ...] = (),
    ) -> StagingCleanupResult:
        lineage_path = self.resolve_lineage_dir(lineage_id)
        if not lineage_path.exists():
            return StagingCleanupResult(
                lineage_id=lineage_id,
                removed_staging_dirs=(),
                skipped_staging_dirs=(),
            )

        excluded = set(exclude_staging_ids)
        removed: list[str] = []
        skipped: list[str] = []
        now = time.time()

        for entry in sorted(lineage_path.iterdir(), key=lambda p: p.name):
            if not entry.name.startswith(STAGING_DIR_PREFIX):
                continue
            if entry.is_symlink() or not entry.is_dir():
                skipped.append(entry.name)
                continue
            staging_id = entry.name[len(STAGING_DIR_PREFIX) :]
            if staging_id in excluded:
                skipped.append(entry.name)
                continue
            if max_age_seconds is not None:
                age = now - entry.stat().st_mtime
                if age < max_age_seconds:
                    skipped.append(entry.name)
                    continue
            shutil.rmtree(entry, ignore_errors=False)
            removed.append(entry.name)

        return StagingCleanupResult(
            lineage_id=lineage_id,
            removed_staging_dirs=tuple(removed),
            skipped_staging_dirs=tuple(skipped),
        )

    def verify_directory_integrity(
        self,
        target_dir: Path,
        *,
        expected_lineage_id: str | None = None,
        expected_version_id: str | None = None,
        is_staging: bool = False,
    ) -> VersionArtifactCheckResult:
        missing_code = "INCOMPLETE_STAGING_DIR" if is_staging else "MISSING_VERSION_ARTIFACT"
        if not target_dir.exists() or not target_dir.is_dir():
            raise AppException(
                message=f"Target directory '{target_dir.name}' does not exist.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="INCOMPLETE_STAGING_DIR" if is_staging else "VERSION_NOT_FOUND",
            )

        manifest_path = target_dir / VERSION_MANIFEST_FILENAME
        if not manifest_path.exists() or not manifest_path.is_file():
            raise AppException(
                message=f"Missing required manifest '{VERSION_MANIFEST_FILENAME}' in '{target_dir.name}'.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code=missing_code,
            )

        try:
            raw_text = manifest_path.read_text(encoding="utf-8")
            raw_obj = json.loads(raw_text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AppException(
                message=f"Manifest '{VERSION_MANIFEST_FILENAME}' is unreadable or invalid JSON: {exc}",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_VERSION_MANIFEST",
            ) from exc

        if not isinstance(raw_obj, dict):
            raise AppException(
                message="Manifest JSON root must be a JSON object.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_VERSION_MANIFEST",
            )

        raw_artifacts = raw_obj.get("artifacts")
        if isinstance(raw_artifacts, dict):
            for ref in raw_artifacts.values():
                if isinstance(ref, dict) and isinstance(ref.get("relative_path"), str):
                    resolve_safe_relative_path(target_dir, ref["relative_path"])
        raw_reg = raw_obj.get("regression_evaluation")
        if isinstance(raw_reg, dict) and isinstance(raw_reg.get("report_artifact_path"), str):
            resolve_safe_relative_path(target_dir, raw_reg["report_artifact_path"])

        try:
            manifest = ModelVersionManifest.model_validate(raw_obj)
        except (ValidationError, ValueError) as exc:
            raise AppException(
                message=f"Version manifest validation failed: {exc}",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_VERSION_MANIFEST",
            ) from exc

        if expected_lineage_id is not None and manifest.lineage.lineage_id != expected_lineage_id:
            raise AppException(
                message=(
                    f"Manifest lineage_id '{manifest.lineage.lineage_id}' does not match "
                    f"expected '{expected_lineage_id}'."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_VERSION_MANIFEST",
            )
        if expected_version_id is not None and manifest.version.version_id != expected_version_id:
            raise AppException(
                message=(
                    f"Manifest version_id '{manifest.version.version_id}' does not match "
                    f"expected '{expected_version_id}'."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INVALID_VERSION_MANIFEST",
            )

        verified_paths: list[str] = []
        for ref in manifest.artifacts.values():
            artifact_path = resolve_safe_relative_path(target_dir, ref.relative_path)
            if not artifact_path.exists() or not artifact_path.is_file():
                if ref.required:
                    raise AppException(
                        message=f"Required artifact '{ref.relative_path}' is missing from '{target_dir.name}'.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        error_code=missing_code,
                    )
                continue
            actual_sha, actual_size = compute_file_sha256(artifact_path)
            if actual_sha != ref.sha256 or actual_size != ref.size_bytes:
                raise AppException(
                    message=(
                        f"Integrity verification failed for '{ref.relative_path}': "
                        f"expected (sha256={ref.sha256}, size={ref.size_bytes}), "
                        f"got (sha256={actual_sha}, size={actual_size})."
                    ),
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="ARTIFACT_INTEGRITY_MISMATCH",
                )
            verified_paths.append(ref.relative_path)

        proto_path = resolve_safe_relative_path(target_dir, manifest.artifacts["prototype_bank"].relative_path)
        loaded_bank = load_prototype_bank_artifact(proto_path)
        _validate_prototype_metadata_matches_bank(manifest.prototype_bank, loaded_bank)

        report_rel = manifest.regression_evaluation.report_artifact_path
        if report_rel is not None:
            report_path = resolve_safe_relative_path(target_dir, report_rel)
            try:
                parsed_report = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise AppException(
                    message=f"Regression report artifact '{report_rel}' is corrupt: {exc}",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="CORRUPT_VERSION_ARTIFACT",
                ) from exc
            if not isinstance(parsed_report, dict):
                raise AppException(
                    message=f"Regression report artifact '{report_rel}' must be a JSON object.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="CORRUPT_VERSION_ARTIFACT",
                )

        return VersionArtifactCheckResult(
            target_dir=target_dir,
            lineage_id=manifest.lineage.lineage_id,
            version_id=manifest.version.version_id,
            manifest=manifest,
            verified_artifacts=tuple(sorted(verified_paths)),
            verified_prototype_metadata=True,
        )

    def load_verified_version(
        self,
        lineage_id: str,
        version_id: str,
        *,
        model_config: GraphTransformerConfig | None = None,
        checkpoint_payload: dict[str, Any] | None = None,
        compatibility_spec: CheckpointCompatibilitySpec | None = None,
        checkpoint_path: Path | None = None,
    ) -> tuple[ModelVersionManifest, PrototypeBank]:
        version_path = self.resolve_version_dir(lineage_id, version_id)
        check = self.verify_directory_integrity(
            version_path,
            expected_lineage_id=lineage_id,
            expected_version_id=version_id,
            is_staging=False,
        )
        validate_encoder_compatibility(
            check.manifest.encoder_compatibility,
            model_config=model_config,
            checkpoint_payload=checkpoint_payload,
            compatibility_spec=compatibility_spec,
            checkpoint_path=checkpoint_path,
            expected_prototype_embedding_dim=check.manifest.prototype_bank.embedding_dim,
        )
        proto_path = resolve_safe_relative_path(
            version_path,
            check.manifest.artifacts["prototype_bank"].relative_path,
        )
        bank = load_prototype_bank_artifact(proto_path)
        return check.manifest, bank
