
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from fastapi import status
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.exceptions import AppException
from app.ml.checkpoint_manager import CHECKPOINT_SCHEMA_VERSION
from app.ml.few_shot_episodes import normalize_label
from app.ml.graph_transformer import GraphTransformerConfig
from app.ml.prototype_classifier import PrototypeBank
from app.ml.splits import ZeroDayProtocol

DEFAULT_MIN_SUPPORT_SHOTS = 5
VERSION_MANIFEST_SCHEMA_VERSION = "1.0"
ACTIVE_MANIFEST_SCHEMA_VERSION = "1.0"

SAFE_LINEAGE_ID_REGEX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
VERSION_ID_REGEX = re.compile(r"^v([0-9]{4,})$")
SAFE_CHECKPOINT_FILENAME_REGEX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.pt$")
SHA256_HEX_REGEX = re.compile(r"^[0-9a-f]{64}$")

_FORBIDDEN_METADATA_KEY_TOKENS = (
    "password",
    "secret",
    "token",
    "api_key",
    "apikey",
    "private_key",
    "credential",
    "auth_header",
    "email",
    "phone",
    "ssn",
)

def _validate_safe_identifier(value: str, field_name: str) -> str:
    stripped = value.strip()
    if (
        not stripped
        or stripped != value
        or ".." in stripped
        or "/" in stripped
        or "\\" in stripped
        or not SAFE_LINEAGE_ID_REGEX.fullmatch(stripped)
    ):
        raise ValueError(
            f"{field_name} must be a safe identifier matching {SAFE_LINEAGE_ID_REGEX.pattern} without '..' or path separators."
        )
    return stripped

def _validate_iso_timestamp(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be empty.")
    try:
        datetime.fromisoformat(stripped)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be a valid ISO-8601 timestamp: {exc}") from exc
    return stripped

def _validate_safe_relative_artifact_path(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Artifact relative_path must be a non-empty string.")
    if "\x00" in value or value.startswith(("/", "\\")) or ":" in value or "\\" in value:
        raise ValueError("Artifact relative_path must be a clean relative POSIX path without drive letters or leading slashes.")
    posix = PurePosixPath(value)
    if posix.is_absolute() or any(part in ("", ".", "..") for part in posix.parts):
        raise ValueError("Artifact relative_path must not contain traversal segments ('..' or '.').")
    return posix.as_posix()

def _validate_no_sensitive_metadata_keys(payload: dict[str, Any], path: str = "metadata") -> None:
    for key, val in payload.items():
        lowered = str(key).lower()
        if any(tok in lowered for tok in _FORBIDDEN_METADATA_KEY_TOKENS):
            raise ValueError(f"{path}.{key} is not permitted in manifests (forbidden secret/PII field).")
        if isinstance(val, dict):
            _validate_no_sensitive_metadata_keys(val, path=f"{path}.{key}")

def format_version_id(version_number: int) -> str:
    if version_number < 1:
        raise ValueError("version_number must be >= 1.")
    return f"v{version_number:04d}"

def parse_version_id(version_id: str) -> int:
    match = VERSION_ID_REGEX.fullmatch(version_id)
    if match is None:
        raise ValueError(f"Invalid version_id '{version_id}'; expected format 'v0001'.")
    num = int(match.group(1))
    if num < 1:
        raise ValueError("version_number must be >= 1.")
    return num

@dataclass(frozen=True)
class RegisteredClassEntry:

    class_id: int
    class_name: str
    normalized_name: str
    role: Literal["known", "novel"]
    support_count: int
    prototype_index: int
    support_flow_ids: tuple[int, ...] = ()

class ReviewedSupportExample(BaseModel):

    flow_id: int = Field(ge=0)
    reviewed: bool
    approved_by: str = Field(default="")
    approval_timestamp: str = Field(default="")

class ClassAdaptationRequest(BaseModel):

    class_name: str = Field(min_length=1, max_length=128)
    class_id: int | None = Field(default=None, ge=0)
    support_examples: tuple[ReviewedSupportExample, ...]
    min_support_shots: int = Field(default=DEFAULT_MIN_SUPPORT_SHOTS, ge=DEFAULT_MIN_SUPPORT_SHOTS)
    reserved_query_flow_ids: tuple[int, ...] = Field(default=())

    @field_validator("class_name")
    @classmethod
    def _strip_class_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("class_name must not be empty.")
        return stripped

@dataclass(frozen=True)
class IncrementalUpdateResult:

    success: bool
    added_class_id: int
    added_class_name: str
    normalized_name: str
    support_count: int
    support_flow_ids: tuple[int, ...]
    updated_bank: PrototypeBank
    updated_registry: tuple[RegisteredClassEntry, ...]
    class_id_by_name: dict[str, int]
    prototype_norm: float
    metadata: dict[str, Any]

class RegressionGateConfig(BaseModel):

    max_old_macro_f1_drop: float = Field(default=0.02, ge=0.0, le=1.0)
    max_benign_attack_increase: float = Field(default=0.01, ge=0.0, le=1.0)
    min_new_class_recall: float = Field(default=0.50, ge=0.0, le=1.0)
    allow_unadapted_unknown_queries: bool = Field(default=False)

class ArtifactFileReference(BaseModel):

    model_config = ConfigDict(extra="forbid")

    relative_path: str
    sha256: str
    size_bytes: int = Field(ge=0)
    artifact_type: Literal[
        "prototype_bank",
        "regression_report",
        "class_registry",
        "encoder_reference",
        "other",
    ]
    required: bool = Field(default=True)

    @field_validator("relative_path")
    @classmethod
    def _validate_rel_path(cls, value: str) -> str:
        return _validate_safe_relative_artifact_path(value)

    @field_validator("sha256")
    @classmethod
    def _validate_sha256(cls, value: str) -> str:
        lowered = value.strip().lower()
        if SHA256_HEX_REGEX.fullmatch(lowered) is None:
            raise ValueError("sha256 must be a valid 64-character lowercase hexadecimal digest.")
        return lowered

class ModelLineageMetadata(BaseModel):

    model_config = ConfigDict(extra="forbid")

    lineage_id: str
    base_experiment_id: str
    zero_day_protocol: ZeroDayProtocol
    dataset_id: int | None = Field(default=None, ge=1)
    description: str = Field(default="", max_length=512)
    created_at: str

    @field_validator("lineage_id")
    @classmethod
    def _validate_lineage_id(cls, value: str) -> str:
        return _validate_safe_identifier(value, "lineage_id")

    @field_validator("base_experiment_id")
    @classmethod
    def _validate_exp_id(cls, value: str) -> str:
        return _validate_safe_identifier(value, "base_experiment_id")

    @field_validator("created_at")
    @classmethod
    def _validate_created_at(cls, value: str) -> str:
        return _validate_iso_timestamp(value, "created_at")

class VersionMetadata(BaseModel):

    model_config = ConfigDict(extra="forbid")

    version_id: str
    version_number: int = Field(ge=1)
    parent_version_id: str | None = Field(default=None)
    adaptation_mode: Literal["initial_baseline", "incremental_prototype"]
    added_class_name: str | None = Field(default=None, max_length=128)
    added_class_id: int | None = Field(default=None, ge=0)
    created_at: str
    created_by: str = Field(default="system", min_length=1, max_length=128)

    @field_validator("version_id")
    @classmethod
    def _validate_ver_id(cls, value: str) -> str:
        parse_version_id(value)
        return value

    @field_validator("parent_version_id")
    @classmethod
    def _validate_parent_ver_id(cls, value: str | None) -> str | None:
        if value is not None:
            parse_version_id(value)
        return value

    @field_validator("created_at")
    @classmethod
    def _validate_created_at(cls, value: str) -> str:
        return _validate_iso_timestamp(value, "created_at")

    @field_validator("created_by")
    @classmethod
    def _validate_created_by(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("created_by must not be empty.")
        if "@" in stripped:
            raise ValueError("created_by must be an operational identifier, not an email address.")
        return stripped

    @field_validator("added_class_name")
    @classmethod
    def _validate_added_class(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("added_class_name must not be blank when provided.")
        return stripped

    @model_validator(mode="after")
    def _validate_version_links(self) -> VersionMetadata:
        parsed_num = parse_version_id(self.version_id)
        if parsed_num != self.version_number:
            raise ValueError(
                f"version_number ({self.version_number}) does not match version_id '{self.version_id}' ({parsed_num})."
            )
        if self.parent_version_id is not None:
            if self.parent_version_id == self.version_id:
                raise ValueError("parent_version_id cannot equal version_id.")
            parent_num = parse_version_id(self.parent_version_id)
            if parent_num >= self.version_number:
                raise ValueError(
                    f"parent_version_id '{self.parent_version_id}' must precede '{self.version_id}'."
                )
        if self.adaptation_mode == "incremental_prototype" and self.added_class_name is None:
            raise ValueError("added_class_name is required for incremental_prototype versions.")
        if self.adaptation_mode == "initial_baseline" and self.added_class_name is not None:
            raise ValueError("added_class_name must be None for initial_baseline versions.")
        return self

class EncoderCompatibilityMetadata(BaseModel):

    model_config = ConfigDict(extra="forbid")

    checkpoint_schema_version: str = Field(default=CHECKPOINT_SCHEMA_VERSION)
    encoder_experiment_id: str
    checkpoint_filename: str
    checkpoint_sha256: str | None = Field(default=None)
    model_architecture: Literal["GraphTransformerEncoder"] = Field(
        default="GraphTransformerEncoder"
    )
    embedding_dim: int = Field(default=64, ge=4)
    hidden_dim: int = Field(default=64, ge=4)
    edge_hidden_dim: int = Field(default=64, ge=4)
    proj_dim: int = Field(default=64, ge=4)
    num_layers: int = Field(default=2, ge=1)
    heads: int = Field(default=4, ge=1)
    node_feature_names: tuple[str, ...]
    edge_feature_names: tuple[str, ...]
    node_dim: int = Field(ge=1)
    edge_dim: int = Field(ge=1)
    zero_day_protocol: ZeroDayProtocol
    withheld_attack_classes: tuple[str, ...] = Field(default=())
    frozen: Literal[True] = Field(default=True)

    @field_validator("checkpoint_schema_version")
    @classmethod
    def _validate_ckpt_schema_ver(cls, value: str) -> str:
        if value != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported checkpoint_schema_version '{value}'; expected '{CHECKPOINT_SCHEMA_VERSION}'."
            )
        return value

    @field_validator("encoder_experiment_id")
    @classmethod
    def _validate_enc_exp_id(cls, value: str) -> str:
        return _validate_safe_identifier(value, "encoder_experiment_id")

    @field_validator("checkpoint_filename")
    @classmethod
    def _validate_ckpt_filename(cls, value: str) -> str:
        if (
            ".." in value
            or "/" in value
            or "\\" in value
            or not SAFE_CHECKPOINT_FILENAME_REGEX.fullmatch(value)
        ):
            raise ValueError("checkpoint_filename must be a safe '<name>.pt' filename without paths.")
        return value

    @field_validator("checkpoint_sha256")
    @classmethod
    def _validate_ckpt_sha(cls, value: str | None) -> str | None:
        if value is None:
            return None
        lowered = value.strip().lower()
        if SHA256_HEX_REGEX.fullmatch(lowered) is None:
            raise ValueError("checkpoint_sha256 must be a 64-character lowercase hex digest.")
        return lowered

    @field_validator("node_feature_names", "edge_feature_names")
    @classmethod
    def _validate_feature_names(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if not values:
            raise ValueError("Feature name tuple must be non-empty.")
        cleaned = tuple(str(v) for v in values)
        if any(not item.strip() for item in cleaned) or len(set(cleaned)) != len(cleaned):
            raise ValueError("Feature names must be non-empty and unique.")
        return cleaned

    @model_validator(mode="after")
    def _validate_dims(self) -> EncoderCompatibilityMetadata:
        if self.node_dim != len(self.node_feature_names):
            raise ValueError(
                f"node_dim ({self.node_dim}) does not match len(node_feature_names) ({len(self.node_feature_names)})."
            )
        if self.edge_dim != len(self.edge_feature_names):
            raise ValueError(
                f"edge_dim ({self.edge_dim}) does not match len(edge_feature_names) ({len(self.edge_feature_names)})."
            )
        if self.hidden_dim % self.heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by heads ({self.heads})."
            )
        return self

    @classmethod
    def from_checkpoint_payload(
        cls,
        *,
        checkpoint_filename: str,
        payload: dict[str, Any],
        model_config: GraphTransformerConfig,
        checkpoint_sha256: str | None = None,
    ) -> EncoderCompatibilityMetadata:
        feature_schema = payload.get("feature_schema") or {}
        split_meta = payload.get("split_metadata") or {}
        config_snapshot = payload.get("config_snapshot") or {}

        node_names = tuple(feature_schema.get("node_feature_names") or ())
        edge_names = tuple(feature_schema.get("edge_feature_names") or ())
        node_dim = int(feature_schema.get("node_dim", len(node_names)))
        edge_dim = int(feature_schema.get("edge_dim", len(edge_names)))
        if node_dim != model_config.node_dim or edge_dim != model_config.edge_dim:
            raise AppException(
                message=(
                    "Checkpoint feature dimensions do not match GraphTransformerConfig "
                    f"(ckpt=({node_dim}, {edge_dim}), model=({model_config.node_dim}, {model_config.edge_dim}))."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="INCOMPATIBLE_ENCODER",
            )

        protocol = split_meta.get("zero_day_protocol") or config_snapshot.get("zero_day_protocol")
        withheld = tuple(split_meta.get("withheld_attack_classes") or ())
        experiment_id = str(payload.get("experiment_id") or "")
        return cls(
            checkpoint_schema_version=str(payload.get("schema_version") or ""),
            encoder_experiment_id=experiment_id,
            checkpoint_filename=checkpoint_filename,
            checkpoint_sha256=checkpoint_sha256,
            model_architecture="GraphTransformerEncoder",
            embedding_dim=int(model_config.embedding_dim),
            hidden_dim=int(model_config.hidden_dim),
            edge_hidden_dim=int(model_config.edge_hidden_dim),
            proj_dim=int(model_config.proj_dim),
            num_layers=int(model_config.num_layers),
            heads=int(model_config.heads),
            node_feature_names=node_names,
            edge_feature_names=edge_names,
            node_dim=node_dim,
            edge_dim=edge_dim,
            zero_day_protocol=protocol,
            withheld_attack_classes=withheld,
            frozen=True,
        )

class PrototypeBankMetadata(BaseModel):

    model_config = ConfigDict(extra="forbid")

    embedding_dim: int = Field(ge=4)
    num_classes: int = Field(ge=1)
    class_names: tuple[str, ...]
    known_classes: tuple[str, ...]
    novel_classes: tuple[str, ...] = Field(default=())
    support_counts: dict[str, int]
    class_id_by_name: dict[str, int] = Field(default_factory=dict)
    support_flow_ids_by_class: dict[str, tuple[int, ...]] = Field(default_factory=dict)
    total_support_flows: int = Field(ge=0)
    normalization: Literal["l2"] = Field(default="l2")

    @model_validator(mode="after")
    def _validate_prototype_metadata(self) -> PrototypeBankMetadata:
        if not self.class_names or len(self.class_names) != self.num_classes:
            raise ValueError("num_classes must equal len(class_names) and be >= 1.")

        norm_seen: set[str] = set()
        for cls_name in self.class_names:
            norm = normalize_label(cls_name)
            if not norm:
                raise ValueError("class_names must not contain empty values.")
            if norm == "unknown":
                raise ValueError("Reserved class name 'unknown' is not permitted in PrototypeBankMetadata.")
            if norm in norm_seen:
                raise ValueError(f"Duplicate normalized class name '{cls_name}' in PrototypeBankMetadata.")
            norm_seen.add(norm)

        class_set = set(self.class_names)
        known_set = set(self.known_classes)
        novel_set = set(self.novel_classes)
        if len(known_set) != len(self.known_classes) or len(novel_set) != len(self.novel_classes):
            raise ValueError("known_classes and novel_classes must not contain duplicates.")
        if known_set & novel_set:
            raise ValueError("known_classes and novel_classes must be disjoint.")
        if (known_set | novel_set) != class_set:
            raise ValueError("known_classes union novel_classes must equal class_names.")

        if set(self.support_counts.keys()) != class_set:
            raise ValueError("support_counts keys must match class_names.")
        if any(int(cnt) < 0 for cnt in self.support_counts.values()):
            raise ValueError("support_counts values must be non-negative.")

        expected_total = sum(int(v) for v in self.support_counts.values())
        if self.total_support_flows != expected_total:
            raise ValueError(
                f"total_support_flows ({self.total_support_flows}) must equal sum(support_counts) ({expected_total})."
            )

        if self.class_id_by_name:
            if set(self.class_id_by_name.keys()) != class_set:
                raise ValueError("class_id_by_name keys must match class_names when provided.")
            ids = list(self.class_id_by_name.values())
            if any(cid < 0 for cid in ids) or len(set(ids)) != len(ids):
                raise ValueError("class_id_by_name values must be unique non-negative integers.")

        for cls_name, fids in self.support_flow_ids_by_class.items():
            if cls_name not in class_set:
                raise ValueError(f"support_flow_ids_by_class contains unknown class '{cls_name}'.")
            if any(fid < 0 for fid in fids) or len(set(fids)) != len(fids):
                raise ValueError(f"support_flow_ids_by_class['{cls_name}'] must contain unique non-negative ints.")
            if cls_name in novel_set and len(fids) != self.support_counts[cls_name]:
                raise ValueError(
                    f"support_flow_ids_by_class['{cls_name}'] length ({len(fids)}) does not match support_counts ({self.support_counts[cls_name]})."
                )
        return self

    @classmethod
    def from_prototype_bank(
        cls,
        bank: PrototypeBank,
        *,
        class_registry: tuple[RegisteredClassEntry, ...] | None = None,
    ) -> PrototypeBankMetadata:
        class_id_by_name: dict[str, int] = {}
        support_flow_ids_by_class: dict[str, tuple[int, ...]] = {}
        if class_registry is not None:
            for entry in class_registry:
                class_id_by_name[entry.class_name] = int(entry.class_id)
                if entry.support_flow_ids:
                    support_flow_ids_by_class[entry.class_name] = tuple(int(fid) for fid in entry.support_flow_ids)

        support_counts = {k: int(v) for k, v in bank.support_counts.items()}
        return cls(
            embedding_dim=int(bank.embedding_dim),
            num_classes=len(bank.class_names),
            class_names=tuple(bank.class_names),
            known_classes=tuple(bank.known_classes),
            novel_classes=tuple(bank.novel_classes),
            support_counts=support_counts,
            class_id_by_name=class_id_by_name,
            support_flow_ids_by_class=support_flow_ids_by_class,
            total_support_flows=sum(support_counts.values()),
            normalization="l2",
        )

class RegressionEvaluationReference(BaseModel):

    model_config = ConfigDict(extra="forbid")

    evaluated: bool
    decision: Literal["APPROVE", "REJECT", "INCONCLUSIVE", "NOT_APPLICABLE"]
    passed: bool
    report_artifact_path: str | None = Field(default=None)
    report_sha256: str | None = Field(default=None)
    threshold: float | None = Field(default=None)
    evaluation_flow_count: int = Field(default=0, ge=0)
    old_macro_f1_drop: float | None = Field(default=None)
    benign_attack_increase: float | None = Field(default=None)
    new_class_recall: float | None = Field(default=None)
    failure_reasons: tuple[str, ...] = Field(default=())

    @field_validator("report_artifact_path")
    @classmethod
    def _validate_report_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_safe_relative_artifact_path(value)

    @field_validator("report_sha256")
    @classmethod
    def _validate_report_sha(cls, value: str | None) -> str | None:
        if value is None:
            return None
        lowered = value.strip().lower()
        if SHA256_HEX_REGEX.fullmatch(lowered) is None:
            raise ValueError("report_sha256 must be a 64-character lowercase hex digest.")
        return lowered

    @field_validator("threshold", "old_macro_f1_drop", "benign_attack_increase", "new_class_recall")
    @classmethod
    def _validate_finite_float(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("Regression metric value must be finite.")
        return value

    @model_validator(mode="after")
    def _validate_decision_consistency(self) -> RegressionEvaluationReference:
        if self.decision == "APPROVE" and (not self.evaluated or not self.passed):
            raise ValueError("APPROVE decision requires evaluated=True and passed=True.")
        if self.decision in {"REJECT", "INCONCLUSIVE"} and (not self.evaluated or self.passed):
            raise ValueError(f"{self.decision} decision requires evaluated=True and passed=False.")
        if self.decision == "NOT_APPLICABLE" and self.evaluated:
            raise ValueError("NOT_APPLICABLE decision requires evaluated=False.")
        if self.report_sha256 is not None and self.report_artifact_path is None:
            raise ValueError("report_sha256 requires report_artifact_path.")
        return self

class ApprovalMetadata(BaseModel):

    model_config = ConfigDict(extra="forbid")

    approval_status: Literal["APPROVED", "PENDING", "REJECTED"]
    reviewed: bool
    approved_by: str = Field(default="", max_length=128)
    approval_timestamp: str = Field(default="")
    min_support_shots_enforced: int = Field(default=DEFAULT_MIN_SUPPORT_SHOTS, ge=DEFAULT_MIN_SUPPORT_SHOTS)
    support_flow_count: int = Field(default=0, ge=0)
    approval_note: str = Field(default="", max_length=512)

    @field_validator("approved_by")
    @classmethod
    def _validate_approved_by(cls, value: str) -> str:
        stripped = value.strip()
        if "@" in stripped:
            raise ValueError("approved_by must be a role/operator identifier, not an email address.")
        return stripped

    @field_validator("approval_timestamp")
    @classmethod
    def _validate_approval_ts(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            return ""
        return _validate_iso_timestamp(stripped, "approval_timestamp")

    @model_validator(mode="after")
    def _validate_approval_consistency(self) -> ApprovalMetadata:
        if self.approval_status == "APPROVED":
            if not self.reviewed:
                raise ValueError("APPROVED status requires reviewed=True.")
            if not self.approved_by:
                raise ValueError("APPROVED status requires non-empty approved_by.")
            if not self.approval_timestamp:
                raise ValueError("APPROVED status requires non-empty approval_timestamp.")
        return self

class ModelVersionManifest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    manifest_schema_version: str = Field(default=VERSION_MANIFEST_SCHEMA_VERSION)
    lineage: ModelLineageMetadata
    version: VersionMetadata
    encoder_compatibility: EncoderCompatibilityMetadata
    prototype_bank: PrototypeBankMetadata
    regression_evaluation: RegressionEvaluationReference
    approval: ApprovalMetadata
    artifacts: dict[str, ArtifactFileReference]
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("manifest_schema_version")
    @classmethod
    def _validate_manifest_schema_version(cls, value: str) -> str:
        if value != VERSION_MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported manifest_schema_version '{value}'; expected '{VERSION_MANIFEST_SCHEMA_VERSION}'."
            )
        return value

    @field_validator("metadata")
    @classmethod
    def _validate_safe_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        _validate_no_sensitive_metadata_keys(value)
        return value

    @model_validator(mode="after")
    def _validate_cross_section_consistency(self) -> ModelVersionManifest:
        if self.lineage.zero_day_protocol != self.encoder_compatibility.zero_day_protocol:
            raise ValueError("lineage.zero_day_protocol must match encoder_compatibility.zero_day_protocol.")
        if self.lineage.base_experiment_id != self.encoder_compatibility.encoder_experiment_id:
            raise ValueError("lineage.base_experiment_id must match encoder_compatibility.encoder_experiment_id.")
        if self.prototype_bank.embedding_dim != self.encoder_compatibility.embedding_dim:
            raise ValueError("prototype_bank.embedding_dim must match encoder_compatibility.embedding_dim.")

        if self.version.adaptation_mode == "incremental_prototype":
            if self.version.parent_version_id is None:
                raise ValueError("incremental_prototype versions require parent_version_id.")
            added_cls = self.version.added_class_name
            if added_cls is None or added_cls not in self.prototype_bank.novel_classes:
                raise ValueError("added_class_name must exist in prototype_bank.novel_classes.")
            if (
                self.version.added_class_id is not None
                and added_cls in self.prototype_bank.class_id_by_name
                and self.prototype_bank.class_id_by_name[added_cls] != self.version.added_class_id
            ):
                raise ValueError("version.added_class_id must match prototype_bank.class_id_by_name.")
            if (
                not self.regression_evaluation.evaluated
                or self.regression_evaluation.decision == "NOT_APPLICABLE"
            ):
                raise ValueError("incremental_prototype versions require evaluated regression_evaluation.")
            if self.approval.support_flow_count < self.approval.min_support_shots_enforced:
                raise ValueError(
                    "approval.support_flow_count must satisfy approval.min_support_shots_enforced."
                )
            recorded_fids = self.prototype_bank.support_flow_ids_by_class.get(added_cls)
            if recorded_fids is not None and len(recorded_fids) < self.approval.min_support_shots_enforced:
                raise ValueError(
                    f"support_flow_ids for '{added_cls}' must satisfy min_support_shots_enforced."
                )
        elif self.version.version_number == 1 and self.version.parent_version_id is not None:
            raise ValueError("Initial v0001 baseline version cannot declare parent_version_id.")

        if "prototype_bank" not in self.artifacts:
            raise ValueError("artifacts must include a 'prototype_bank' ArtifactFileReference.")
        proto_ref = self.artifacts["prototype_bank"]
        if proto_ref.artifact_type != "prototype_bank" or not proto_ref.required:
            raise ValueError("artifacts['prototype_bank'] must have artifact_type='prototype_bank' and required=True.")

        seen_paths: set[str] = set()
        for key, ref in self.artifacts.items():
            if not key.strip():
                raise ValueError("artifacts keys must not be empty.")
            if ref.relative_path in seen_paths:
                raise ValueError(f"Duplicate artifact relative_path '{ref.relative_path}' in manifest.")
            seen_paths.add(ref.relative_path)

        report_path = self.regression_evaluation.report_artifact_path
        if report_path is not None:
            matching = [ref for ref in self.artifacts.values() if ref.relative_path == report_path]
            if not matching:
                raise ValueError(
                    f"regression_evaluation.report_artifact_path '{report_path}' is missing from artifacts."
                )
            if (
                self.regression_evaluation.report_sha256 is not None
                and matching[0].sha256 != self.regression_evaluation.report_sha256
            ):
                raise ValueError("regression_evaluation.report_sha256 does not match artifacts entry.")

        return self

    def to_canonical_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, raw_json: str) -> ModelVersionManifest:
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed manifest JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise TypeError("Version manifest JSON root must be a JSON object.")
        return cls.model_validate(payload)

class PromotionApprovalRecord(BaseModel):

    model_config = ConfigDict(extra="forbid")

    lineage_id: str
    version_id: str
    approval_status: Literal["APPROVED", "PENDING", "REJECTED"]
    reviewed: bool
    approved_by: str = Field(default="", max_length=128)
    approval_timestamp: str = Field(default="")
    support_flow_count: int = Field(default=0, ge=0)
    min_support_shots_enforced: int = Field(default=DEFAULT_MIN_SUPPORT_SHOTS, ge=1)
    approval_note: str = Field(default="", max_length=512)

class ActiveVersionManifest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    active_manifest_schema_version: str = Field(default=ACTIVE_MANIFEST_SCHEMA_VERSION)
    lineage_id: str
    active_version_id: str
    previous_version_id: str | None = Field(default=None)
    manifest_relative_path: str
    manifest_sha256: str
    prototype_bank_relative_path: str
    prototype_bank_sha256: str
    encoder_experiment_id: str
    checkpoint_filename: str
    checkpoint_sha256: str | None = Field(default=None)
    activated_at: str
    activated_by: str = Field(min_length=1, max_length=128)
    promotion_id: str

    @field_validator("active_manifest_schema_version")
    @classmethod
    def _validate_schema_ver(cls, value: str) -> str:
        if value != ACTIVE_MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported active_manifest_schema_version '{value}'; expected '{ACTIVE_MANIFEST_SCHEMA_VERSION}'."
            )
        return value

    @field_validator("lineage_id", "encoder_experiment_id", "promotion_id")
    @classmethod
    def _validate_ids(cls, value: str, info: Any) -> str:
        return _validate_safe_identifier(value, info.field_name)

    @field_validator("active_version_id")
    @classmethod
    def _validate_active_vid(cls, value: str) -> str:
        parse_version_id(value)
        return value

    @field_validator("previous_version_id")
    @classmethod
    def _validate_prev_vid(cls, value: str | None) -> str | None:
        if value is not None:
            parse_version_id(value)
        return value

    @field_validator("manifest_relative_path", "prototype_bank_relative_path")
    @classmethod
    def _validate_rel_paths(cls, value: str) -> str:
        clean = _validate_safe_relative_artifact_path(value)
        if clean.startswith(".staging_") or "/.staging_" in clean:
            raise ValueError("Active manifest paths must never reference staging directories.")
        return clean

    @field_validator("manifest_sha256", "prototype_bank_sha256")
    @classmethod
    def _validate_required_sha(cls, value: str) -> str:
        lowered = value.strip().lower()
        if SHA256_HEX_REGEX.fullmatch(lowered) is None:
            raise ValueError("SHA-256 digest must be 64 lowercase hexadecimal characters.")
        return lowered

    @field_validator("checkpoint_sha256")
    @classmethod
    def _validate_optional_ckpt_sha(cls, value: str | None) -> str | None:
        if value is None:
            return None
        lowered = value.strip().lower()
        if SHA256_HEX_REGEX.fullmatch(lowered) is None:
            raise ValueError("checkpoint_sha256 must be 64 lowercase hexadecimal characters.")
        return lowered

    @field_validator("checkpoint_filename")
    @classmethod
    def _validate_ckpt_filename(cls, value: str) -> str:
        if (
            ".." in value
            or "/" in value
            or "\\" in value
            or not SAFE_CHECKPOINT_FILENAME_REGEX.fullmatch(value)
        ):
            raise ValueError("checkpoint_filename must be a safe '<name>.pt' filename.")
        return value

    @field_validator("activated_at")
    @classmethod
    def _validate_activated_at(cls, value: str) -> str:
        return _validate_iso_timestamp(value, "activated_at")

    @field_validator("activated_by")
    @classmethod
    def _validate_activated_by(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped or "@" in stripped:
            raise ValueError("activated_by must be a non-empty non-email operational identifier.")
        return stripped

    @model_validator(mode="after")
    def _validate_active_links(self) -> ActiveVersionManifest:
        if self.previous_version_id is not None and self.previous_version_id == self.active_version_id:
            raise ValueError("previous_version_id cannot equal active_version_id.")
        expected_prefix = f"{self.active_version_id}/"
        if not self.manifest_relative_path.startswith(expected_prefix):
            raise ValueError(
                f"manifest_relative_path '{self.manifest_relative_path}' must reside inside '{expected_prefix}'."
            )
        if not self.prototype_bank_relative_path.startswith(expected_prefix):
            raise ValueError(
                f"prototype_bank_relative_path '{self.prototype_bank_relative_path}' must reside inside '{expected_prefix}'."
            )
        return self

    def to_canonical_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, raw_json: str) -> ActiveVersionManifest:
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed active manifest JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise TypeError("Active manifest JSON root must be a JSON object.")
        return cls.model_validate(payload)

@dataclass(frozen=True)
class PromotionResult:

    status: Literal["ACTIVATED", "VALIDATION_FAILED", "PROMOTION_FAILED"]
    activated: bool
    version_finalized: bool
    lineage_id: str
    candidate_version_id: str
    active_version_id: str | None
    previous_version_id: str | None
    version_dir: Path | None
    active_manifest: ActiveVersionManifest | None
    error_code: str | None = None
    error_message: str | None = None

class RollbackAuthorizationRecord(BaseModel):

    model_config = ConfigDict(extra="forbid")

    lineage_id: str
    target_version_id: str
    approval_status: Literal["APPROVED", "PENDING", "REJECTED"]
    reviewed: bool
    approved_by: str = Field(default="", max_length=128)
    approval_timestamp: str = Field(default="")
    rollback_reason: str = Field(default="", max_length=512)
    operation_id: str | None = Field(default=None)

class RecoveryAuthorizationRecord(BaseModel):

    model_config = ConfigDict(extra="forbid")

    lineage_id: str
    target_version_id: str
    approval_status: Literal["APPROVED", "PENDING", "REJECTED"]
    reviewed: bool
    approved_by: str = Field(default="", max_length=128)
    approval_timestamp: str = Field(default="")
    recovery_reason: str = Field(default="", max_length=512)
    operation_id: str | None = Field(default=None)

class RollbackAuditRecord(BaseModel):

    model_config = ConfigDict(extra="forbid")

    audit_schema_version: str = Field(default="1.0")
    audit_id: str
    operation_type: Literal["rollback", "recovery_audit", "recovery_activation"]
    lineage_id: str
    previous_active_version: str | None = Field(default=None)
    target_version: str | None = Field(default=None)
    operator_identity: str = Field(min_length=1, max_length=128)
    authorization_timestamp: str = Field(default="")
    reason: str = Field(default="", max_length=512)
    operation_timestamp: str
    operation_status: Literal["SUCCEEDED", "VALIDATION_FAILED", "RESTORATION_FAILED", "LOCK_CONTENTION"]
    error_code: str | None = Field(default=None, max_length=128)
    error_message: str | None = Field(default=None, max_length=512)

    @field_validator("audit_id", "lineage_id")
    @classmethod
    def _validate_audit_ids(cls, value: str, info: Any) -> str:
        return _validate_safe_identifier(value, info.field_name)

    @field_validator("operator_identity")
    @classmethod
    def _validate_operator(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped or "@" in stripped:
            raise ValueError("operator_identity must be a non-empty operational identifier, not an email.")
        return stripped

    @field_validator("operation_timestamp")
    @classmethod
    def _validate_op_ts(cls, value: str) -> str:
        return _validate_iso_timestamp(value, "operation_timestamp")

    @field_validator("authorization_timestamp")
    @classmethod
    def _validate_auth_ts(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            return ""
        return _validate_iso_timestamp(stripped, "authorization_timestamp")

    def to_json_line(self) -> str:
        return json.dumps(self.model_dump(mode="json"), sort_keys=True)

@dataclass(frozen=True)
class RollbackResult:

    status: Literal["RESTORED", "VALIDATION_FAILED", "RESTORATION_FAILED"]
    restored: bool
    lineage_id: str
    previous_active_version_id: str | None
    active_version_id: str | None
    target_version_id: str
    active_manifest: ActiveVersionManifest | None
    audit_recorded: bool
    audit_record: RollbackAuditRecord | None = None
    audit_error_code: str | None = None
    audit_error_message: str | None = None
    error_code: str | None = None
    error_message: str | None = None

@dataclass(frozen=True)
class InactiveVersionInspection:

    version_id: str
    classification: Literal[
        "interrupted_promotion_candidate",
        "historical_inactive",
        "corrupt_unrecoverable",
        "uncertain_provenance",
    ]
    recoverable: bool
    integrity_valid: bool
    encoder_compatible: bool | None
    parent_version_id: str | None
    added_class_name: str | None
    uncertainty_reason: str | None = None
    error_code: str | None = None
    error_message: str | None = None

@dataclass(frozen=True)
class VersionRecoveryReport:

    lineage_id: str
    active_version_id: str | None
    active_manifest_valid: bool
    finalized_versions: tuple[str, ...]
    inactive_versions: tuple[InactiveVersionInspection, ...]
    recoverable_versions: tuple[str, ...]
    audit_recorded: bool
    audit_error_code: str | None = None

@dataclass(frozen=True)
class LifecycleStageOutcome:

    stage_name: str
    status: Literal["SUCCEEDED", "FAILED", "SKIPPED"]
    passed: bool
    error_code: str | None = None
    error_message: str | None = None
    started_at: str = ""
    completed_at: str = ""
    details: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class EmbeddingExtractionSummary:

    num_flows: int
    embedding_dim: int
    flow_ids: tuple[int, ...]
    encoder_weights_unchanged: bool
    preprocessor_unchanged: bool

@dataclass(frozen=True)
class LifecycleIntegrityChecks:

    encoder_weights_unchanged: bool
    preprocessor_unchanged: bool
    baseline_bank_unchanged: bool
    candidate_bank_distinct: bool
    support_query_disjoint: bool
    approval_before_promotion: bool
    historical_versions_immutable: bool
    audit_consistent: bool

@dataclass(frozen=True)
class ContinualLifecycleReport:

    run_id: str
    experiment_id: str | None
    lineage_id: str
    started_at: str
    completed_at: str
    overall_status: Literal["SUCCEEDED", "FAILED", "REJECTED"]
    overall_passed: bool
    baseline_version_id: str | None
    active_version_initial: str | None
    candidate_version_id: str | None
    new_class_name: str
    added_classes: tuple[str, ...]
    reviewed_support_count: int
    support_flow_ids: tuple[int, ...]
    extraction_result: EmbeddingExtractionSummary | None
    adaptation_result_summary: dict[str, Any] | None
    regression_decision: Literal["APPROVE", "REJECT", "INCONCLUSIVE", "NOT_RUN"]
    regression_metrics: dict[str, Any] | None
    approval_validation_status: Literal["PASSED", "FAILED", "NOT_RUN"]
    approval_error_code: str | None
    promotion_result: PromotionResult | None
    active_version_after_promotion: str | None
    rollback_requested: bool
    rollback_authorization_status: Literal["PASSED", "FAILED", "NOT_REQUESTED", "NOT_RUN"]
    rollback_error_code: str | None
    rollback_result: RollbackResult | None
    active_version_after_rollback: str | None
    recovery_audit_report: VersionRecoveryReport | None
    integrity_checks: LifecycleIntegrityChecks
    audit_consistency_verified: bool
    audit_consistency_details: dict[str, Any]
    stage_outcomes: tuple[LifecycleStageOutcome, ...]
    error_code: str | None = None
    error_message: str | None = None
    skipped_scenarios: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    report_artifact_name: str | None = None

@dataclass(frozen=True)
class RepeatedLifecycleReport:

    run_id: str
    lineage_id: str
    initial_active_version: str | None
    step_reports: tuple[ContinualLifecycleReport, ...]
    added_classes: tuple[str, ...]
    active_version_after_promotions: str | None
    rollback_report: RollbackResult | None
    final_active_version: str | None
    final_recovery_report: VersionRecoveryReport | None
    encoder_weights_unchanged: bool
    all_steps_passed: bool
    report_artifact_name: str | None = None

