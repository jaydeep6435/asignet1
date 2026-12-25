
from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base


def _utc_now() -> datetime:
    return datetime.now(UTC)

class ModelLineageState(Base):

    __tablename__ = "model_lineage_states"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    lineage_id: Mapped[str] = mapped_column(String(128), nullable=False, unique=True, index=True)
    experiment_id: Mapped[str] = mapped_column(String(128), nullable=False)
    experiment_name: Mapped[str] = mapped_column(String(128), nullable=False)
    zero_day_protocol: Mapped[str] = mapped_column(String(32), nullable=False)
    baseline_origin: Mapped[str] = mapped_column(String(32), nullable=False)
    baseline_dataset_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("traffic_datasets.id", ondelete="RESTRICT"),
        nullable=True,
    )
    baseline_preprocessing_run_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("preprocessing_runs.id", ondelete="RESTRICT"),
        nullable=True,
    )
    baseline_source_sha256: Mapped[str] = mapped_column(String(64), nullable=False)

    active_version_id: Mapped[str] = mapped_column(String(32), nullable=False)
    previous_version_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="active")

    pending_target_version_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    pending_operation_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    pending_operator_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    pending_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_operation_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    last_operation_type: Mapped[str | None] = mapped_column(String(32), nullable=True)

    historical_support_ledger_json: Mapped[str] = mapped_column(Text, nullable=False)
    historical_support_ledger_sha256: Mapped[str] = mapped_column(String(64), nullable=False)

    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        onupdate=_utc_now,
    )

class AdaptationProposal(Base):

    __tablename__ = "adaptation_proposals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    proposal_uuid: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    lineage_id: Mapped[str] = mapped_column(
        String(128),
        ForeignKey("model_lineage_states.lineage_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    idempotency_key: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
        unique=True,
        index=True,
    )
    request_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)

    parent_version_id: Mapped[str] = mapped_column(String(32), nullable=False)
    candidate_version_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    new_class_name: Mapped[str] = mapped_column(String(128), nullable=False)
    normalized_class_name: Mapped[str] = mapped_column(String(128), nullable=False)
    assigned_class_id: Mapped[int | None] = mapped_column(Integer, nullable=True)

    support_dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("traffic_datasets.id", ondelete="RESTRICT"),
        nullable=False,
    )
    support_graph_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("traffic_graphs.id", ondelete="RESTRICT"),
        nullable=False,
    )
    support_preprocessing_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("preprocessing_runs.id", ondelete="RESTRICT"),
        nullable=False,
    )
    support_source_sha256: Mapped[str] = mapped_column(String(64), nullable=False)

    evaluation_dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("traffic_datasets.id", ondelete="RESTRICT"),
        nullable=False,
    )
    evaluation_graph_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("traffic_graphs.id", ondelete="RESTRICT"),
        nullable=False,
    )
    evaluation_preprocessing_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("preprocessing_runs.id", ondelete="RESTRICT"),
        nullable=False,
    )
    evaluation_source_sha256: Mapped[str] = mapped_column(String(64), nullable=False)

    support_identities_json: Mapped[str] = mapped_column(Text, nullable=False)
    support_flow_count: Mapped[int] = mapped_column(Integer, nullable=False)
    evaluation_identities_json: Mapped[str] = mapped_column(Text, nullable=False)
    evaluation_flow_count: Mapped[int] = mapped_column(Integer, nullable=False)
    reserved_identities_json: Mapped[str] = mapped_column(Text, nullable=False)
    reserved_flow_count: Mapped[int] = mapped_column(Integer, nullable=False)

    parent_model_fingerprint_json: Mapped[str] = mapped_column(Text, nullable=False)
    parent_model_fingerprint_sha256: Mapped[str] = mapped_column(String(64), nullable=False)

    min_support_shots: Mapped[int] = mapped_column(Integer, nullable=False, default=5)
    regression_gates_json: Mapped[str] = mapped_column(Text, nullable=False)

    regression_passed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    regression_report_json: Mapped[str] = mapped_column(Text, nullable=False)
    old_class_macro_f1_delta: Mapped[float | None] = mapped_column(Float, nullable=True)
    benign_as_attack_delta: Mapped[float | None] = mapped_column(Float, nullable=True)
    new_class_recall: Mapped[float | None] = mapped_column(Float, nullable=True)
    failed_gates_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")

    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending_review")
    proposed_by: Mapped[str] = mapped_column(String(128), nullable=False)
    proposal_reason: Mapped[str] = mapped_column(Text, nullable=False)
    proposal_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )

    approval_status: Mapped[str] = mapped_column(String(32), nullable=False, default="PENDING")
    reviewed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    approved_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    approval_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    approval_timestamp: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    promoted_version_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    promoted_manifest_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
        onupdate=_utc_now,
    )
