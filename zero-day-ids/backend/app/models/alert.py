
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    DDL,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    event,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base


def _utc_now() -> datetime:
    return datetime.now(UTC)

class DetectionRunProvenance(Base):

    __tablename__ = "detection_run_provenances"
    __table_args__ = (
        CheckConstraint(
            "inference_mode IN ('stage_a', 'stage_b')",
            name="ck_det_prov_inference_mode_valid",
        ),
        CheckConstraint(
            "alerts_generated_count >= 0 AND alerts_suppressed_count >= 0",
            name="ck_det_prov_alert_counts_non_negative",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    detection_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("detection_runs.id", ondelete="RESTRICT"),
        nullable=False,
        unique=True,
        index=True,
    )
    dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("traffic_datasets.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    graph_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("traffic_graphs.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    preprocessing_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("preprocessing_runs.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    experiment_id: Mapped[str] = mapped_column(String(128), nullable=False)
    experiment_name: Mapped[str] = mapped_column(String(128), nullable=False)
    lineage_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    model_version_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    inference_mode: Mapped[str] = mapped_column(String(16), nullable=False)
    zero_day_protocol: Mapped[str] = mapped_column(String(32), nullable=False)
    threshold: Mapped[float] = mapped_column(Float, nullable=False)

    bundle_provenance_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    checkpoint_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    artifact_file_hashes_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    runtime_state_hashes_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    predictions_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    summary_sha256: Mapped[str] = mapped_column(String(64), nullable=False)

    alerts_generated_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    alerts_suppressed_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    alert_policy_version: Mapped[str] = mapped_column(String(32), nullable=False, default="1.0.0")

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )

class Alert(Base):

    __tablename__ = "alerts"
    __table_args__ = (
        UniqueConstraint("detection_run_id", "flow_id", name="uq_alerts_detection_run_flow"),
        CheckConstraint(
            "alert_type IN ('KNOWN_ATTACK', 'NOVEL_ATTACK', 'ZERO_DAY_CANDIDATE')",
            name="ck_alerts_type_valid",
        ),
        CheckConstraint(
            "predicted_category IN ('KNOWN_ATTACK', 'NOVEL_ATTACK', 'UNKNOWN')",
            name="ck_alerts_predicted_category_valid",
        ),
        CheckConstraint(
            "triage_priority IN ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL')",
            name="ck_alerts_triage_priority_valid",
        ),
        CheckConstraint(
            "status IN ('NEW', 'ACKNOWLEDGED', 'INVESTIGATING', 'RESOLVED', 'FALSE_POSITIVE')",
            name="ck_alerts_status_valid",
        ),
        CheckConstraint(
            "analyst_verdict IN ('UNREVIEWED', 'CONFIRMED_KNOWN_ATTACK', 'CONFIRMED_ZERO_DAY', 'BENIGN_FALSE_POSITIVE', 'INCONCLUSIVE')",
            name="ck_alerts_verdict_valid",
        ),
        CheckConstraint(
            "(predicted_category != 'UNKNOWN') OR (predicted_class IS NULL AND is_model_confirmed_attack = 0)",
            name="ck_alerts_unknown_unconfirmed",
        ),
        CheckConstraint(
            "(predicted_category NOT IN ('KNOWN_ATTACK', 'NOVEL_ATTACK')) OR (predicted_class IS NOT NULL AND is_model_confirmed_attack = 1)",
            name="ck_alerts_known_novel_confirmed",
        ),
        CheckConstraint(
            "(status != 'NEW') OR (analyst_verdict = 'UNREVIEWED' AND confirmed_attack_label IS NULL)",
            name="ck_alerts_new_state",
        ),
        CheckConstraint(
            "(status NOT IN ('ACKNOWLEDGED', 'INVESTIGATING')) OR (analyst_verdict IN ('UNREVIEWED', 'CONFIRMED_KNOWN_ATTACK', 'CONFIRMED_ZERO_DAY', 'INCONCLUSIVE'))",
            name="ck_alerts_active_review_state",
        ),
        CheckConstraint(
            "(status != 'RESOLVED') OR (analyst_verdict IN ('CONFIRMED_KNOWN_ATTACK', 'CONFIRMED_ZERO_DAY', 'INCONCLUSIVE'))",
            name="ck_alerts_resolved_state",
        ),
        CheckConstraint(
            "(status != 'FALSE_POSITIVE') OR (analyst_verdict = 'BENIGN_FALSE_POSITIVE' AND confirmed_attack_label IS NULL)",
            name="ck_alerts_false_positive_state",
        ),
        CheckConstraint(
            "(confirmed_attack_label IS NULL) OR (analyst_verdict IN ('CONFIRMED_KNOWN_ATTACK', 'CONFIRMED_ZERO_DAY'))",
            name="ck_alerts_confirmed_label_requires_verdict",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    alert_uid: Mapped[str] = mapped_column(String(36), nullable=False, unique=True, index=True)

    detection_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("detection_runs.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("traffic_datasets.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    graph_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("traffic_graphs.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    preprocessing_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("preprocessing_runs.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    flow_id: Mapped[int] = mapped_column(BigInteger, nullable=False, index=True)
    edge_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    dedup_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False, index=True)

    src_ip: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    dst_ip: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    src_port: Mapped[int] = mapped_column(Integer, nullable=False)
    dst_port: Mapped[int] = mapped_column(Integer, nullable=False)
    protocol: Mapped[str] = mapped_column(String(16), nullable=False)
    flow_start_ts: Mapped[float | None] = mapped_column(Float, nullable=True)
    flow_end_ts: Mapped[float | None] = mapped_column(Float, nullable=True)

    alert_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    predicted_category: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    predicted_class: Mapped[str | None] = mapped_column(String(128), nullable=True)
    is_model_confirmed_attack: Mapped[bool] = mapped_column(Boolean, nullable=False)
    max_similarity: Mapped[float] = mapped_column(Float, nullable=False)
    threshold: Mapped[float] = mapped_column(Float, nullable=False)
    score_margin: Mapped[float] = mapped_column(Float, nullable=False)
    triage_priority: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    priority_basis: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        default="model_score_margin_heuristic",
    )
    priority_rationale: Mapped[str] = mapped_column(Text, nullable=False)

    experiment_id: Mapped[str] = mapped_column(String(128), nullable=False)
    lineage_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    model_version_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    inference_mode: Mapped[str] = mapped_column(String(16), nullable=False)
    bundle_provenance_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)

    status: Mapped[str] = mapped_column(String(24), nullable=False, default="NEW", index=True)
    analyst_verdict: Mapped[str] = mapped_column(String(32), nullable=False, default="UNREVIEWED")
    confirmed_attack_label: Mapped[str | None] = mapped_column(String(128), nullable=True)
    analyst_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    assigned_to: Mapped[str | None] = mapped_column(String(128), nullable=True)
    last_updated_by: Mapped[str | None] = mapped_column(String(128), nullable=True)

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
    acknowledged_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    resolved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    audit_events: Mapped[list[AlertAuditEvent]] = relationship(
        "AlertAuditEvent",
        order_by="AlertAuditEvent.id",
        viewonly=True,
    )

class AlertAuditEvent(Base):

    __tablename__ = "alert_audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    alert_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("alerts.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    event_type: Mapped[str] = mapped_column(String(32), nullable=False)
    old_status: Mapped[str | None] = mapped_column(String(24), nullable=True)
    new_status: Mapped[str] = mapped_column(String(24), nullable=False)
    old_verdict: Mapped[str | None] = mapped_column(String(32), nullable=True)
    new_verdict: Mapped[str | None] = mapped_column(String(32), nullable=True)
    old_confirmed_label: Mapped[str | None] = mapped_column(String(128), nullable=True)
    new_confirmed_label: Mapped[str | None] = mapped_column(String(128), nullable=True)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    actor_id: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )

_TRG_DET_PROV_NO_DELETE = DDL(
    """
    CREATE TRIGGER IF NOT EXISTS trg_detection_run_provenances_no_delete
    BEFORE DELETE ON detection_run_provenances
    BEGIN
        SELECT RAISE(ABORT, 'detection_run_provenances history cannot be deleted');
    END;
    """
).execute_if(dialect="sqlite")

_TRG_DET_PROV_NO_UPDATE = DDL(
    """
    CREATE TRIGGER IF NOT EXISTS trg_detection_run_provenances_no_update
    BEFORE UPDATE ON detection_run_provenances
    BEGIN
        SELECT RAISE(ABORT, 'detection_run_provenances is immutable once persisted');
    END;
    """
).execute_if(dialect="sqlite")

_TRG_ALERTS_NO_DELETE = DDL(
    """
    CREATE TRIGGER IF NOT EXISTS trg_alerts_no_delete
    BEFORE DELETE ON alerts
    BEGIN
        SELECT RAISE(ABORT, 'alerts history cannot be deleted');
    END;
    """
).execute_if(dialect="sqlite")

_TRG_ALERTS_IMMUTABLE_EVIDENCE = DDL(
    """
    CREATE TRIGGER IF NOT EXISTS trg_alerts_immutable_evidence
    BEFORE UPDATE ON alerts
    WHEN (
        OLD.id IS NOT NEW.id
        OR OLD.alert_uid IS NOT NEW.alert_uid
        OR OLD.detection_run_id IS NOT NEW.detection_run_id
        OR OLD.dataset_id IS NOT NEW.dataset_id
        OR OLD.graph_id IS NOT NEW.graph_id
        OR OLD.preprocessing_run_id IS NOT NEW.preprocessing_run_id
        OR OLD.flow_id IS NOT NEW.flow_id
        OR OLD.edge_id IS NOT NEW.edge_id
        OR OLD.dedup_fingerprint IS NOT NEW.dedup_fingerprint
        OR OLD.src_ip IS NOT NEW.src_ip
        OR OLD.dst_ip IS NOT NEW.dst_ip
        OR OLD.src_port IS NOT NEW.src_port
        OR OLD.dst_port IS NOT NEW.dst_port
        OR OLD.protocol IS NOT NEW.protocol
        OR OLD.flow_start_ts IS NOT NEW.flow_start_ts
        OR OLD.flow_end_ts IS NOT NEW.flow_end_ts
        OR OLD.alert_type IS NOT NEW.alert_type
        OR OLD.predicted_category IS NOT NEW.predicted_category
        OR OLD.predicted_class IS NOT NEW.predicted_class
        OR OLD.is_model_confirmed_attack IS NOT NEW.is_model_confirmed_attack
        OR OLD.max_similarity IS NOT NEW.max_similarity
        OR OLD.threshold IS NOT NEW.threshold
        OR OLD.score_margin IS NOT NEW.score_margin
        OR OLD.triage_priority IS NOT NEW.triage_priority
        OR OLD.priority_basis IS NOT NEW.priority_basis
        OR OLD.priority_rationale IS NOT NEW.priority_rationale
        OR OLD.experiment_id IS NOT NEW.experiment_id
        OR OLD.lineage_id IS NOT NEW.lineage_id
        OR OLD.model_version_id IS NOT NEW.model_version_id
        OR OLD.inference_mode IS NOT NEW.inference_mode
        OR OLD.bundle_provenance_sha256 IS NOT NEW.bundle_provenance_sha256
        OR OLD.created_at IS NOT NEW.created_at
    )
    BEGIN
        SELECT RAISE(ABORT, 'Immutable model prediction, flow traceability, and provenance fields on alerts cannot be modified');
    END;
    """
).execute_if(dialect="sqlite")

_TRG_AUDIT_NO_UPDATE = DDL(
    """
    CREATE TRIGGER IF NOT EXISTS trg_alert_audit_events_no_update
    BEFORE UPDATE ON alert_audit_events
    BEGIN
        SELECT RAISE(ABORT, 'alert_audit_events is append-only and immutable');
    END;
    """
).execute_if(dialect="sqlite")

_TRG_AUDIT_NO_DELETE = DDL(
    """
    CREATE TRIGGER IF NOT EXISTS trg_alert_audit_events_no_delete
    BEFORE DELETE ON alert_audit_events
    BEGIN
        SELECT RAISE(ABORT, 'alert_audit_events cannot be deleted');
    END;
    """
).execute_if(dialect="sqlite")

event.listen(DetectionRunProvenance.__table__, "after_create", _TRG_DET_PROV_NO_DELETE)
event.listen(DetectionRunProvenance.__table__, "after_create", _TRG_DET_PROV_NO_UPDATE)
event.listen(Alert.__table__, "after_create", _TRG_ALERTS_NO_DELETE)
event.listen(Alert.__table__, "after_create", _TRG_ALERTS_IMMUTABLE_EVIDENCE)
event.listen(AlertAuditEvent.__table__, "after_create", _TRG_AUDIT_NO_UPDATE)
event.listen(AlertAuditEvent.__table__, "after_create", _TRG_AUDIT_NO_DELETE)

def _forbid_orm_delete(_mapper: Any, _connection: Any, target: object) -> None:
    raise ValueError(f"{type(target).__name__} records are immutable historical records and cannot be deleted.")

def _forbid_orm_immutable_update(_mapper: Any, _connection: Any, target: object) -> None:
    raise ValueError(f"{type(target).__name__} records are append-only/immutable and cannot be updated.")

event.listen(DetectionRunProvenance, "before_delete", _forbid_orm_delete)
event.listen(DetectionRunProvenance, "before_update", _forbid_orm_immutable_update)
event.listen(Alert, "before_delete", _forbid_orm_delete)
event.listen(AlertAuditEvent, "before_delete", _forbid_orm_delete)
event.listen(AlertAuditEvent, "before_update", _forbid_orm_immutable_update)
