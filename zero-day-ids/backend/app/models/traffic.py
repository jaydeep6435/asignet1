
from datetime import UTC, datetime

from sqlalchemy import (
    DDL,
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    event,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.database.base import Base


def _utc_now() -> datetime:
    return datetime.now(UTC)

class TrafficDataset(Base):

    __tablename__ = "traffic_datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_path: Mapped[str] = mapped_column(String(512), nullable=False)
    file_hash: Mapped[str] = mapped_column(
        String(64),
        unique=True,
        nullable=False,
        index=True,
    )
    file_type: Mapped[str] = mapped_column(String(16), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="uploaded",
    )
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        index=True,
    )
    deletion_reason: Mapped[str | None] = mapped_column(String(255), nullable=True)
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

class PreprocessingRun(Base):

    __tablename__ = "preprocessing_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("traffic_datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    run_number: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="pending",
    )
    input_record_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    output_record_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    skipped_record_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    artifact_dir: Mapped[str | None] = mapped_column(String(512), nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    config_version: Mapped[str] = mapped_column(String(32), nullable=False, default="1.0.0")
    config_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

class TrafficGraph(Base):

    __tablename__ = "traffic_graphs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("traffic_datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    preprocessing_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("preprocessing_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    graph_number: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
        default="building",
    )
    node_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    edge_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    self_loop_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    has_timestamps: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    artifact_dir: Mapped[str | None] = mapped_column(String(512), nullable=True)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

class DatasetDeletionAudit(Base):

    __tablename__ = "dataset_deletion_audits"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("traffic_datasets.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    actor_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    artifact_cleanup_summary_json: Mapped[str] = mapped_column(Text, nullable=False)
    deleted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )

_TRG_DATASET_DELETION_AUDIT_NO_UPDATE = DDL(
    """
    CREATE TRIGGER IF NOT EXISTS trg_dataset_deletion_audits_no_update
    BEFORE UPDATE ON dataset_deletion_audits
    BEGIN
        SELECT RAISE(ABORT, 'dataset_deletion_audits is append-only and immutable');
    END;
    """
).execute_if(dialect="sqlite")

_TRG_DATASET_DELETION_AUDIT_NO_DELETE = DDL(
    """
    CREATE TRIGGER IF NOT EXISTS trg_dataset_deletion_audits_no_delete
    BEFORE DELETE ON dataset_deletion_audits
    BEGIN
        SELECT RAISE(ABORT, 'dataset_deletion_audits cannot be deleted');
    END;
    """
).execute_if(dialect="sqlite")

event.listen(DatasetDeletionAudit.__table__, "after_create", _TRG_DATASET_DELETION_AUDIT_NO_UPDATE)
event.listen(DatasetDeletionAudit.__table__, "after_create", _TRG_DATASET_DELETION_AUDIT_NO_DELETE)

class SystemResetAudit(Base):

    __tablename__ = "system_reset_audits"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    actor_id: Mapped[str] = mapped_column(String(128), nullable=False)
    backup_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    backup_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    deleted_counts_json: Mapped[str] = mapped_column(Text, nullable=False)
    cleanup_status: Mapped[str] = mapped_column(String(32), nullable=False, default="completed")
    reset_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )

_TRG_SYSTEM_RESET_AUDIT_NO_UPDATE = DDL(
    """
    CREATE TRIGGER IF NOT EXISTS trg_system_reset_audits_no_update
    BEFORE UPDATE ON system_reset_audits
    BEGIN
        SELECT RAISE(ABORT, 'system_reset_audits is append-only and immutable');
    END;
    """
).execute_if(dialect="sqlite")

_TRG_SYSTEM_RESET_AUDIT_NO_DELETE = DDL(
    """
    CREATE TRIGGER IF NOT EXISTS trg_system_reset_audits_no_delete
    BEFORE DELETE ON system_reset_audits
    BEGIN
        SELECT RAISE(ABORT, 'system_reset_audits cannot be deleted');
    END;
    """
).execute_if(dialect="sqlite")

event.listen(SystemResetAudit.__table__, "after_create", _TRG_SYSTEM_RESET_AUDIT_NO_UPDATE)
event.listen(SystemResetAudit.__table__, "after_create", _TRG_SYSTEM_RESET_AUDIT_NO_DELETE)
