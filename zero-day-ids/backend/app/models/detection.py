
from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    BigInteger,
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

class DetectionRun(Base):

    __tablename__ = "detection_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    dataset_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("traffic_datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    graph_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("traffic_graphs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    preprocessing_run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("preprocessing_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    run_number: Mapped[int] = mapped_column(Integer, nullable=False)
    idempotency_key: Mapped[str | None] = mapped_column(
        String(128),
        nullable=True,
        unique=True,
        index=True,
    )
    request_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)

    experiment_id: Mapped[str] = mapped_column(String(128), nullable=False)
    experiment_name: Mapped[str] = mapped_column(String(128), nullable=False)
    lineage_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    model_version_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    inference_mode: Mapped[str] = mapped_column(String(16), nullable=False, default="stage_a")
    zero_day_protocol: Mapped[str] = mapped_column(String(32), nullable=False)
    threshold: Mapped[float] = mapped_column(Float, nullable=False)

    status: Mapped[str] = mapped_column(String(32), nullable=False, default="running")
    total_flows: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    normal_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    known_attack_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    unknown_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    novel_attack_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    class_counts_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)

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
