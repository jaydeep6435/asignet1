"""Service layer for system health and project metadata."""

from datetime import UTC, datetime

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.logging import get_logger
from app.database.session import check_database_connection
from app.ml.pipeline import PLANNED_ARCHITECTURE_STAGES
from app.schemas.system import HealthResponse, InfoResponse, PipelineStageInfo

logger = get_logger(__name__)


class SystemService:
    """Encapsulates system status and project metadata operations."""

    def get_health(self, settings: Settings, db: Session) -> HealthResponse:
        """Evaluate API and database connectivity status."""
        db_connected = check_database_connection(db)
        api_status = "healthy" if db_connected else "degraded"

        logger.debug(
            "Health check evaluated: status=%s database=%s",
            api_status,
            "connected" if db_connected else "disconnected",
        )

        return HealthResponse(
            status=api_status,
            application=settings.app_name,
            version=settings.app_version,
            environment=settings.environment,
            database="connected" if db_connected else "disconnected",
            timestamp=datetime.now(UTC),
        )

    def get_info(self, settings: Settings) -> InfoResponse:
        """Return project metadata, current milestone, and planned architecture."""
        stages = [
            PipelineStageInfo(
                order=stage.order,
                name=stage.name,
                status=stage.status,
                description=stage.description,
            )
            for stage in PLANNED_ARCHITECTURE_STAGES
        ]

        return InfoResponse(
            application=settings.app_name,
            project_title="Self-Supervised Zero-Day Intrusion Detection for Unknown Cyber Attacks",
            version=settings.app_version,
            environment=settings.environment,
            milestone="Milestone 1 — Project Foundation",
            ml_engine_status="not_implemented",
            summary=(
                "Foundational FastAPI backend, SQLite connectivity, and React SOC dashboard "
                "scaffold. Intrusion detection and ML pipeline modules are reserved for "
                "subsequent milestones."
            ),
            planned_architecture=stages,
        )
