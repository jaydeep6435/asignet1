
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.router import api_router
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import get_logger, setup_logging
from app.database.session import SessionLocal, init_db
from app.services.adaptation_service import recover_interrupted_adaptations
from app.services.detection_service import recover_interrupted_detections
from app.services.explainability_service import recover_interrupted_explanations
from app.services.model_lifecycle_service import ModelLifecycleManager
from app.services.preprocessing_service import recover_interrupted_processing

settings = get_settings()
setup_logging(settings.log_level)
logger = get_logger(__name__)

@asynccontextmanager
async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
    init_db()
    lifecycle_manager = ModelLifecycleManager()
    app_instance.state.model_lifecycle = lifecycle_manager
    with SessionLocal() as db:
        recover_interrupted_processing(db=db, settings=settings)
        recover_interrupted_detections(db=db, settings=settings)
        recover_interrupted_explanations(db=db, settings=settings)
        recover_interrupted_adaptations(db=db, settings=settings)
    lifecycle_manager.load_default_if_configured(settings)
    logger.info(
        "Starting %s v%s in '%s' environment",
        settings.app_name,
        settings.app_version,
        settings.environment,
    )
    yield
    lifecycle_manager.unload_model()
    logger.info("Shutting down %s", settings.app_name)

def create_application() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Backend API foundation for Self-Supervised Zero-Day Intrusion Detection "
            "for Unknown Cyber Attacks (Milestone 1)."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url=f"{settings.api_v1_prefix}/openapi.json",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)
    app.include_router(api_router, prefix=settings.api_v1_prefix)

    return app

app = create_application()
