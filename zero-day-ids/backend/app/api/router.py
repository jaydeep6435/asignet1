
from fastapi import APIRouter

from app.api.routes import alerts, detection, models, system, traffic

api_router = APIRouter()
api_router.include_router(system.router)
api_router.include_router(traffic.router)
api_router.include_router(models.router)
api_router.include_router(detection.router)
api_router.include_router(alerts.router)
