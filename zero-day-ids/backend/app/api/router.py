"""Top-level API v1 router registration."""

from fastapi import APIRouter

from app.api.routes import system, traffic

api_router = APIRouter()
api_router.include_router(system.router)
api_router.include_router(traffic.router)
