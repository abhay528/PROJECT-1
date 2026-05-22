"""API routes aggregation."""

from fastapi import APIRouter

from backend.app.api.routes.analyze import router as analyze_router
from backend.app.api.routes.compress import router as compress_router

api_router = APIRouter()
api_router.include_router(analyze_router)
api_router.include_router(compress_router)
