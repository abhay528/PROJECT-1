"""FastAPI application entry point."""

import logging
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.app.core.config import settings
from backend.app.api.routes import api_router
from backend.app.models.schemas import HealthResponse
from backend.app.services.compression_service import compression_service

logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.APP_TITLE,
    version=settings.APP_VERSION,
    description="AI-powered intelligent file compression system",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(api_router)

# Resolve frontend directory relative to project root
# main.py is at backend/app/main.py, so project root is 3 levels up
_project_root = Path(__file__).resolve().parent.parent.parent
_frontend_dir = _project_root / "frontend"

# Mount frontend static files if directory exists
if _frontend_dir.is_dir():
    app.mount("/frontend", StaticFiles(directory=str(_frontend_dir), html=True), name="frontend")


@app.on_event("startup")
async def startup_event():
    """Load ML model on application startup."""
    logger.info("Loading ML model...")
    compression_service.load_model()
    logger.info("ML model loaded successfully.")


@app.get("/", include_in_schema=False)
async def root():
    """Serve the frontend index.html."""
    index_path = _frontend_dir / "index.html"
    if index_path.is_file():
        return FileResponse(str(index_path))
    return {"message": "AI Compression System API", "docs": "/docs"}


@app.get("/api/health", response_model=HealthResponse, tags=["health"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(status="ok", version=settings.APP_VERSION)
