"""File analysis endpoint."""

import json

from fastapi import APIRouter, UploadFile, HTTPException

from backend.app.core.config import settings
from backend.app.core.security import file_validator
from backend.app.models.schemas import AnalysisResult
from backend.app.services.compression_service import compression_service

router = APIRouter(prefix="/api", tags=["analysis"])


@router.post("/analyze", response_model=AnalysisResult)
async def analyze_file(file: UploadFile):
    """Analyze an uploaded file and predict the best compression algorithm.

    Args:
        file: Uploaded file to analyze.

    Returns:
        AnalysisResult with file statistics and algorithm prediction.
    """
    data = await file.read()

    # Validate file size
    try:
        file_validator.validate_file_size(len(data), settings.MAX_FILE_SIZE_MB)
    except ValueError as e:
        raise HTTPException(status_code=413, detail=str(e))

    # Sanitize filename
    filename = file_validator.sanitize_filename(file.filename or "unnamed")

    # Analyze
    result = compression_service.analyze_file(data, filename)
    return AnalysisResult(**result)
