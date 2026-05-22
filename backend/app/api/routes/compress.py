"""File compression endpoints."""

import json

from fastapi import APIRouter, UploadFile, Form, HTTPException
from fastapi.responses import Response
from typing import Optional

from backend.app.core.config import settings
from backend.app.core.security import file_validator
from backend.app.models.schemas import CompressionResponse, CompressionStats
from backend.app.services.compression_service import compression_service
from backend.app.services.file_service import FileService

router = APIRouter(prefix="/api", tags=["compression"])

file_service = FileService(settings.UPLOAD_DIR)


@router.post("/compress")
async def compress_file(file: UploadFile, algorithm: Optional[str] = Form(None)):
    """Compress an uploaded file and return the compressed bytes.

    Args:
        file: Uploaded file to compress.
        algorithm: Optional algorithm name to use instead of ML prediction.

    Returns:
        Response with compressed bytes as downloadable content.
    """
    data = await file.read()

    # Validate file size
    try:
        file_validator.validate_file_size(len(data), settings.MAX_FILE_SIZE_MB)
    except ValueError as e:
        raise HTTPException(status_code=413, detail=str(e))

    # Sanitize filename
    filename = file_validator.sanitize_filename(file.filename or "unnamed")

    # Compress
    try:
        compressed_data, stats = compression_service.compress_file(
            data, filename, algorithm
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Compression failed: {str(e)}")

    # Build download filename
    download_name = file_service.get_download_filename(
        filename, stats["algorithm_used"]
    )

    return Response(
        content=compressed_data,
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f'attachment; filename="{download_name}"',
            "X-Compression-Stats": json.dumps(stats),
        },
    )


@router.post("/compress/stats-only", response_model=CompressionResponse)
async def compress_file_stats_only(
    file: UploadFile, algorithm: Optional[str] = Form(None)
):
    """Compress a file and return only the compression statistics.

    Args:
        file: Uploaded file to compress.
        algorithm: Optional algorithm name to use.

    Returns:
        CompressionResponse with stats but without compressed bytes.
    """
    data = await file.read()

    # Validate file size
    try:
        file_validator.validate_file_size(len(data), settings.MAX_FILE_SIZE_MB)
    except ValueError as e:
        raise HTTPException(status_code=413, detail=str(e))

    # Sanitize filename
    filename = file_validator.sanitize_filename(file.filename or "unnamed")

    # Compress
    try:
        compressed_data, stats = compression_service.compress_file(
            data, filename, algorithm
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Compression failed: {str(e)}")

    return CompressionResponse(
        filename=filename,
        stats=CompressionStats(**stats),
        success=True,
        message=f"Compressed with {stats['algorithm_used']}",
    )
