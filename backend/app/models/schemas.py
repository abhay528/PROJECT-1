"""Pydantic v2 schemas for API request/response models."""

from pydantic import BaseModel


class CompressionStats(BaseModel):
    """Statistics from a compression operation."""

    original_size: int
    compressed_size: int
    compression_ratio: float
    space_saved_bytes: int
    space_saved_percent: float
    algorithm_used: str
    time_taken_ms: float
    predicted_algorithm: str
    confidence: float


class CompressionResponse(BaseModel):
    """Response for compression endpoint."""

    filename: str
    stats: CompressionStats
    success: bool
    message: str = ""


class AnalysisResult(BaseModel):
    """Result of file analysis."""

    filename: str
    file_type: str
    file_size: int
    shannon_entropy: float
    compressibility_score: float
    printable_char_ratio: float
    null_byte_ratio: float
    unique_byte_count: int
    predicted_algorithm: str
    confidence: float
    algorithm_probabilities: dict[str, float]
    entropy_level: str
    is_compressible: bool


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str
