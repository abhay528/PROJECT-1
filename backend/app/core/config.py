"""Application configuration using pydantic-settings."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    MAX_FILE_SIZE_MB: int = 50
    UPLOAD_DIR: str = "./uploads"
    MODEL_PATH: str = "./backend/app/ml/model/compressor_model.joblib"
    DEBUG: bool = False
    APP_TITLE: str = "AI Compression System"
    APP_VERSION: str = "1.0.0"

    class Config:
        env_file = ".env"


settings = Settings()
