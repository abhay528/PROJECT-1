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
    ALLOWED_EXTENSIONS: set = {
        ".txt", ".csv", ".json", ".xml", ".html", ".py", ".js", ".css",
        ".log", ".md", ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".bmp",
        ".zip", ".tar", ".gz", ".mp3", ".mp4", ".wav", ".doc", ".docx",
        ".xls", ".xlsx", ".ppt", ".pptx", ".bin", ".dat", ".exe", ".dll", ".so",
    }

    class Config:
        env_file = ".env"


settings = Settings()
