"""
Application settings — secrets must come from environment in production.
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    PROJECT_NAME: str = "MedReport AI"
    API_V1_STR: str = "/api"
    DATABASE_URL: str = "sqlite:///./medreport.db"
    UPLOAD_DIR: Path = Path("./storage/uploads")
    AUDIT_LOG_FILE: Path = Path("./storage/audit_log.jsonl")

    # SECURITY: override via SECRET_KEY env var in any shared/production environment
    SECRET_KEY: str = "medreport-ai-research-prototype-secret-key-change-in-prod-2026"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440

    # Optional cloud LLM keys (blank → template engine)
    GEMINI_API_KEY: str = ""
    QWEN_API_KEY: str = ""

    # When true, JWT required on protected routes (see security.AUTH_ENFORCE)
    AUTH_ENFORCE: bool = False

    # template = supported product path; lora = only if adapter weights present
    LLM_MODE: str = "template"

    # CORS: comma-separated origins; default * for local demo only
    CORS_ORIGINS: str = "*"

    @property
    def cors_origin_list(self):
        if self.CORS_ORIGINS.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]


settings = Settings()
