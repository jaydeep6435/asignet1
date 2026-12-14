"""Application configuration loaded from environment variables."""

import json
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized backend settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = Field(default="Zero-Day IDS", description="Application name")
    app_version: str = Field(default="0.1.0", description="Application semantic version")
    environment: str = Field(default="development", description="Runtime environment")
    debug: bool = Field(default=True, description="Enable debug behavior")
    api_v1_prefix: str = Field(default="/api/v1", description="API v1 route prefix")

    host: str = Field(default="127.0.0.1", description="Bind host")
    port: int = Field(default=8000, description="Bind port")

    log_level: str = Field(default="INFO", description="Application log level")
    database_url: str = Field(
        default="sqlite:///./zero_day_ids.db",
        description="SQLAlchemy database connection string",
    )
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        description="Comma-separated or JSON array of allowed CORS origins",
    )

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse configured CORS origins into a clean list of origin strings."""
        raw = self.cors_origins.strip()
        if not raw:
            return []
        if raw.startswith("["):
            parsed = json.loads(raw)
            return [str(item).strip() for item in parsed if str(item).strip()]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
