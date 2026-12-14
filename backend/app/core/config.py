from functools import lru_cache
from typing import Annotated

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    APP_NAME: str = "SupportIQ"
    APP_ENV: str = "development"
    DEBUG: bool = False
    API_V1_PREFIX: str = "/api/v1"

    # NoDecode lets the validator accept the documented comma-separated env value.
    CORS_ORIGINS: Annotated[list[str], NoDecode] = ["http://localhost:5173"]

    DATABASE_URL: str = "postgresql+psycopg://postgres:postgres@localhost:5432/supportiq"

    # Development-only fallback. Production must provide a unique secret of at least
    # 32 characters through the environment.
    SECRET_KEY: str = "development-only-change-this-secret-before-deployment"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    MODEL_ARTIFACTS_BASE_DIR: str = "ml/checkpoints"

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @field_validator("ACCESS_TOKEN_EXPIRE_MINUTES")
    @classmethod
    def validate_token_expiry(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("ACCESS_TOKEN_EXPIRE_MINUTES must be greater than zero.")
        return value

    @model_validator(mode="after")
    def validate_production_secret(self) -> "Settings":
        if self.APP_ENV.strip().lower() in {"production", "prod"}:
            if (
                len(self.SECRET_KEY) < 32
                or self.SECRET_KEY.startswith("development-only")
                or self.SECRET_KEY == "change-me-in-production"
            ):
                raise ValueError(
                    "Production requires a unique SECRET_KEY with at least 32 characters."
                )
        return self


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
