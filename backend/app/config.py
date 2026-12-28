"""Runtime configuration. Everything comes from environment variables (see .env.example)."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DATAPULSE_", env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./data/datapulse.db"
    storage_dir: Path = Path("./data/storage")
    static_dir: Path | None = None  # built frontend; served by the API when set
    cors_origins: str = "http://localhost:5173"
    cookie_secure: bool = False  # set true behind HTTPS

    max_upload_mb: int = 25
    max_rows: int = 200_000
    max_columns: int = 200
    max_datasets_per_workspace: int = 25
    training_workers: int = 1
    max_active_jobs_per_workspace: int = 2

    # LLM: "none", "anthropic" or "openai" (any OpenAI-compatible endpoint)
    llm_provider: str = "none"
    llm_api_key: SecretStr | None = None
    llm_model: str = "claude-sonnet-5-6"
    llm_base_url: str | None = None
    llm_timeout_seconds: float = 45

    @property
    def llm_enabled(self) -> bool:
        return self.llm_provider != "none" and self.llm_api_key is not None


@lru_cache
def get_settings() -> Settings:
    return Settings()
