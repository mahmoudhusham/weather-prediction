"""Project settings, read from environment variables and the `.env` file."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration in one place. Values come from `.env` or the environment."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    fred_api_key: SecretStr | None = Field(default=None, description="Free FRED API key.")
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen3.5:4b"
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    foresight_data_dir: Path = Path("data")
    random_seed: int = 42
    # Optional RSS headlines as LLM context (off by default; pasted text always works).
    rss_enabled: bool = False
    rss_feeds: str = "https://feeds.bbci.co.uk/news/business/rss.xml"

    @property
    def catalog_path(self) -> Path:
        return self.foresight_data_dir / "catalog.yaml"

    @property
    def raw_dir(self) -> Path:
        return self.foresight_data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.foresight_data_dir / "processed"

    @property
    def ledger_path(self) -> Path:
        return self.foresight_data_dir / "ledger.sqlite"


@lru_cache
def get_settings() -> Settings:
    return Settings()
