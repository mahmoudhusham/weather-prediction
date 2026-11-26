"""Settings load from the environment, and secrets are never printed."""

from pathlib import Path

from foresight.config import Settings


def test_defaults_without_env_file(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    settings = Settings(_env_file=None)
    assert settings.ollama_host == "http://localhost:11434"
    assert settings.catalog_path == Path("data") / "catalog.yaml"


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "some-model:1b")
    monkeypatch.setenv("FRED_API_KEY", "secret-value")
    settings = Settings(_env_file=None)
    assert settings.ollama_model == "some-model:1b"
    assert settings.fred_api_key is not None
    assert settings.fred_api_key.get_secret_value() == "secret-value"
    assert "secret-value" not in repr(settings)
