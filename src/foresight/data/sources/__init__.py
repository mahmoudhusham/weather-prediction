"""Adapters for Open-Meteo, FRED and yfinance behind one `DataSource` interface."""

from foresight.data.sources.base import DataSource, DataSourceError

__all__ = ["DataSource", "DataSourceError", "make_source"]


def make_source(name: str) -> DataSource:
    from foresight.config import get_settings

    if name == "openmeteo":
        from foresight.data.sources.openmeteo import OpenMeteoSource

        return OpenMeteoSource()
    if name == "fred":
        from foresight.data.sources.fred import FredSource

        key = get_settings().fred_api_key
        return FredSource(api_key=key.get_secret_value() if key else None)
    if name == "yfinance":
        from foresight.data.sources.yf import YFinanceSource

        return YFinanceSource()
    raise ValueError(f"Unknown source '{name}'")
