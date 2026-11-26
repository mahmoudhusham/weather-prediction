"""FRED / ALFRED. Monthly macro series use first-release values (no revision look-ahead)."""

from __future__ import annotations

from datetime import date

import httpx
import pandas as pd

from foresight.data.catalog import SeriesSpec
from foresight.data.sources.base import DataSource, DataSourceError, get_json, to_long

OBS_URL = "https://api.stlouisfed.org/fred/series/observations"


class FredSource(DataSource):
    name = "fred"

    def __init__(self, api_key: str | None, client: httpx.Client | None = None):
        self.api_key = api_key
        self.client = client or httpx.Client()

    def fetch(self, spec: SeriesSpec, start: date, end: date) -> pd.DataFrame:
        if not self.api_key:
            raise DataSourceError(
                "FRED_API_KEY is not set. Add it to .env "
                "(free key: https://fred.stlouisfed.org/docs/api/api_key.html)."
            )
        params: dict[str, object] = {
            "series_id": spec.params["fred_id"],
            "api_key": self.api_key,
            "file_type": "json",
            "observation_start": start.isoformat(),
            "observation_end": end.isoformat(),
        }
        if spec.params.get("first_release"):
            # ALFRED: output_type=4 means "initial release only", across all vintages.
            params |= {
                "realtime_start": "1776-07-04",
                "realtime_end": "9999-12-31",
                "output_type": 4,
            }
        data = get_json(self.client, OBS_URL, params)
        obs = data.get("observations")
        if obs is None:
            raise DataSourceError(f"FRED returned no observations for {spec.series_id}")
        if not obs:
            return to_long(spec.series_id, [], [])
        df = pd.DataFrame(obs)
        value_col = "value" if "value" in df.columns else _vintage_col(df, spec.params["fred_id"])
        # FRED uses "." for missing values (e.g. bond-market holidays).
        values = pd.to_numeric(df[value_col].replace(".", None), errors="coerce")
        return to_long(spec.series_id, df["date"], values)


def _vintage_col(df: pd.DataFrame, fred_id: str) -> str:
    cols = [c for c in df.columns if str(c).startswith(fred_id)]
    if not cols:
        raise DataSourceError(f"Unexpected FRED columns: {list(df.columns)}")
    return cols[0]
