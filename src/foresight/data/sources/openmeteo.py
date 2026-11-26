"""Open-Meteo historical archive (ERA5-based reanalysis). No API key needed."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from foresight.data.catalog import SeriesSpec
from foresight.data.sources.base import DataSource, DataSourceError, get_json, to_long

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


class OpenMeteoSource(DataSource):
    name = "openmeteo"

    def __init__(
        self,
        client: httpx.Client | None = None,
        now: Callable[[], datetime] | None = None,
    ):
        self.client = client or httpx.Client()
        self.now = now or (lambda: datetime.now(tz=UTC))

    def fetch(self, spec: SeriesSpec, start: date, end: date) -> pd.DataFrame:
        p = spec.params
        # The archive serves a partial value for the current local day: only ask for
        # days that are complete in the city's timezone.
        yesterday_local = self.now().astimezone(ZoneInfo(spec.timezone)).date() - timedelta(days=1)
        end = min(end, yesterday_local)
        if end < start:
            return to_long(spec.series_id, [], [])
        params = {
            "latitude": p["latitude"],
            "longitude": p["longitude"],
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "daily": p["variable"],
            # Daily aggregates over the city's LOCAL calendar day (catalog rule).
            "timezone": spec.timezone,
        }
        data = get_json(self.client, ARCHIVE_URL, params)
        daily = data.get("daily") or {}
        if "time" not in daily or p["variable"] not in daily:
            raise DataSourceError(f"Open-Meteo returned no '{p['variable']}' for {spec.series_id}")
        # Recent days not yet in the archive come back as null and are dropped.
        return to_long(spec.series_id, daily["time"], daily[p["variable"]])
