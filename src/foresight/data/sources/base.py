"""The `DataSource` interface and a small HTTP helper with retries."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from datetime import date
from typing import Any

import httpx
import pandas as pd

from foresight.data.catalog import SeriesSpec

COLUMNS = ["series_id", "ds", "y"]


class DataSourceError(RuntimeError):
    """Raised when a source cannot return data for a series."""


class DataSource(ABC):
    """Every source returns a long-format frame: series_id, ds (naive date), y (float)."""

    name: str

    @abstractmethod
    def fetch(self, spec: SeriesSpec, start: date, end: date) -> pd.DataFrame:
        """Return observations with start <= ds <= end, sorted by ds."""


def to_long(series_id: str, ds: Any, y: Any) -> pd.DataFrame:
    """Build a clean long-format frame; rows with missing y are dropped."""
    df = pd.DataFrame({"ds": pd.to_datetime(pd.Series(ds)), "y": pd.to_numeric(pd.Series(y))})
    df = df.dropna(subset=["y"])
    df["ds"] = df["ds"].dt.normalize().astype("datetime64[ns]")
    df["y"] = df["y"].astype("float64")
    df.insert(0, "series_id", pd.Series([series_id] * len(df), dtype="string", index=df.index))
    return df.sort_values("ds").reset_index(drop=True)[COLUMNS]


def get_json(
    client: httpx.Client,
    url: str,
    params: dict[str, Any],
    retries: int = 4,
    backoff_s: float = 2.0,
    rate_limit_wait_s: float = 65.0,
) -> Any:
    """GET with retries on network errors, 5xx and 429 (rate limit: wait about a minute)."""
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = client.get(url, params=params, timeout=60.0)
        except httpx.TransportError as e:
            last_err = e
            time.sleep(backoff_s * (2**attempt))
            continue
        if resp.status_code == 429:
            last_err = DataSourceError(f"rate limited by {url}")
            time.sleep(rate_limit_wait_s)
            continue
        if resp.status_code >= 500:
            last_err = DataSourceError(f"HTTP {resp.status_code} from {url}")
            time.sleep(backoff_s * (2**attempt))
            continue
        if resp.status_code >= 400:
            # Never echo params: they can contain the API key.
            raise DataSourceError(f"HTTP {resp.status_code} from {url}: {resp.text[:300]}")
        return resp.json()
    raise DataSourceError(f"giving up on {url} after {retries + 1} attempts: {last_err}")
