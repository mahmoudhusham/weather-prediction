"""Yahoo Finance via yfinance: FX, indices, commodities, crypto (unadjusted daily close)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from foresight.data.catalog import SeriesSpec
from foresight.data.sources.base import DataSource, DataSourceError, to_long

HistoryFn = Callable[[str, date, date], pd.DataFrame]


def _yf_history(ticker: str, start: date, end_exclusive: date) -> pd.DataFrame:
    import yfinance as yf

    return yf.Ticker(ticker).history(
        start=start.isoformat(),
        end=end_exclusive.isoformat(),
        interval="1d",
        auto_adjust=False,
        actions=False,
        raise_errors=True,
    )


class YFinanceSource(DataSource):
    name = "yfinance"

    def __init__(
        self,
        history_fn: HistoryFn | None = None,
        now: Callable[[], datetime] | None = None,
    ):
        self.history_fn = history_fn or _yf_history
        self.now = now or (lambda: datetime.now(tz=UTC))

    def fetch(self, spec: SeriesSpec, start: date, end: date) -> pd.DataFrame:
        ticker = spec.params["ticker"]
        try:
            hist = self.history_fn(ticker, start, end + timedelta(days=1))
        except Exception as e:  # yfinance raises many exception types
            raise DataSourceError(f"yfinance failed for {ticker}: {e}") from e
        if hist is None or hist.empty or "Close" not in hist.columns:
            raise DataSourceError(f"yfinance returned no data for {ticker}")
        idx = pd.DatetimeIndex(hist.index)
        local = idx.tz_convert(spec.timezone) if idx.tz is not None else idx
        ds = pd.DatetimeIndex(pd.to_datetime(local.date))
        # Drop today's bar: during the session it is a partial, still-moving "close".
        today_local = self.now().astimezone(ZoneInfo(spec.timezone)).date()
        keep = (
            (ds < pd.Timestamp(today_local))
            & (ds >= pd.Timestamp(start))
            & (ds <= pd.Timestamp(end))
        )
        out = to_long(spec.series_id, ds[keep], hist["Close"].to_numpy()[keep])
        # Yahoo occasionally emits two rows for one date (timezone quirks); keep the last.
        return out.drop_duplicates("ds", keep="last").reset_index(drop=True)
