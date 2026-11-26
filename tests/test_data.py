"""Offline tests for the data layer: catalog, adapters (mocked HTTP), ingest, quality."""

from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from foresight.data import store
from foresight.data.catalog import SeriesSpec, load_catalog
from foresight.data.ingest import ingest_all, ingest_series, merge
from foresight.data.quality import missing_stats, outlier_count, quality_report
from foresight.data.sources.base import DataSource, to_long
from foresight.data.sources.fred import FredSource
from foresight.data.sources.openmeteo import OpenMeteoSource
from foresight.data.sources.yf import YFinanceSource
from foresight.data.validate import SchemaError, validate_frame

ROOT = Path(__file__).resolve().parents[1]


def _spec(**kw) -> SeriesSpec:
    base = dict(
        series_id="test_tmax",
        domain="weather",
        source="openmeteo",
        frequency="D",
        calendar="daily",
        unit="degC",
        timezone="Asia/Nicosia",
        description="t",
        start=date(2024, 1, 1),
        bounds=(-60, 60),
        params={"latitude": 35.0, "longitude": 33.0, "variable": "temperature_2m_max"},
    )
    base.update(kw)
    return SeriesSpec(**base)


# ---------- catalog ----------


def test_real_catalog_loads_and_is_consistent():
    cat = load_catalog(ROOT / "data" / "catalog.yaml")
    assert len(cat) == 36
    assert cat.domains() == ["macro", "markets", "weather"]
    assert len(cat.by_domain("weather")) == 24
    for s in cat.specs():
        if s.source == "openmeteo":
            assert {"latitude", "longitude", "variable"} <= s.params.keys()
        if s.source == "yfinance":
            assert "ticker" in s.params
        if s.source == "fred":
            assert "fred_id" in s.params
        if s.frequency == "M":
            assert s.calendar == "monthly"


def test_bad_bounds_rejected():
    with pytest.raises(ValueError):
        _spec(bounds=(10, 5))


# ---------- adapters ----------


def test_openmeteo_parses_and_drops_nulls_and_today():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(dict(request.url.params))
        return httpx.Response(
            200,
            json={
                "daily": {
                    "time": ["2024-01-01", "2024-01-02", "2024-01-03"],
                    "temperature_2m_max": [15.2, None, 17.0],
                }
            },
        )

    src = OpenMeteoSource(
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        now=lambda: datetime(2024, 1, 4, 12, tzinfo=UTC),
    )
    df = src.fetch(_spec(), date(2024, 1, 1), date(2024, 1, 10))
    assert df["y"].tolist() == [15.2, 17.0]
    assert seen["timezone"] == "Asia/Nicosia"
    assert seen["end_date"] == "2024-01-03"  # capped at yesterday local, never a partial day


def test_fred_first_release_params_and_missing_dot():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(dict(request.url.params))
        return httpx.Response(
            200,
            json={
                "observations": [
                    {"date": "2024-01-01", "value": "3.7"},
                    {"date": "2024-02-01", "value": "."},
                    {"date": "2024-03-01", "value": "3.9"},
                ]
            },
        )

    spec = _spec(
        series_id="us_unrate",
        domain="macro",
        source="fred",
        frequency="M",
        calendar="monthly",
        bounds=(0, 40),
        params={"fred_id": "UNRATE", "first_release": True},
    )
    src = FredSource("k", client=httpx.Client(transport=httpx.MockTransport(handler)))
    df = src.fetch(spec, date(2024, 1, 1), date(2024, 3, 31))
    assert df["y"].tolist() == [3.7, 3.9]
    assert seen["output_type"] == "4"


def test_fred_without_key_fails_clearly():
    with pytest.raises(Exception, match="FRED_API_KEY"):
        FredSource(None).fetch(
            _spec(source="fred", params={"fred_id": "X"}), date(2024, 1, 1), date(2024, 1, 2)
        )


def test_yfinance_uses_exchange_date_and_drops_today():
    idx = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"]).tz_localize(
        "America/New_York"
    )
    hist = pd.DataFrame({"Close": [100.0, 101.0, 102.0]}, index=idx)
    spec = _spec(
        series_id="sp500",
        domain="markets",
        source="yfinance",
        calendar="business",
        timezone="America/New_York",
        bounds=(1, 1e6),
        params={"ticker": "^GSPC"},
    )
    src = YFinanceSource(
        history_fn=lambda t, s, e: hist, now=lambda: datetime(2024, 1, 4, 18, tzinfo=UTC)
    )
    df = src.fetch(spec, date(2024, 1, 1), date(2024, 1, 4))
    assert df["ds"].dt.date.tolist() == [date(2024, 1, 2), date(2024, 1, 3)]


# ---------- validation ----------


def test_validate_rejects_out_of_bounds_and_duplicates():
    spec = _spec()
    ok = to_long("test_tmax", ["2024-01-01", "2024-01-02"], [10.0, 11.0])
    validate_frame(ok, spec)
    with pytest.raises(SchemaError, match="bounds"):
        validate_frame(to_long("test_tmax", ["2024-01-01"], [99.0]), spec)
    dup = pd.concat([ok, ok.iloc[[0]]], ignore_index=True)
    with pytest.raises(SchemaError):
        validate_frame(dup, spec)


# ---------- ingest ----------


class FakeSource(DataSource):
    """Serves a fixed 'truth' series; `truth` can be edited to simulate corrections."""

    name = "fake"

    def __init__(self, truth: pd.DataFrame):
        self.truth = truth
        self.calls: list[tuple[date, date]] = []

    def fetch(self, spec, start, end):
        self.calls.append((start, end))
        t = self.truth
        mask = (t["ds"] >= pd.Timestamp(start)) & (t["ds"] <= pd.Timestamp(end))
        return t[mask].reset_index(drop=True)


def _truth(n=60):
    ds = pd.date_range("2024-01-01", periods=n, freq="D")
    return to_long("test_tmax", ds, np.linspace(10, 20, n))


def test_ingest_is_idempotent_and_incremental(tmp_path):
    spec = _spec()
    src = FakeSource(_truth())
    r1 = ingest_series(spec, src, tmp_path, today=date(2024, 3, 31))
    assert r1.ok and r1.changed and r1.total_rows == 60
    before = store.series_path("test_tmax", tmp_path).read_bytes()
    r2 = ingest_series(spec, src, tmp_path, today=date(2024, 3, 31))
    assert r2.ok and not r2.changed and r2.total_rows == 60
    assert store.series_path("test_tmax", tmp_path).read_bytes() == before
    # second call only re-fetched the overlap window, not full history
    assert src.calls[1][0] > spec.start


def test_overlap_window_applies_corrections(tmp_path):
    spec = _spec()
    truth = _truth()
    src = FakeSource(truth.copy())
    ingest_series(spec, src, tmp_path, today=date(2024, 3, 31))
    src.truth.loc[src.truth.index[-2], "y"] = 42.0  # source revises a recent value
    r = ingest_series(spec, src, tmp_path, today=date(2024, 3, 31))
    assert r.changed
    assert store.load_series("test_tmax", tmp_path)["y"].iloc[-2] == 42.0


def test_merge_keeps_old_and_prefers_new():
    old = to_long("s", ["2024-01-01", "2024-01-02"], [1.0, 2.0])
    new = to_long("s", ["2024-01-02", "2024-01-03"], [20.0, 3.0])
    assert merge(old, new)["y"].tolist() == [1.0, 20.0, 3.0]


def test_failing_series_does_not_stop_others(tmp_path):
    class Boom(DataSource):
        name = "boom"

        def fetch(self, spec, start, end):
            raise RuntimeError("down")

    cat = load_catalog(ROOT / "data" / "catalog.yaml")
    ids = ["nicosia_tmax", "eurusd"]
    good = FakeSource(_truth())
    good.fetch = lambda spec, s, e: (
        _truth().assign(series_id=spec.series_id).astype({"series_id": "string"})
    )
    res = ingest_all(
        cat,
        series_ids=ids,
        data_dir=tmp_path,
        sources={"openmeteo": good, "yfinance": Boom()},
        today=date(2024, 3, 31),
    )
    assert [r.ok for r in res] == [True, False]
    assert "down" in res[1].error


# ---------- quality ----------


def test_missing_stats_daily_and_business():
    ds = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-05", "2024-01-06"]))
    assert missing_stats(ds, "daily") == (2, 2)
    # Mon 1 Jan .. Fri 5 Jan business days: 3rd and 4th missing (Sat 6th is not expected)
    assert missing_stats(ds, "business") == (2, 2)


def test_outlier_count_flags_spike_and_handles_zero_spread():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.normal(0, 1, 500).cumsum())
    y.iloc[250] += 50
    assert outlier_count(y) >= 1
    assert outlier_count(pd.Series([0.0] * 100)) is None


def test_quality_report_on_empty_store(tmp_path):
    cat = load_catalog(ROOT / "data" / "catalog.yaml")
    rep = quality_report(cat, tmp_path, today=date(2024, 1, 1))
    assert len(rep) == 36 and (rep["rows"] == 0).all()
