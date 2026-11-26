"""Backtest harness, baselines and metrics."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from foresight.data.catalog import SeriesSpec
from foresight.eval.backtest import make_tasks
from foresight.eval.metrics import pinball, row_metrics, summarize
from foresight.models.baselines import climatology, naive, snaive
from foresight.models.common import QCOLS, QUANTILES, SeriesData, from_units, to_units


def weather_spec(**kw):
    base = dict(
        series_id="w",
        domain="weather",
        source="openmeteo",
        frequency="D",
        calendar="daily",
        unit="degC",
        timezone="UTC",
        description="w",
        start=date(2015, 1, 1),
        bounds=(-60, 60),
        params={},
    )
    base.update(kw)
    return SeriesSpec(**base)


def seasonal_series(spec=None, years=6, seed=0):
    spec = spec or weather_spec()
    ds = pd.date_range("2015-01-01", periods=365 * years, freq="D")
    rng = np.random.default_rng(seed)
    y = 20 + 10 * np.sin(2 * np.pi * ds.day_of_year / 365.25) + rng.normal(0, 2, len(ds))
    return SeriesData.from_frame(spec, pd.DataFrame({"series_id": "w", "ds": ds, "y": y}))


def test_units_roundtrip_daily_and_monthly():
    ds = pd.to_datetime(["2024-01-01", "2024-02-29"])
    assert list(from_units(to_units(ds, "D"), "D")) == list(ds)
    m = pd.to_datetime(["2024-01-01", "2024-12-01"])
    assert list(from_units(to_units(m, "M"), "M")) == list(m)


def test_pinball_known_values():
    y = np.array([1.0])
    q = np.array([[0.0]])
    assert pinball(y, q, [0.9])[0] == pytest.approx(0.9)  # under-forecast at high tau
    assert pinball(np.array([0.0]), np.array([[1.0]]), [0.9])[0] == pytest.approx(0.1)


def test_perfect_forecast_scores_zero():
    df = pd.DataFrame({"y_true": [5.0], "scale": [1.0], **{c: [5.0] for c in QCOLS}})
    rm = row_metrics(df)
    assert rm["ase"].iloc[0] == 0 and rm["crps_s"].iloc[0] == 0 and rm["cover80"].iloc[0] == 1


def test_tasks_only_include_observed_targets_within_data():
    sd = seasonal_series()
    start = sd.u[0] + 1000
    tasks = make_tasks(sd, start, start + 30, step=3, horizons=[1, 7])
    assert (tasks["target_u"] == tasks["origin_u"] + tasks["h"]).all()
    assert tasks["target_u"].max() <= sd.last_unit()
    assert len(tasks) == 11 * 2


@pytest.mark.parametrize("fn", [naive, snaive, climatology])
def test_baselines_ignore_the_future(fn):
    """Changing every value after the origin must not change the forecast."""
    sd = seasonal_series()
    t = sd.u[0] + 4 * 365
    origins = np.array([t, t])
    hs = np.array([1, 14])
    before = fn(sd, origins, hs)
    z = sd.z.copy()
    rng = np.random.default_rng(1)
    z[sd.u > t] += rng.normal(0, 50, (sd.u > t).sum())
    perturbed = SeriesData(sd.spec, sd.u, z, z)
    after = fn(perturbed, origins, hs)
    np.testing.assert_allclose(before, after)


def test_baseline_quantiles_are_sorted_and_cover_reasonably():
    sd = seasonal_series()
    tasks = make_tasks(sd, sd.u[0] + 4 * 365, sd.last_unit() - 1, step=5, horizons=[7])
    q = climatology(sd, tasks["origin_u"].to_numpy(), tasks["h"].to_numpy())
    assert (np.diff(q, axis=1) >= 0).all()
    tasks[QCOLS] = q
    tasks["scale"] = 1.0
    cov = summarize(tasks.assign(model="clim"), ["model"])["cover80"].iloc[0]
    assert 0.65 < cov < 0.95
    assert len(QUANTILES) == len(QCOLS) == 11
