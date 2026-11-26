"""Rule 1: no look-ahead. Perturbing every value after the origin must not change the forecast."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from foresight.data.catalog import SeriesSpec
from foresight.models import lgbm_quantile
from foresight.models.common import SeriesData
from foresight.models.features import build_features
from foresight.models.lgbm_quantile import LGBMQuantileForecaster


def _series(sid: str, seed: int, years: int = 7) -> SeriesData:
    spec = SeriesSpec(
        series_id=sid,
        domain="weather",
        source="openmeteo",
        frequency="D",
        calendar="daily",
        unit="degC",
        timezone="UTC",
        description=sid,
        start=date(2015, 1, 1),
        bounds=(-60, 60),
    )
    ds = pd.date_range("2015-01-01", periods=365 * years, freq="D")
    rng = np.random.default_rng(seed)
    ar = np.zeros(len(ds))
    for i in range(1, len(ds)):
        ar[i] = 0.8 * ar[i - 1] + rng.normal(0, 1.5)
    y = 18 + 9 * np.sin(2 * np.pi * (ds.day_of_year - 100) / 365.25) + ar
    return SeriesData.from_frame(spec, pd.DataFrame({"series_id": sid, "ds": ds, "y": y}))


def _perturb_after(sd: SeriesData, t: int, seed: int = 99) -> SeriesData:
    z = sd.z.copy()
    after = sd.u > t
    z[after] = np.random.default_rng(seed).normal(0, 30, after.sum())
    return SeriesData(sd.spec, sd.u.copy(), z.copy(), z.copy())


@pytest.fixture(scope="module")
def fitted():
    data = {"a": _series("a", 1), "b": _series("b", 2)}
    old = dict(lgbm_quantile.LGBM_PARAMS)
    lgbm_quantile.LGBM_PARAMS.update(n_estimators=25, num_leaves=15, min_child_samples=20)
    try:
        u0 = data["a"].u[0]
        model = LGBMQuantileForecaster("weather").fit(
            data, fit_cutoff_u=u0 + 4 * 365, calib_end_u=u0 + 5 * 365, log=lambda *_: None
        )
    finally:
        lgbm_quantile.LGBM_PARAMS.clear()
        lgbm_quantile.LGBM_PARAMS.update(old)
    return data, model


def test_features_ignore_future_values():
    sd = _series("a", 1)
    t = sd.u[0] + 5 * 365 + 17
    o = np.array([t] * 9)
    h = np.array([1, 2, 3, 5, 7, 10, 14, 21, 30])
    X1, z1, s1 = build_features(sd, o, h, 0, with_clim=True)
    X2, z2, s2 = build_features(_perturb_after(sd, t), o, h, 0, with_clim=True)
    pd.testing.assert_frame_equal(X1, X2)
    np.testing.assert_array_equal(z1, z2)
    np.testing.assert_array_equal(s1, s2)


def test_lgbm_forecast_ignores_future_values(fitted):
    data, model = fitted
    sd = data["a"]
    for t in [sd.u[0] + 5 * 365 + 3, sd.u[0] + 6 * 365 + 200]:
        o = np.array([t] * 4)
        h = np.array([1, 7, 14, 30])
        before = model.predict(sd, o, h)
        after = model.predict(_perturb_after(sd, t), o, h)
        np.testing.assert_array_equal(before, after)
        assert np.isfinite(before).all()
        assert (np.diff(before, axis=1) >= 0).all()  # quantiles never cross


def test_perturbation_actually_matters_before_origin(fitted):
    """Sanity check of the test itself: changing data *before* t does change the forecast."""
    data, model = fitted
    sd = data["a"]
    t = sd.u[0] + 5 * 365 + 3
    o, h = np.array([t]), np.array([7])
    before = model.predict(sd, o, h)
    changed = _perturb_after(sd, t - 10)
    assert not np.allclose(before, model.predict(changed, o, h))
