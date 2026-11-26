"""Conformal calibration fixes the coverage of a mis-specified quantile model."""

import numpy as np

from foresight.models.common import QUANTILES
from foresight.models.conformal import ALL, apply_cqr, fit_cqr

Z = np.array([-1.645, -1.2816, -0.8416, -0.5244, -0.2533, 0, 0.2533, 0.5244, 0.8416, 1.2816, 1.645])


def _coverage(pred, y, lo=1, hi=9):
    return np.mean((y >= pred[:, lo]) & (y <= pred[:, hi]))


def test_cqr_widens_overconfident_intervals():
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.normal(0, 2.0, n)  # true sd 2
    pred = np.tile(Z * 1.0, (n, 1))  # model thinks sd 1 -> under-covers
    b = np.array(["x"] * n)
    corr = fit_cqr(pred[:2000], y[:2000], b[:2000])
    before = _coverage(pred[2000:], y[2000:])
    after = _coverage(apply_cqr(pred[2000:], b[2000:], corr), y[2000:])
    assert before < 0.6
    assert abs(after - 0.8) < 0.03


def test_cqr_shrinks_overwide_intervals_and_keeps_median():
    rng = np.random.default_rng(1)
    n = 4000
    y = rng.normal(0, 1.0, n)
    pred = np.tile(Z * 3.0, (n, 1))
    b = np.array(["x"] * n)
    corr = fit_cqr(pred, y, b)
    adj = apply_cqr(pred, b, corr)
    assert abs(_coverage(adj, y) - 0.8) < 0.03
    np.testing.assert_allclose(adj[:, 5], pred[:, 5])
    assert (np.diff(adj, axis=1) >= 0).all()


def test_unknown_bucket_falls_back_to_pooled():
    pred = np.tile(Z, (100, 1))
    y = np.zeros(100)
    corr = fit_cqr(pred, y, np.array(["a"] * 100))
    assert ALL in corr
    out = apply_cqr(pred[:1], np.array(["never-seen"]), corr)
    assert out.shape == (1, len(QUANTILES))
