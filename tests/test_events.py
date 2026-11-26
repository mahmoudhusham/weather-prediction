"""Quantile -> probability conversion (the event layer)."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from foresight.eval.events import (
    brier,
    cdf,
    central_interval,
    event_probability,
    event_summary,
    log_loss,
    quantile_at,
)
from foresight.models.common import QUANTILES

NORMAL_Q = stats.norm.ppf(QUANTILES)


def test_cdf_hits_the_quantile_levels_exactly():
    for tau, x in zip(QUANTILES, NORMAL_Q, strict=True):
        assert cdf(NORMAL_Q, x)[0] == pytest.approx(tau)


def test_cdf_is_monotone_and_bounded():
    xs = np.linspace(-6, 6, 500)
    f = np.array([cdf(NORMAL_Q, x)[0] for x in xs])
    assert (np.diff(f) >= -1e-12).all()
    assert f[0] >= 0 and f[-1] <= 1
    assert f[0] < 0.01 and f[-1] > 0.99


def test_interior_close_to_true_normal():
    for x in [-1.0, -0.3, 0.0, 0.7, 1.4]:
        assert cdf(NORMAL_Q, x)[0] == pytest.approx(stats.norm.cdf(x), abs=0.015)


def test_tails_are_conservative():
    """Beyond q95 the tail must be at least as heavy as the true normal tail."""
    for x in [2.0, 2.5, 3.0]:
        assert 1 - cdf(NORMAL_Q, x)[0] >= 1 - stats.norm.cdf(x)
        assert cdf(NORMAL_Q, -x)[0] >= stats.norm.cdf(-x)


def test_probabilities_clipped():
    assert event_probability(NORMAL_Q, ">", 100.0)[0] == 0.01
    assert event_probability(NORMAL_Q, "<", 100.0)[0] == 0.99


def test_operators_are_consistent():
    p_gt = event_probability(NORMAL_Q, ">", 0.5)[0]
    p_le = event_probability(NORMAL_Q, "<=", 0.5)[0]
    assert p_gt + p_le == pytest.approx(1.0)
    p_between = event_probability(NORMAL_Q, "between", -1.0, 1.0)[0]
    assert p_between == pytest.approx(stats.norm.cdf(1) - stats.norm.cdf(-1), abs=0.03)
    with pytest.raises(ValueError):
        event_probability(NORMAL_Q, "between", 0.0)
    with pytest.raises(ValueError):
        event_probability(NORMAL_Q, "!=", 0.0)


def test_point_mass_for_rain():
    """60% of quantiles at 0 mm -> P(rain > 0) = 0.4, P(rain >= 0) = 0.99 (clipped 1)."""
    q = np.array([0, 0, 0, 0, 0, 0, 0, 0.3, 1.2, 4.0, 9.0])
    assert event_probability(q, ">", 0.0)[0] == pytest.approx(0.4)
    assert event_probability(q, ">=", 0.0)[0] == 0.99


def test_vectorised_rows_and_unsorted_input():
    q = np.vstack([NORMAL_Q, NORMAL_Q + 10, NORMAL_Q[::-1]])
    p = event_probability(q, ">", np.array([0.0, 10.0, 0.0]))
    np.testing.assert_allclose(p, [0.5, 0.5, 0.5])


def test_inverse_cdf_and_intervals():
    assert quantile_at(NORMAL_Q, 0.5) == pytest.approx(0)
    lo, hi = central_interval(NORMAL_Q, 0.8)
    assert lo == pytest.approx(-1.2816, abs=1e-3) and hi == pytest.approx(1.2816, abs=1e-3)
    lo95, hi95 = central_interval(NORMAL_Q, 0.95)
    assert lo95 < NORMAL_Q[0] and hi95 > NORMAL_Q[-1]
    # round trip in the tail
    assert cdf(NORMAL_Q, quantile_at(NORMAL_Q, 0.98))[0] == pytest.approx(0.98, abs=1e-6)


def test_brier_logloss_and_skill():
    o = np.array([1.0, 0.0, 1.0, 0.0])
    assert brier(np.array([1.0, 0.0, 1.0, 0.0]), o) == 0
    assert brier(np.full(4, 0.5), o) == 0.25
    assert log_loss(np.full(4, 0.5), o) == pytest.approx(np.log(2))
    rows = []
    for i, out in enumerate(o):
        rows.append(
            dict(series_id="s", origin_u=i, h=1, kind="k", model="climatology", p=0.5, outcome=out)
        )
        rows.append(
            dict(
                series_id="s",
                origin_u=i,
                h=1,
                kind="k",
                model="good",
                p=0.8 * out + 0.1,
                outcome=out,
            )
        )
    summ = event_summary(pd.DataFrame(rows), ["model"]).set_index("model")
    assert summ.loc["climatology", "BSS"] == pytest.approx(0)
    assert summ.loc["good", "BSS"] == pytest.approx(1 - 0.01 / 0.25)
