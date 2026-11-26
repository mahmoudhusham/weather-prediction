"""Probabilistic baselines. Each uses only observations at or before the forecast origin.

- naive:       last value + empirical quantiles of past h-step changes (trailing 3 years)
- snaive:      same calendar day last year + empirical quantiles of past yearly errors (weather)
- climatology: weather -> all past values within +-7 days of the target's day-of-year;
               others  -> distribution of levels over the trailing year (36 months if monthly)

Markets are handled in log space, so "changes" are log returns.
"""

from __future__ import annotations

import numpy as np

from foresight.models.common import QUANTILES, SeriesData, clip_to_bounds, from_units, inverse

CHANGE_WINDOW = {"D": 3 * 365, "M": 36}
CLIM_TRAILING = {"D": 365, "M": 36}
DOY_HALF_WINDOW = 7
BASELINES = ["naive", "snaive", "climatology"]


def applicable(name: str, sd: SeriesData) -> bool:
    if name == "snaive":
        return sd.spec.domain == "weather"
    return True


def _quantiles(values: np.ndarray) -> np.ndarray:
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.full(len(QUANTILES), np.nan)
    return np.quantile(values, QUANTILES)


def _finish(sd: SeriesData, qz: np.ndarray) -> np.ndarray:
    return clip_to_bounds(inverse(np.sort(qz, axis=1), sd.spec), sd.spec)


def naive(sd: SeriesData, origin_u: np.ndarray, h: np.ndarray) -> np.ndarray:
    out = np.full((len(origin_u), len(QUANTILES)), np.nan)
    base = sd.asof(origin_u)
    window = CHANGE_WINDOW[sd.freq]
    for hh in np.unique(h):
        # Change over h units ending at each observation s: z(s) - z(asof(s - h)).
        d = sd.z - sd.asof(sd.u - hh)
        rows = np.where(h == hh)[0]
        for t in np.unique(origin_u[rows]):
            m = (sd.u <= t) & (sd.u > t - window)
            qd = _quantiles(d[m])
            sel = rows[origin_u[rows] == t]
            out[sel] = base[sel, None] + qd[None, :]
    return _finish(sd, out)


def snaive(sd: SeriesData, origin_u: np.ndarray, h: np.ndarray) -> np.ndarray:
    lag = 365 if sd.freq == "D" else 12
    target = origin_u + h
    point = sd.asof(target - lag)  # target - 365 <= origin, so this is past data
    err = sd.z - sd.asof(sd.u - lag)
    window = CHANGE_WINDOW[sd.freq]
    out = np.full((len(origin_u), len(QUANTILES)), np.nan)
    for t in np.unique(origin_u):
        m = (sd.u <= t) & (sd.u > t - window)
        qe = _quantiles(err[m])
        sel = origin_u == t
        out[sel] = point[sel, None] + qe[None, :]
    return _finish(sd, out)


def _doy(u: np.ndarray) -> np.ndarray:
    return from_units(u, "D").day_of_year.to_numpy()


def climatology(sd: SeriesData, origin_u: np.ndarray, h: np.ndarray) -> np.ndarray:
    out = np.full((len(origin_u), len(QUANTILES)), np.nan)
    target = origin_u + h
    if sd.spec.domain == "weather":
        obs_doy = _doy(sd.u)
        tgt_doy = _doy(target)
        for i in range(len(origin_u)):
            diff = np.abs(obs_doy - tgt_doy[i])
            circ = np.minimum(diff, 366 - diff)
            m = (sd.u <= origin_u[i]) & (circ <= DOY_HALF_WINDOW)
            out[i] = _quantiles(sd.z[m])
    else:
        window = CLIM_TRAILING[sd.freq]
        for t in np.unique(origin_u):
            m = (sd.u <= t) & (sd.u > t - window)
            out[origin_u == t] = _quantiles(sd.z[m])
    return _finish(sd, out)


def predict_baseline(name: str, sd: SeriesData, origin_u: np.ndarray, h: np.ndarray) -> np.ndarray:
    fn = {"naive": naive, "snaive": snaive, "climatology": climatology}[name]
    return fn(sd, np.asarray(origin_u), np.asarray(h))
