"""Feature engineering for the global quantile model.

Everything is expressed relative to the value at the origin, z_t, and divided by a local scale
s_t (std of 1-step changes over the trailing year), so one model can learn across series with
different units and volatility regimes. The model predicts the scaled change (z_T - z_t) / s_t.

Look-ahead safety: every quantity is read via `SeriesData.asof(<= t)`. The climatology features
use a 15-day centred mean around dates at least ~1 year before the target, all of which lie
before the origin for horizons <= 30 days. `tests/test_leakage.py` checks this end to end.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from foresight.models.common import SeriesData

DAILY_LAGS = [1, 2, 3, 7, 14, 28, 91, 182, 364]
DAILY_MEANS = [7, 30, 90, 365]
DAILY_STDS = [7, 30, 90]
MONTHLY_LAGS = [1, 2, 3, 6, 12]
MONTHLY_MEANS = [3, 6, 12]
MONTHLY_STDS = [12]
SCALE_WINDOW = {"D": 365, "M": 36}
CLIM_YEARS = 20


@dataclass
class _Cache:
    roll_mean: dict[int, np.ndarray] = field(default_factory=dict)
    roll_std: dict[int, np.ndarray] = field(default_factory=dict)
    scale: np.ndarray | None = None
    clim_grid: np.ndarray | None = None
    grid_start: int = 0


def _build_cache(sd: SeriesData) -> _Cache:
    c = _Cache()
    z = pd.Series(sd.z)
    if sd.freq == "D":
        idx = pd.to_datetime(sd.u, unit="D")
        zs = pd.Series(sd.z, index=idx)
        for w in DAILY_MEANS:
            c.roll_mean[w] = zs.rolling(f"{w}D", min_periods=1).mean().to_numpy()
        for w in DAILY_STDS:
            c.roll_std[w] = zs.rolling(f"{w}D", min_periods=2).std().to_numpy()
        dz = zs.diff()
        c.scale = dz.rolling(f"{SCALE_WINDOW['D']}D", min_periods=20).std().to_numpy()
        # Daily grid of a 15-day centred mean, used only ~1 year back from targets.
        grid = np.full(sd.u[-1] - sd.u[0] + 1, np.nan)
        grid[sd.u - sd.u[0]] = sd.z
        c.clim_grid = pd.Series(grid).rolling(15, center=True, min_periods=5).mean().to_numpy()
        c.grid_start = int(sd.u[0])
    else:
        for w in MONTHLY_MEANS:
            c.roll_mean[w] = z.rolling(w, min_periods=1).mean().to_numpy()
        for w in MONTHLY_STDS:
            c.roll_std[w] = z.rolling(w, min_periods=2).std().to_numpy()
        c.scale = z.diff().rolling(SCALE_WINDOW["M"], min_periods=6).std().to_numpy()
    return c


def _cache(sd: SeriesData) -> _Cache:
    """Per-series cache stored on the object itself (rebuilt for any new SeriesData)."""
    c = sd.__dict__.get("_feature_cache")
    if c is None:
        c = _build_cache(sd)
        sd.__dict__["_feature_cache"] = c
    return c


def _clim(sd: SeriesData, c: _Cache, when: np.ndarray) -> np.ndarray:
    """Mean of the smoothed series on the same calendar day in previous years."""
    offs = np.round(365.25 * np.arange(1, CLIM_YEARS + 1)).astype(np.int64)
    pos = when[:, None] - offs[None, :] - c.grid_start
    ok = (pos >= 0) & (pos < len(c.clim_grid))
    vals = np.where(ok, c.clim_grid[np.clip(pos, 0, len(c.clim_grid) - 1)], np.nan)
    with np.errstate(all="ignore"):
        cnt = np.sum(~np.isnan(vals), axis=1)
        out = np.where(cnt > 0, np.nansum(vals, axis=1) / np.maximum(cnt, 1), np.nan)
    return out


def local_scale(sd: SeriesData, origin_u: np.ndarray) -> np.ndarray:
    c = _cache(sd)
    s = sd.asof(origin_u, c.scale)
    floor = 1e-3 * (np.nanmedian(np.abs(sd.z)) + 1.0)
    return np.where(np.isnan(s) | (s < floor), floor, s)


def build_features(
    sd: SeriesData, origin_u: np.ndarray, h: np.ndarray, series_code: int, with_clim: bool
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return (features, z_t, s_t) for forecasts made at `origin_u` for `origin_u + h`."""
    origin_u = np.asarray(origin_u, dtype=np.int64)
    h = np.asarray(h, dtype=np.int64)
    c = _cache(sd)
    zt = sd.asof(origin_u)
    st = local_scale(sd, origin_u)
    target = origin_u + h
    f: dict[str, np.ndarray] = {"h": h.astype(float), "series": np.full(len(h), series_code)}
    lags, means, stds = (
        (DAILY_LAGS, DAILY_MEANS, DAILY_STDS)
        if sd.freq == "D"
        else (MONTHLY_LAGS, MONTHLY_MEANS, MONTHLY_STDS)
    )
    for k in lags:
        f[f"lag{k}"] = (sd.asof(origin_u - k) - zt) / st
    for w in means:
        f[f"mean{w}"] = (sd.asof(origin_u, c.roll_mean[w]) - zt) / st
    for w in stds:
        f[f"std{w}"] = sd.asof(origin_u, c.roll_std[w]) / st
    last_idx = sd.asof_index(origin_u)
    f["staleness"] = (origin_u - sd.u[np.clip(last_idx, 0, None)]).astype(float)
    if sd.freq == "D":
        dates = pd.to_datetime(target, unit="D")
        doy = dates.day_of_year.to_numpy()
        f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        f["month"] = dates.month.to_numpy().astype(float)
        f["dow"] = dates.day_of_week.to_numpy().astype(float)
        if with_clim:
            clim_T = _clim(sd, c, target)
            clim_t = _clim(sd, c, origin_u)
            f["clim_target"] = (clim_T - zt) / st
            f["anom_origin"] = (zt - clim_t) / st
            f["clim_delta"] = (clim_T - clim_t) / st
    else:
        f["month"] = ((target % 12) + 1).astype(float)
    return pd.DataFrame(f), zt, st
