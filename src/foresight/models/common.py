"""Shared forecasting primitives: quantile levels, time units, transforms, as-of lookups.

Time is handled as integer *units*: days for daily series, months for monthly series.
`SeriesData.asof(u)` returns the last observation at or before unit `u`, which is the only
way features read history. That single rule is what keeps everything free of look-ahead.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from foresight.data.catalog import SeriesSpec

QUANTILES: list[float] = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
QCOLS: list[str] = [f"q{round(q * 100):02d}" for q in QUANTILES]  # q05, q10, ..., q95

HORIZONS = {"D": [1, 2, 3, 5, 7, 10, 14, 21, 30], "M": [1, 2, 3]}
MAX_HORIZON = {"D": 30, "M": 3}

_EPOCH = np.datetime64("1970-01-01", "D")


def model_group(spec: SeriesSpec) -> str:
    """Global models are trained per group: one per domain, macro split by frequency."""
    if spec.domain == "macro":
        return "macro_daily" if spec.frequency == "D" else "macro_monthly"
    return spec.domain


def horizon_bucket(h: int, freq: str) -> str:
    if freq == "M":
        return f"{h}m"
    if h <= 3:
        return "1-3d"
    if h <= 7:
        return "4-7d"
    if h <= 14:
        return "8-14d"
    return "15-30d"


# ---------- time units ----------


def to_units(ds, freq: str) -> np.ndarray:
    """Dates -> integer units (days since 1970 or months since 1970)."""
    d = pd.to_datetime(pd.Series(ds)).to_numpy().astype("datetime64[D]")
    if freq == "D":
        return (d - _EPOCH).astype(np.int64)
    m = d.astype("datetime64[M]")
    return (m - np.datetime64("1970-01", "M")).astype(np.int64)


def from_units(u, freq: str) -> pd.DatetimeIndex:
    u = np.asarray(u, dtype=np.int64)
    if freq == "D":
        return pd.DatetimeIndex((_EPOCH + u).astype("datetime64[ns]"))
    return pd.DatetimeIndex((np.datetime64("1970-01", "M") + u).astype("datetime64[ns]"))


def date_to_unit(d: date, freq: str) -> int:
    return int(to_units([pd.Timestamp(d)], freq)[0])


# ---------- transforms ----------


def uses_log(spec: SeriesSpec) -> bool:
    """Market prices are modelled in log space (changes scale with the level)."""
    return spec.domain == "markets"


def transform(y: np.ndarray, spec: SeriesSpec) -> np.ndarray:
    return np.log(y) if uses_log(spec) else np.asarray(y, dtype=float)


def inverse(z: np.ndarray, spec: SeriesSpec) -> np.ndarray:
    return np.exp(z) if uses_log(spec) else z


TRACE_MM = 0.1  # Open-Meteo precipitation resolution


def clip_to_bounds(y: np.ndarray, spec: SeriesSpec) -> np.ndarray:
    """Clip to physical bounds. Precipitation below the 0.1 mm measurement resolution is 0:
    this keeps the 'dry day' point mass, so P(rain > 0) is not inflated by 0.03 mm quantiles."""
    lo, hi = spec.bounds
    out = np.clip(y, lo, hi)
    if spec.unit == "mm":
        out = np.where(out < TRACE_MM, 0.0, out)
    return out


def sort_quantiles(q: np.ndarray) -> np.ndarray:
    """Monotone rearrangement: quantile crossing is fixed by sorting each row."""
    return np.sort(q, axis=-1)


# ---------- series container ----------


@dataclass
class SeriesData:
    spec: SeriesSpec
    u: np.ndarray  # sorted integer units of observations
    y: np.ndarray  # raw values
    z: np.ndarray  # transformed values

    @classmethod
    def from_frame(cls, spec: SeriesSpec, df: pd.DataFrame) -> SeriesData:
        df = df.sort_values("ds")
        u = to_units(df["ds"], spec.frequency)
        y = df["y"].to_numpy(dtype=float)
        return cls(spec, u, y, transform(y, spec))

    @property
    def freq(self) -> str:
        return self.spec.frequency

    def truncate(self, last_unit: int) -> SeriesData:
        """Only observations with unit <= last_unit (what was known at that time)."""
        k = np.searchsorted(self.u, last_unit, side="right")
        return SeriesData(self.spec, self.u[:k], self.y[:k], self.z[:k])

    def asof_index(self, q: np.ndarray) -> np.ndarray:
        """Index of the last observation with unit <= q (-1 if none)."""
        return np.searchsorted(self.u, np.asarray(q), side="right") - 1

    def asof(self, q: np.ndarray, values: np.ndarray | None = None) -> np.ndarray:
        values = self.z if values is None else values
        idx = self.asof_index(q)
        out = np.full(len(idx), np.nan)
        ok = idx >= 0
        out[ok] = values[idx[ok]]
        return out

    def exact(self, q: np.ndarray, values: np.ndarray | None = None) -> np.ndarray:
        """Value observed exactly at unit q (NaN if there is no observation that day)."""
        values = self.z if values is None else values
        idx = self.asof_index(q)
        out = np.full(len(idx), np.nan)
        ok = (idx >= 0) & (self.u[np.clip(idx, 0, None)] == np.asarray(q))
        out[ok] = values[idx[ok]]
        return out

    def last_unit(self) -> int:
        return int(self.u[-1])


def mase_scale(sd: SeriesData, before_unit: int) -> float:
    """Mean absolute one-step change of the raw series before `before_unit` (MASE denominator)."""
    y = sd.y[sd.u < before_unit]
    if len(y) < 3:
        y = sd.y
    s = float(np.mean(np.abs(np.diff(y))))
    return s if s > 0 else 1.0
