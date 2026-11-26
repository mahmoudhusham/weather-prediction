"""Forecast-level metrics computed on quantile forecasts.

All errors are divided by the series' MASE scale (mean absolute one-step change before the test
period), so series with different units can be averaged within a domain.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from foresight.models.common import QCOLS, QUANTILES


def pinball(y: np.ndarray, q: np.ndarray, taus: list[float] = QUANTILES) -> np.ndarray:
    """Mean pinball loss over quantile levels, one value per row."""
    tau = np.asarray(taus)[None, :]
    diff = y[:, None] - q
    return np.mean(np.maximum(tau * diff, (tau - 1) * diff), axis=1)


def row_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-row scaled metrics to a predictions table."""
    y = df["y_true"].to_numpy(float)
    q = df[QCOLS].to_numpy(float)
    scale = df["scale"].to_numpy(float)
    out = df.copy()
    out["ase"] = np.abs(y - df["q50"].to_numpy(float)) / scale
    out["pinball_s"] = pinball(y, q) / scale
    # CRPS ~= 2 * average pinball loss over a grid of quantile levels.
    out["crps_s"] = 2 * out["pinball_s"]
    out["cover80"] = ((y >= df["q10"]) & (y <= df["q90"])).astype(float)
    out["width80_s"] = (df["q90"] - df["q10"]).to_numpy(float) / scale
    return out


METRIC_COLS = {
    "ase": "MASE",
    "crps_s": "CRPS_s",
    "pinball_s": "pinball_s",
    "cover80": "cover80",
    "width80_s": "width80_s",
}


def summarize(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Average row metrics over groups (e.g. model x domain x horizon bucket)."""
    rm = row_metrics(df) if "ase" not in df.columns else df
    g = rm.groupby(by, observed=True)
    res = g[list(METRIC_COLS)].mean().rename(columns=METRIC_COLS)
    res["n"] = g.size()
    return res.reset_index()
