"""Rolling-origin (walk-forward) backtest harness.

For every series, forecast origins are laid on a grid (every 3 days for daily series, every month
for monthly ones) from `test_start` onward. For each origin t and horizon h the target is t + h,
and a row is scored only if the series has an observation exactly at the target. Models only
ever see data at or before t (enforced by `SeriesData.asof` / `truncate`).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

import numpy as np
import pandas as pd

from foresight.data import store
from foresight.data.catalog import Catalog
from foresight.models.baselines import BASELINES, applicable, predict_baseline
from foresight.models.common import (
    HORIZONS,
    QCOLS,
    SeriesData,
    date_to_unit,
    from_units,
    horizon_bucket,
    mase_scale,
    model_group,
)

ORIGIN_STEP = {"D": 3, "M": 1}

# A model runner gets {series_id: SeriesData} and a task table, returns (n, 11) quantiles.
Runner = Callable[[dict[str, SeriesData], pd.DataFrame], np.ndarray]


def load_series_data(catalog: Catalog, domain: str | None = None) -> dict[str, SeriesData]:
    out = {}
    for spec in catalog.specs():
        if domain and spec.domain != domain:
            continue
        df = store.load_series(spec.series_id)
        if len(df) > 100:
            out[spec.series_id] = SeriesData.from_frame(spec, df)
    return out


def make_tasks(
    sd: SeriesData,
    first_origin: int,
    last_origin: int,
    step: int | None = None,
    horizons: list[int] | None = None,
    max_target: int | None = None,
) -> pd.DataFrame:
    """All (origin, h) pairs with an observed target. Units: days (D) or months (M)."""
    step = step or ORIGIN_STEP[sd.freq]
    horizons = horizons or HORIZONS[sd.freq]
    max_target = sd.last_unit() if max_target is None else max_target
    if sd.freq == "M":
        origins = sd.u[(sd.u >= first_origin) & (sd.u <= last_origin)]
    else:
        origins = np.arange(first_origin, last_origin + 1, step)
    origins = origins[origins >= sd.u[0] + (365 if sd.freq == "D" else 12)]
    if len(origins) == 0:
        return pd.DataFrame()
    o = np.repeat(origins, len(horizons))
    h = np.tile(np.asarray(horizons), len(origins))
    t = o + h
    keep = t <= max_target
    o, h, t = o[keep], h[keep], t[keep]
    y_true = sd.exact(t, sd.y)
    keep = ~np.isnan(y_true)
    spec = sd.spec
    df = pd.DataFrame(
        {
            "series_id": spec.series_id,
            "domain": spec.domain,
            "group": model_group(spec),
            "freq": spec.frequency,
            "origin_u": o[keep],
            "h": h[keep],
            "target_u": t[keep],
            "y_true": y_true[keep],
            "y_origin": sd.asof(o[keep], sd.y),
        }
    )
    df["bucket"] = [horizon_bucket(int(x), spec.frequency) for x in df["h"]]
    return df


def build_test_tasks(
    data: dict[str, SeriesData], test_start: date, step_override: int | None = None
) -> pd.DataFrame:
    frames = []
    for sd in data.values():
        start = date_to_unit(test_start, sd.freq)
        step = step_override if sd.freq == "D" else None
        tasks = make_tasks(sd, start, sd.last_unit() - 1, step=step)
        if not tasks.empty:
            tasks["scale"] = mase_scale(sd, start)
            frames.append(tasks)
    return pd.concat(frames, ignore_index=True)


def baseline_runner(name: str) -> Runner:
    def run(data: dict[str, SeriesData], tasks: pd.DataFrame) -> np.ndarray:
        out = np.full((len(tasks), len(QCOLS)), np.nan)
        for sid, idx in tasks.groupby("series_id").indices.items():
            sd = data[sid]
            if not applicable(name, sd):
                continue
            sub = tasks.iloc[idx]
            out[idx] = predict_baseline(name, sd, sub["origin_u"].to_numpy(), sub["h"].to_numpy())
        return out

    return run


def get_runner(name: str) -> Runner:
    if name in BASELINES:
        return baseline_runner(name)
    if name == "lgbm":
        from foresight.models.lgbm_quantile import walk_forward_runner

        return walk_forward_runner
    if name == "chronos2":
        from foresight.models.chronos_bench import chronos_runner

        return chronos_runner
    raise ValueError(f"Unknown model '{name}'")


def run_models(
    models: list[str], data: dict[str, SeriesData], tasks: pd.DataFrame, log=print
) -> pd.DataFrame:
    """Predict every task with every model; returns a long predictions table."""
    frames = []
    for name in models:
        log(f"  running {name} on {len(tasks)} tasks ...")
        q = get_runner(name)(data, tasks)
        df = tasks.copy()
        df["model"] = name
        df[QCOLS] = q
        frames.append(df.dropna(subset=QCOLS))
    preds = pd.concat(frames, ignore_index=True)
    return add_dates(preds)


def add_dates(df: pd.DataFrame) -> pd.DataFrame:
    df["origin"] = pd.NaT
    df["target_date"] = pd.NaT
    for f in df["freq"].unique():
        m = (df["freq"] == f).to_numpy()
        df.loc[m, "origin"] = from_units(df.loc[m, "origin_u"].to_numpy(), f)
        df.loc[m, "target_date"] = from_units(df.loc[m, "target_u"].to_numpy(), f)
    df["origin"] = pd.to_datetime(df["origin"])
    df["target_date"] = pd.to_datetime(df["target_date"])
    return df
