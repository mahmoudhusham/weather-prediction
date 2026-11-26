"""Chronos-2 zero-shot benchmark (pretrained foundation model, CPU).

Optional dependency group: `uv sync --group bench`. Chronos works on observation steps, not
calendar days, so for each origin we feed the last CONTEXT observations at or before the origin
and map every target date to its step number (business days for market series).
Benchmark only: it is never deployed as a champion (serving would need torch).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from foresight.models.common import QCOLS, QUANTILES, SeriesData, clip_to_bounds, from_units

MODEL_ID = "amazon/chronos-2"
CONTEXT = 512
BATCH = int(os.environ.get("FORESIGHT_CHRONOS_BATCH", "64"))
DEVICE = os.environ.get("FORESIGHT_CHRONOS_DEVICE", "cpu")  # "cuda" on a GPU (e.g. Colab)
# Evaluate Chronos on every 3rd backtest origin (every 9 days) to keep CPU time reasonable;
# comparison tables are then computed on that common subset.
ORIGIN_SUBSAMPLE = 3

_PIPE = None


def _pipeline():
    global _PIPE
    if _PIPE is None:
        import torch
        from chronos import Chronos2Pipeline

        torch.manual_seed(42)
        _PIPE = Chronos2Pipeline.from_pretrained(MODEL_ID, device_map=DEVICE)
    return _PIPE


def steps_ahead(sd: SeriesData, last_obs_u: np.ndarray, target_u: np.ndarray) -> np.ndarray:
    """Number of observation steps from the last observed point to the target."""
    if sd.freq == "M" or sd.spec.calendar == "daily":
        return (target_u - last_obs_u).astype(int)
    a = from_units(last_obs_u, "D").to_numpy().astype("datetime64[D]")
    b = from_units(target_u, "D").to_numpy().astype("datetime64[D]")
    return np.busday_count(a, b).astype(int)


def predict_contexts(contexts: list[np.ndarray], horizon: int) -> list[np.ndarray]:
    """Return per-context arrays of shape (horizon, 11) of quantiles."""
    import torch

    pipe = _pipeline()
    out: list[np.ndarray] = []
    for i in range(0, len(contexts), BATCH):
        batch = [torch.tensor(c, dtype=torch.float32) for c in contexts[i : i + BATCH]]
        quantiles, _mean = pipe.predict_quantiles(
            batch, prediction_length=horizon, quantile_levels=QUANTILES
        )
        for q in quantiles:
            arr = q.detach().cpu().numpy()
            out.append(arr.reshape(-1, arr.shape[-2], arr.shape[-1])[0])
    return out


def chronos_runner(data: dict[str, SeriesData], tasks: pd.DataFrame, log=print) -> np.ndarray:
    out = np.full((len(tasks), len(QCOLS)), np.nan)
    for sid, idx in tasks.groupby("series_id").indices.items():
        sd = data[sid]
        sub = tasks.iloc[idx]
        origins = np.sort(sub["origin_u"].unique())[::ORIGIN_SUBSAMPLE]
        keep = sub["origin_u"].isin(origins).to_numpy()
        sidx, sub = idx[keep], sub[keep]
        contexts, meta = [], []
        for t in origins:
            k = sd.asof_index(np.array([t]))[0]
            if k < 30:
                continue
            contexts.append(sd.y[max(0, k - CONTEXT + 1) : k + 1])
            meta.append((t, sd.u[k]))
        if not contexts:
            continue
        horizon = 31 if sd.freq == "D" else 3
        preds = predict_contexts(contexts, horizon)
        by_origin = {t: (last_u, p) for (t, last_u), p in zip(meta, preds, strict=True)}
        for row, (o, tgt) in zip(sidx, sub[["origin_u", "target_u"]].to_numpy(), strict=True):
            if o not in by_origin:
                continue
            last_u, p = by_origin[o]
            step = int(steps_ahead(sd, np.array([last_u]), np.array([tgt]))[0])
            if 1 <= step <= p.shape[0]:
                out[row] = np.sort(p[step - 1])
        out[sidx] = clip_to_bounds(out[sidx], sd.spec)
        log(f"    chronos2 {sid}: {len(contexts)} contexts")
    return out
