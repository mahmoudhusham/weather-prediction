"""Event layer: quantile forecast -> probability of an event, plus event-level scoring.

CDF construction from the 11 quantiles (levels 0.05 ... 0.95):
- interior: piecewise-linear between quantiles; tied quantiles (e.g. many zeros for rain)
  form a point mass, so P(rain > 0) is read off correctly;
- tails: exponential beyond q05 / q95, with a decay scale 1.5x what the outer pair implies,
  i.e. deliberately heavier ("conservative") tails than the data suggest;
- final probabilities are clipped to [0.01, 0.99]: we never claim certainty.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from foresight.models.common import QCOLS, QUANTILES

TAU = np.asarray(QUANTILES)
TAIL_INFLATE = 1.5
P_MIN, P_MAX = 0.01, 0.99
_LN2 = math.log(2.0)


def cdf(q: np.ndarray, x: np.ndarray, left: bool = False) -> np.ndarray:
    """F(x) = P(Y <= x) for each row of quantiles q (n, 11). `left=True` gives P(Y < x)."""
    q = np.sort(np.atleast_2d(np.asarray(q, dtype=float)), axis=1)
    x = np.broadcast_to(np.asarray(x, dtype=float), (q.shape[0],)).copy()
    n = q.shape[0]
    span = np.maximum(q[:, -1] - q[:, 0], 1e-12)
    if left:
        x = x - 1e-9 * span  # left limit: excludes a point mass sitting exactly at x
    out = np.empty(n)
    lo, hi = q[:, 0], q[:, -1]
    # Floors far below the left-limit shift, so a point mass never leaks into a tail.
    b_lo = np.maximum(TAIL_INFLATE * (q[:, 1] - q[:, 0]) / _LN2, 1e-12 * span)
    b_hi = np.maximum(TAIL_INFLATE * (q[:, -1] - q[:, -2]) / _LN2, 1e-12 * span)
    below, above = x < lo, x > hi
    out[below] = TAU[0] * np.exp((x[below] - lo[below]) / b_lo[below])
    out[above] = 1 - (1 - TAU[-1]) * np.exp(-(x[above] - hi[above]) / b_hi[above])
    mid = ~(below | above)
    if mid.any():
        qm, xm = q[mid], x[mid]
        # Largest level whose quantile is <= x (handles ties = point masses).
        k = np.sum(qm <= xm[:, None], axis=1) - 1  # 0..10
        k = np.clip(k, 0, len(TAU) - 1)
        rows = np.arange(len(xm))
        f = TAU[k].copy()
        nxt = np.minimum(k + 1, len(TAU) - 1)
        gap = qm[rows, nxt] - qm[rows, k]
        interp = (k < len(TAU) - 1) & (gap > 0)
        f[interp] += (TAU[nxt[interp]] - TAU[k[interp]]) * (
            (xm[interp] - qm[rows[interp], k[interp]]) / gap[interp]
        )
        out[mid] = f
    return np.clip(out, 0.0, 1.0)


def event_probability(q: np.ndarray, operator: str, threshold, threshold_high=None) -> np.ndarray:
    """P(event) for operators >, >=, <, <=, between (inclusive), clipped to [0.01, 0.99]."""
    if operator == ">":
        p = 1 - cdf(q, threshold)
    elif operator == ">=":
        p = 1 - cdf(q, threshold, left=True)
    elif operator == "<":
        p = cdf(q, threshold, left=True)
    elif operator == "<=":
        p = cdf(q, threshold)
    elif operator == "between":
        if threshold_high is None:
            raise ValueError("'between' needs threshold_high")
        p = cdf(q, threshold_high) - cdf(q, threshold, left=True)
    else:
        raise ValueError(f"unknown operator {operator!r}")
    return np.clip(p, P_MIN, P_MAX)


def quantile_at(q: np.ndarray, level: float) -> float:
    """Inverse CDF for one forecast (linear inside the grid, exponential tails outside)."""
    q = np.sort(np.asarray(q, dtype=float))
    if TAU[0] <= level <= TAU[-1]:
        return float(np.interp(level, TAU, q))
    if level < TAU[0]:
        b = TAIL_INFLATE * (q[1] - q[0]) / _LN2
        return float(q[0] + b * math.log(level / TAU[0]))
    b = TAIL_INFLATE * (q[-1] - q[-2]) / _LN2
    return float(q[-1] - b * math.log((1 - level) / (1 - TAU[-1])))


def central_interval(q: np.ndarray, level: float) -> tuple[float, float]:
    a = (1 - level) / 2
    return quantile_at(q, a), quantile_at(q, 1 - a)


# ---------- scoring ----------


def brier(p: np.ndarray, o: np.ndarray) -> float:
    return float(np.mean((p - o) ** 2))


def log_loss(p: np.ndarray, o: np.ndarray) -> float:
    p = np.clip(p, P_MIN, P_MAX)
    return float(-np.mean(o * np.log(p) + (1 - o) * np.log(1 - p)))


# ---------- historical event questions from backtest forecasts ----------


def generate_questions(preds: pd.DataFrame, history: dict[str, tuple[np.ndarray, np.ndarray]]):
    """One row per (forecast task, question). Questions depend only on data known at the origin:
    thresholds at the 25/50/75th percentile of the trailing year, plus "higher than today".

    `history[series_id] = (units, values)` of raw observations.
    """
    tasks = preds.drop_duplicates(["series_id", "origin_u", "h"])[
        ["series_id", "domain", "group", "freq", "origin_u", "h", "bucket", "y_true", "y_origin"]
    ]
    pct_rows = []
    for (sid, o), _ in tasks.groupby(["series_id", "origin_u"]):
        u, y = history[sid]
        freq = tasks.loc[tasks["series_id"] == sid, "freq"].iloc[0]
        window = 365 if freq == "D" else 12
        vals = y[(u <= o) & (u > o - window)]
        if len(vals) < 5:
            continue
        p25, p50, p75 = np.percentile(vals, [25, 50, 75])
        pct_rows.append((sid, o, p25, p50, p75))
    pct = pd.DataFrame(pct_rows, columns=["series_id", "origin_u", "p25", "p50", "p75"])
    t = tasks.merge(pct, on=["series_id", "origin_u"])
    qs = []
    for kind, col in [
        ("above_p25", "p25"),
        ("above_p50", "p50"),
        ("above_p75", "p75"),
        ("higher_than_today", "y_origin"),
    ]:
        qq = t[["series_id", "domain", "group", "origin_u", "h", "bucket", "y_true"]].copy()
        qq["kind"] = kind
        qq["threshold"] = t[col].to_numpy()
        qq["outcome"] = (t["y_true"].to_numpy() > t[col].to_numpy()).astype(float)
        qs.append(qq)
    return pd.concat(qs, ignore_index=True)


def score_questions(preds: pd.DataFrame, questions: pd.DataFrame) -> pd.DataFrame:
    """Attach each model's probability to each question."""
    cols = ["series_id", "origin_u", "h", "model", *QCOLS]
    m = questions.merge(preds[cols], on=["series_id", "origin_u", "h"])
    m["p"] = event_probability(m[QCOLS].to_numpy(), ">", m["threshold"].to_numpy())
    return m.drop(columns=QCOLS)


def event_summary(scored: pd.DataFrame, by: list[str], reference: str = "climatology"):
    """Brier, log loss, and Brier skill score vs the reference model on identical questions."""
    key = ["series_id", "origin_u", "h", "kind"]
    ref = scored[scored["model"] == reference][[*key, "p"]].rename(columns={"p": "p_ref"})
    s = scored.merge(ref, on=key, how="inner")
    rows = []
    for k, g in s.groupby(by, observed=True):
        k = k if isinstance(k, tuple) else (k,)
        o = g["outcome"].to_numpy()
        b = brier(g["p"].to_numpy(), o)
        b_ref = brier(g["p_ref"].to_numpy(), o)
        rows.append(
            {
                **dict(zip(by, k, strict=True)),
                "brier": b,
                "log_loss": log_loss(g["p"].to_numpy(), o),
                "brier_ref": b_ref,
                "BSS": 1 - b / b_ref if b_ref > 0 else np.nan,
                "base_rate": float(o.mean()),
                "n": len(g),
            }
        )
    return pd.DataFrame(rows)
