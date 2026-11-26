"""Split-conformal calibration of quantile forecasts (conformalized quantile regression, CQR).

For each symmetric pair of quantile levels (e.g. 0.1 / 0.9, nominal 80%) we compute conformity
scores on a held-out calibration window:  E = max(q_lo - y, y - q_hi).
The finite-sample-corrected quantile Q of E is then subtracted from q_lo and added to q_hi.
Q < 0 shrinks an over-wide interval, Q > 0 widens an over-confident one. The median is unchanged.
Scores are computed in scaled units (change / local scale), pooled per model group and horizon
bucket, so one correction serves every series in the group.
"""

from __future__ import annotations

import math

import numpy as np

from foresight.models.common import QUANTILES

PAIRS = [(i, len(QUANTILES) - 1 - i) for i in range(len(QUANTILES) // 2)]
MIN_CALIB = 50
ALL = "__all__"


def _qhat(scores: np.ndarray, coverage: float) -> float:
    n = len(scores)
    k = min(n, math.ceil((n + 1) * coverage))
    return float(np.sort(scores)[k - 1])


def fit_cqr(pred: np.ndarray, y: np.ndarray, buckets: np.ndarray) -> dict[str, np.ndarray]:
    """Return {bucket: corrections per pair}. Includes a pooled fallback under key ALL."""
    corr: dict[str, np.ndarray] = {}
    groups = {ALL: np.ones(len(y), dtype=bool)}
    groups |= {str(b): buckets == b for b in np.unique(buckets)}
    for key, m in groups.items():
        if m.sum() < MIN_CALIB:
            continue
        c = np.zeros(len(PAIRS))
        for j, (lo, hi) in enumerate(PAIRS):
            scores = np.maximum(pred[m, lo] - y[m], y[m] - pred[m, hi])
            c[j] = _qhat(scores, QUANTILES[hi] - QUANTILES[lo])
        corr[key] = c
    return corr


def apply_cqr(pred: np.ndarray, buckets: np.ndarray, corr: dict[str, np.ndarray]) -> np.ndarray:
    out = pred.copy()
    if not corr:
        return out
    for i, b in enumerate(buckets):
        c = corr.get(str(b), corr.get(ALL))
        if c is None:
            continue
        for j, (lo, hi) in enumerate(PAIRS):
            out[i, lo] -= c[j]
            out[i, hi] += c[j]
    return np.sort(out, axis=1)
