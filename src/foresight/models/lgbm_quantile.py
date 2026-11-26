"""Global LightGBM quantile model (one model per quantile level, trained across all series in a
model group) with direct multi-horizon forecasting: the horizon h is a feature, so a single model
serves every horizon from 1 to 30 days (or 1 to 3 months).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from foresight.eval.backtest import make_tasks
from foresight.models.common import (
    QCOLS,
    QUANTILES,
    SeriesData,
    clip_to_bounds,
    date_to_unit,
    from_units,
    horizon_bucket,
    inverse,
    model_group,
)
from foresight.models.conformal import apply_cqr, fit_cqr
from foresight.models.features import build_features

LGBM_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=100,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    deterministic=True,
    force_row_wise=True,
    verbose=-1,
)
TRAIN_STEP = {"weather": 2, "markets": 1, "macro_daily": 1, "macro_monthly": 1}
YEAR = {"D": 365, "M": 12}


@dataclass
class LGBMQuantileForecaster:
    group: str
    series_codes: dict[str, int] = field(default_factory=dict)
    models: list = field(default_factory=list)
    conformal: dict[str, np.ndarray] = field(default_factory=dict)
    feature_cols: list[str] = field(default_factory=list)
    fit_cutoff_u: int | None = None
    calib_end_u: int | None = None
    n_train: int = 0
    n_calib: int = 0
    name: str = "lgbm"

    @property
    def with_clim(self) -> bool:
        return self.group == "weather"

    # ----- data -----
    def _design(self, sd: SeriesData, origin_u, h) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        code = self.series_codes.get(sd.spec.series_id, -1)
        X, zt, st = build_features(sd, origin_u, h, code, self.with_clim)
        X["series"] = pd.Categorical(X["series"], categories=sorted(self.series_codes.values()))
        return X, zt, st

    def _rows(self, data: dict[str, SeriesData], first_u: int, last_u: int, max_target: int, step):
        Xs, ys, buckets = [], [], []
        for sd in data.values():
            tasks = make_tasks(sd, first_u, last_u, step=step, max_target=max_target)
            if tasks.empty:
                continue
            o, h = tasks["origin_u"].to_numpy(), tasks["h"].to_numpy()
            X, zt, st = self._design(sd, o, h)
            zT = sd.exact(o + h)
            ys.append((zT - zt) / st)
            Xs.append(X)
            buckets.append(tasks["bucket"].to_numpy())
        if not Xs:
            return pd.DataFrame(), np.array([]), np.array([])
        X = pd.concat(Xs, ignore_index=True)
        X["series"] = pd.Categorical(X["series"], categories=sorted(self.series_codes.values()))
        return X, np.concatenate(ys), np.concatenate(buckets)

    # ----- fit -----
    def fit(self, data: dict[str, SeriesData], fit_cutoff_u: int, calib_end_u: int, log=print):
        """Train on targets <= fit_cutoff_u, calibrate on origins in (fit_cutoff_u, calib_end_u]
        whose targets are also <= calib_end_u."""
        import lightgbm as lgb

        self.series_codes = {sid: i for i, sid in enumerate(sorted(data))}
        freq = next(iter(data.values())).freq
        t0 = time.time()
        first = min(sd.u[0] for sd in data.values()) + YEAR[freq]
        step = TRAIN_STEP.get(self.group, 1) if freq == "D" else None
        X, y, _ = self._rows(data, first, fit_cutoff_u, fit_cutoff_u, step)
        ok = np.isfinite(y)
        X, y = X[ok].reset_index(drop=True), y[ok]
        self.feature_cols = list(X.columns)
        self.models = []
        for q in QUANTILES:
            m = lgb.LGBMRegressor(objective="quantile", alpha=q, **LGBM_PARAMS)
            m.fit(X, y, categorical_feature=["series"])
            self.models.append(m)
        self.n_train = len(y)
        self.fit_cutoff_u, self.calib_end_u = fit_cutoff_u, calib_end_u
        # Calibration window: the period right after the training cutoff.
        Xc, yc, bc = self._rows(data, fit_cutoff_u + 1, calib_end_u, calib_end_u, None)
        ok = np.isfinite(yc)
        if ok.sum():
            pred = self._predict_scaled(Xc[ok].reset_index(drop=True))
            self.conformal = fit_cqr(pred, yc[ok], bc[ok])
        self.n_calib = int(ok.sum())
        log(
            f"    fit {self.group}: {self.n_train} train rows, {self.n_calib} calib rows, "
            f"cutoff {from_units([fit_cutoff_u], freq)[0].date()}, {time.time() - t0:.0f}s"
        )
        return self

    # ----- predict -----
    def _predict_scaled(self, X: pd.DataFrame) -> np.ndarray:
        pred = np.column_stack([m.predict(X[self.feature_cols]) for m in self.models])
        return np.sort(pred, axis=1)

    def predict(self, sd: SeriesData, origin_u, h, conformal: bool = True) -> np.ndarray:
        """Quantiles in original units, shape (n, 11)."""
        origin_u, h = np.asarray(origin_u), np.asarray(h)
        X, zt, st = self._design(sd, origin_u, h)
        pred = self._predict_scaled(X)
        if conformal:
            buckets = np.array([horizon_bucket(int(x), sd.freq) for x in h])
            pred = apply_cqr(pred, buckets, self.conformal)
        qz = zt[:, None] + st[:, None] * pred
        return clip_to_bounds(inverse(qz, sd.spec), sd.spec)


def fit_for_block(
    data: dict[str, SeriesData], group: str, test_start_u: int, log=print
) -> LGBMQuantileForecaster:
    """Walk-forward block: train up to 1 year before test start, calibrate on that last year."""
    freq = next(iter(data.values())).freq
    calib_start = test_start_u - YEAR[freq]
    return LGBMQuantileForecaster(group).fit(data, calib_start - 1, test_start_u - 1, log=log)


def walk_forward_runner(data: dict[str, SeriesData], tasks: pd.DataFrame, log=print) -> np.ndarray:
    """Refit once per calendar year of test origins (expanding window, no look-ahead)."""
    out = np.full((len(tasks), len(QCOLS)), np.nan)
    for group, gidx in tasks.groupby("group").indices.items():
        gdata = {s: sd for s, sd in data.items() if model_group(sd.spec) == group}
        freq = next(iter(gdata.values())).freq
        sub = tasks.iloc[gidx]
        years = from_units(sub["origin_u"].to_numpy(), freq).year.to_numpy()
        for year in np.unique(years):
            start_u = date_to_unit(pd.Timestamp(year=int(year), month=1, day=1).date(), freq)
            model = fit_for_block(gdata, group, start_u, log=log)
            bidx = gidx[years == year]
            for sid, sidx in tasks.iloc[bidx].groupby("series_id").indices.items():
                rows = bidx[sidx]
                out[rows] = model.predict(
                    gdata[sid], tasks["origin_u"].to_numpy()[rows], tasks["h"].to_numpy()[rows]
                )
    return out
