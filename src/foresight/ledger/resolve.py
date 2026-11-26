"""Resolver: once the real value for a prediction's target date is in the data, score it."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from foresight.data import store
from foresight.ledger import db


def outcome_of(row: pd.Series, value: float) -> int:
    qt, op = row["question_type"], row["operator"]
    if qt == "interval":
        return int(row["interval_lo"] <= value <= row["interval_hi"])
    thr = row["origin_value"] if qt == "direction" else row["threshold"]
    if op == ">":
        return int(value > thr)
    if op == ">=":
        return int(value >= thr)
    if op == "<":
        return int(value < thr)
    if op == "<=":
        return int(value <= thr)
    if op == "between":
        return int(row["threshold"] <= value <= row["threshold_high"])
    raise ValueError(f"unknown operator {op}")


def _brier(p, o) -> float | None:
    return None if p is None or pd.isna(p) else float((p - o) ** 2)


def resolve_all(con, now: datetime | None = None, data_dir=None) -> dict[str, int]:
    """Resolve every open prediction whose target date is covered by the stored data."""
    now = now or datetime.now(tz=UTC)
    df = db.predictions_df(con)
    open_ = df[df["status"].isna()]
    counts = {"resolved": 0, "void": 0, "pending": 0}
    cache: dict[str, pd.DataFrame] = {}
    for _, row in open_.iterrows():
        sid = row["series_id"]
        if sid not in cache:
            cache[sid] = store.load_series(sid, data_dir)
        data = cache[sid]
        target = pd.Timestamp(row["target_date"])
        if data.empty or data["ds"].max() < target:
            counts["pending"] += 1
            continue
        hit = data.loc[data["ds"] == target, "y"]
        base = {"prediction_id": row["prediction_id"], "resolved_at": now.isoformat()}
        if hit.empty:  # e.g. market holiday: no observation exists for that date
            db.insert_resolution(
                con,
                {
                    **base,
                    "status": "void",
                    "outcome_value": None,
                    "outcome": None,
                    "brier_final": None,
                    "brier_model": None,
                    "brier_climatology": None,
                    "brier_naive": None,
                },
            )
            counts["void"] += 1
            continue
        value = float(hit.iloc[0])
        o = outcome_of(row, value)
        db.insert_resolution(
            con,
            {
                **base,
                "status": "resolved",
                "outcome_value": value,
                "outcome": o,
                "brier_final": _brier(row["p_final"], o),
                "brier_model": _brier(row["p_model"], o),
                "brier_climatology": _brier(row["p_climatology"], o),
                "brier_naive": _brier(row["p_naive"], o),
            },
        )
        counts["resolved"] += 1
    return counts


def scoreboard(df: pd.DataFrame) -> dict:
    """Summary over resolved probability questions (interval questions reported separately)."""
    r = df[(df["status"] == "resolved")]
    prob = r[r["question_type"] != "interval"]
    iv = r[r["question_type"] == "interval"]
    out = {
        "n_predictions": len(df),
        "n_resolved": len(r),
        "n_pending": int(df["status"].isna().sum()),
        "n_void": int((df["status"] == "void").sum()),
        "n_scored_probability": len(prob),
    }
    if len(prob):
        for k in ("final", "model", "climatology", "naive"):
            out[f"brier_{k}"] = float(prob[f"brier_{k}"].mean())
        bc = out["brier_climatology"]
        out["bss_vs_climatology"] = float(1 - out["brier_final"] / bc) if bc > 0 else np.nan
        out["base_rate"] = float(prob["outcome"].mean())
    if len(iv):
        out["interval_coverage"] = float(iv["outcome"].mean())
        out["interval_nominal"] = float(iv["interval_level"].mean())
    return out
