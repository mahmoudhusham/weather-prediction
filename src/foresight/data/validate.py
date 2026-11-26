"""Schema validation for long-format series frames. Runs before anything is written."""

from __future__ import annotations

import pandas as pd

from foresight.data.catalog import SeriesSpec
from foresight.data.sources.base import COLUMNS


class SchemaError(ValueError):
    pass


def validate_frame(df: pd.DataFrame, spec: SeriesSpec) -> None:
    """Raise SchemaError if the frame breaks the contract for this series."""
    sid = spec.series_id
    if list(df.columns) != COLUMNS:
        raise SchemaError(f"{sid}: columns {list(df.columns)} != {COLUMNS}")
    if df.empty:
        return
    if not pd.api.types.is_datetime64_ns_dtype(df["ds"]) or df["ds"].dt.tz is not None:
        raise SchemaError(f"{sid}: ds must be naive datetime64[ns], got {df['ds'].dtype}")
    if not pd.api.types.is_float_dtype(df["y"]):
        raise SchemaError(f"{sid}: y must be float, got {df['y'].dtype}")
    if df[COLUMNS].isna().any().any():
        raise SchemaError(f"{sid}: null values present")
    if (df["series_id"] != sid).any():
        raise SchemaError(f"{sid}: frame contains other series ids")
    if df["ds"].duplicated().any():
        raise SchemaError(f"{sid}: duplicate dates")
    if not df["ds"].is_monotonic_increasing:
        raise SchemaError(f"{sid}: dates not sorted")
    if (df["ds"] != df["ds"].dt.normalize()).any():
        raise SchemaError(f"{sid}: ds must be calendar dates (no time of day)")
    if spec.frequency == "M" and (df["ds"].dt.day != 1).any():
        raise SchemaError(f"{sid}: monthly series must be dated on the 1st of the month")
    lo, hi = spec.bounds
    bad = df[(df["y"] < lo) | (df["y"] > hi)]
    if not bad.empty:
        first = bad.iloc[0]
        raise SchemaError(
            f"{sid}: {len(bad)} values outside bounds [{lo}, {hi}], "
            f"e.g. {first['y']} on {first['ds'].date()}"
        )
