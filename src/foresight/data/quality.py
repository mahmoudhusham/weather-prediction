"""Data quality report: coverage, gaps, outliers and freshness per series."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from foresight.data import store
from foresight.data.catalog import Catalog, SeriesSpec

OUTLIER_Z = 6.0
_FREQ = {"daily": "D", "business": "B", "monthly": "MS"}


@dataclass
class QualityRow:
    series_id: str
    domain: str
    rows: int
    first: str
    last: str
    days_stale: int | None
    missing: int
    longest_gap: int
    outliers: int | None
    last_ingested_utc: str


def expected_index(first: pd.Timestamp, last: pd.Timestamp, calendar: str) -> pd.DatetimeIndex:
    return pd.date_range(first, last, freq=_FREQ[calendar])


def missing_stats(ds: pd.Series, calendar: str) -> tuple[int, int]:
    """(# expected periods missing, longest run of consecutive missing periods)."""
    if ds.empty:
        return 0, 0
    expected = expected_index(ds.min(), ds.max(), calendar)
    present = expected.isin(pd.DatetimeIndex(ds))
    missing = int((~present).sum())
    longest, run = 0, 0
    for p in present:
        run = 0 if p else run + 1
        longest = max(longest, run)
    return missing, longest


def outlier_count(y: pd.Series, z: float = OUTLIER_Z, log: bool = False) -> int | None:
    """Count period-to-period changes more than `z` robust SDs from the median change.

    `log=True` uses log returns (prices, whose changes scale with the level).
    Returns None when the spread is zero (e.g. precipitation: most changes are 0).
    """
    d = (np.log(y).diff() if log else y.diff()).dropna()
    if len(d) < 10:
        return None
    med = d.median()
    mad = 1.4826 * (d - med).abs().median()
    if mad == 0:
        return None
    return int(((d - med).abs() / mad > z).sum())


def quality_row(spec: SeriesSpec, df: pd.DataFrame, meta: dict, today: date) -> QualityRow:
    if df.empty:
        return QualityRow(spec.series_id, spec.domain, 0, "-", "-", None, 0, 0, None, "-")
    missing, longest = missing_stats(df["ds"], spec.calendar)
    last = df["ds"].max()
    return QualityRow(
        series_id=spec.series_id,
        domain=spec.domain,
        rows=len(df),
        first=str(df["ds"].min().date()),
        last=str(last.date()),
        days_stale=(pd.Timestamp(today) - last).days,
        missing=missing,
        longest_gap=longest,
        outliers=outlier_count(df["y"], log=spec.domain == "markets"),
        last_ingested_utc=meta.get(spec.series_id, {}).get("last_ingested_utc", "-")[:19],
    )


def quality_report(
    catalog: Catalog, data_dir: Path | None = None, today: date | None = None
) -> pd.DataFrame:
    today = today or datetime.now(tz=UTC).date()
    meta = store.read_meta(data_dir)
    rows = [
        asdict(quality_row(s, store.load_series(s.series_id, data_dir), meta, today))
        for s in catalog.specs()
    ]
    df = pd.DataFrame(rows)
    for col in ("days_stale", "outliers"):
        df[col] = df[col].astype("Int64")
    return df


def to_markdown(report: pd.DataFrame) -> str:
    cols = list(report.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in report.iterrows():
        cells = ["-" if pd.isna(v) else str(v) for v in r.tolist()]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
