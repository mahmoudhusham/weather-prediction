"""Incremental, idempotent ingestion of catalog series into Parquet."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from foresight.data import store
from foresight.data.catalog import Catalog, SeriesSpec
from foresight.data.sources import DataSource, make_source
from foresight.data.validate import validate_frame

# Re-fetch this much history on every run so late corrections overwrite stored values.
# Weather: the last ~5 days of the Open-Meteo archive are preliminary until ERA5 catches up.
OVERLAP = {"D": timedelta(days=7), "M": timedelta(days=92)}
OVERLAP_BY_SOURCE = {"openmeteo": timedelta(days=10)}


@dataclass
class IngestResult:
    series_id: str
    ok: bool
    fetched_rows: int = 0
    total_rows: int = 0
    changed: bool = False
    error: str | None = None


def fetch_start(spec: SeriesSpec, existing: pd.DataFrame) -> date:
    if existing.empty:
        return spec.start
    last = existing["ds"].max().date()
    overlap = OVERLAP_BY_SOURCE.get(spec.source, OVERLAP[spec.frequency])
    return max(spec.start, last - overlap)


def merge(existing: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Upsert on ds: new values win, old dates the source no longer returns are kept."""
    if existing.empty:
        return new.reset_index(drop=True)
    if new.empty:
        return existing.reset_index(drop=True)
    out = pd.concat([existing, new], ignore_index=True)
    out = out.drop_duplicates("ds", keep="last").sort_values("ds").reset_index(drop=True)
    return out


def ingest_series(
    spec: SeriesSpec,
    source: DataSource,
    data_dir: Path | None = None,
    today: date | None = None,
) -> IngestResult:
    today = today or datetime.now(tz=UTC).date()
    try:
        existing = store.load_series(spec.series_id, data_dir)
        start = fetch_start(spec, existing)
        new = source.fetch(spec, start, today)
        validate_frame(new, spec)
        merged = merge(existing, new)
        validate_frame(merged, spec)
        if merged.empty:
            return IngestResult(spec.series_id, ok=False, error="source returned no data")
        changed = store.write_series(merged, spec.series_id, data_dir)
        store.update_meta(
            spec.series_id,
            {
                "rows": len(merged),
                "first": str(merged["ds"].min().date()),
                "last": str(merged["ds"].max().date()),
            },
            data_dir,
        )
        return IngestResult(spec.series_id, True, len(new), len(merged), changed)
    except Exception as e:  # one bad series must not stop the others
        return IngestResult(spec.series_id, ok=False, error=f"{type(e).__name__}: {e}")


def ingest_all(
    catalog: Catalog,
    series_ids: list[str] | None = None,
    domain: str | None = None,
    data_dir: Path | None = None,
    sources: dict[str, DataSource] | None = None,
    today: date | None = None,
    on_result=None,
) -> list[IngestResult]:
    specs = list(catalog.specs())
    if series_ids:
        specs = [catalog[s] for s in series_ids]
    if domain:
        specs = [s for s in specs if s.domain == domain]
    sources = dict(sources or {})
    results = []
    for spec in specs:
        if spec.source not in sources:
            sources[spec.source] = make_source(spec.source)
        res = ingest_series(spec, sources[spec.source], data_dir, today)
        results.append(res)
        if on_result:
            on_result(res)
    return results
