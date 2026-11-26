"""Parquet storage: one long-format file per series in `<data_dir>/raw/`."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from foresight.data.sources.base import COLUMNS


def _raw_dir(data_dir: Path | None) -> Path:
    if data_dir is None:
        from foresight.config import get_settings

        data_dir = get_settings().foresight_data_dir
    return Path(data_dir) / "raw"


def series_path(series_id: str, data_dir: Path | None = None) -> Path:
    return _raw_dir(data_dir) / f"{series_id}.parquet"


def load_series(series_id: str, data_dir: Path | None = None) -> pd.DataFrame:
    """Load one series (empty frame if it has never been ingested)."""
    path = series_path(series_id, data_dir)
    if not path.exists():
        return pd.DataFrame(
            {
                "series_id": pd.Series(dtype="string"),
                "ds": pd.Series(dtype="datetime64[ns]"),
                "y": pd.Series(dtype="float64"),
            }
        )
    df = pd.read_parquet(path)
    df["series_id"] = df["series_id"].astype("string")
    df["ds"] = pd.to_datetime(df["ds"]).astype("datetime64[ns]")
    return df[COLUMNS]


def load_many(series_ids: list[str], data_dir: Path | None = None) -> pd.DataFrame:
    frames = [load_series(s, data_dir) for s in series_ids]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return load_series("__none__", data_dir)
    return pd.concat(frames, ignore_index=True)


def write_series(df: pd.DataFrame, series_id: str, data_dir: Path | None = None) -> bool:
    """Atomically write a series. Returns False (and writes nothing) if content is unchanged."""
    path = series_path(series_id, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df[COLUMNS].reset_index(drop=True)
    if path.exists() and load_series(series_id, data_dir).equals(df):
        return False
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return True


def _meta_path(data_dir: Path | None) -> Path:
    return _raw_dir(data_dir) / "_ingest_meta.json"


def read_meta(data_dir: Path | None = None) -> dict[str, dict]:
    path = _meta_path(data_dir)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def update_meta(series_id: str, info: dict, data_dir: Path | None = None) -> None:
    meta = read_meta(data_dir)
    meta[series_id] = {**info, "last_ingested_utc": datetime.now(tz=UTC).isoformat()}
    path = _meta_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
