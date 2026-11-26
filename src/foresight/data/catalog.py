"""Series catalog: typed view of `data/catalog.yaml`."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

Domain = Literal["weather", "markets", "macro"]
Source = Literal["openmeteo", "fred", "yfinance"]


class SeriesSpec(BaseModel):
    """Metadata for one series. `series_id` is the key used everywhere else."""

    series_id: str
    domain: Domain
    source: Source
    frequency: Literal["D", "M"]
    calendar: Literal["daily", "business", "monthly"]
    unit: str
    timezone: str
    description: str
    aliases: list[str] = Field(default_factory=list)
    start: date
    bounds: tuple[float, float]
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("bounds")
    @classmethod
    def _bounds_ordered(cls, v: tuple[float, float]) -> tuple[float, float]:
        if v[0] >= v[1]:
            raise ValueError(f"bounds must be (low, high) with low < high, got {v}")
        return v


class Catalog(BaseModel):
    series: dict[str, SeriesSpec]

    def __getitem__(self, series_id: str) -> SeriesSpec:
        try:
            return self.series[series_id]
        except KeyError:
            raise KeyError(f"Unknown series_id '{series_id}'") from None

    def __contains__(self, series_id: object) -> bool:
        return series_id in self.series

    def specs(self) -> Iterator[SeriesSpec]:
        return iter(self.series.values())

    def __len__(self) -> int:
        return len(self.series)

    def ids(self) -> list[str]:
        return list(self.series)

    def by_domain(self, domain: str) -> list[SeriesSpec]:
        return [s for s in self.series.values() if s.domain == domain]

    def domains(self) -> list[str]:
        return sorted({s.domain for s in self.series.values()})


def load_catalog(path: Path | None = None) -> Catalog:
    if path is None:
        from foresight.config import get_settings

        path = get_settings().catalog_path
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    entries = raw.get("series") or {}
    return Catalog(series={sid: SeriesSpec(series_id=sid, **b) for sid, b in entries.items()})
