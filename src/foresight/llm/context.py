"""Text context for the adjuster: pasted text first, optional RSS headlines behind a flag.

Rule 4 (point-in-time): every item carries a publish time, and only items published strictly
before the question's creation time are ever shown to the LLM.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime

import httpx

from foresight.config import get_settings
from foresight.data.catalog import SeriesSpec
from foresight.llm.schemas import ContextItem


def pasted(text: str, published_at: datetime | None, created_at: datetime) -> list[ContextItem]:
    """One item per non-empty paragraph. Default publish time: just before question creation."""
    when = published_at or (created_at - timedelta(seconds=1))
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    return [ContextItem(text=p, source="pasted", published_at=when) for p in paras]


def _keywords(spec: SeriesSpec) -> set[str]:
    words = set()
    for a in [*spec.aliases, spec.description]:
        for w in re.findall(r"[A-Za-z][A-Za-z/&]+", a):
            if len(w) > 3 and w.lower() not in {
                "daily",
                "close",
                "temperature",
                "maximum",
                "minimum",
                "price",
                "rate",
                "local",
                "calendar",
            }:
                words.add(w.lower())
    return words


def parse_rss(xml_text: str, source: str) -> list[ContextItem]:
    items = []
    root = ET.fromstring(xml_text)
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        desc = re.sub(r"<[^>]+>", " ", it.findtext("description") or "").strip()
        pub = it.findtext("pubDate")
        if not pub or not title:
            continue
        try:
            when = parsedate_to_datetime(pub).astimezone(UTC)
        except (TypeError, ValueError):
            continue
        items.append(ContextItem(text=f"{title}. {desc}".strip(), source=source, published_at=when))
    return items


def rss_headlines(
    spec: SeriesSpec, created_at: datetime, max_items: int = 5, client: httpx.Client | None = None
) -> list[ContextItem]:
    s = get_settings()
    if not s.rss_enabled:
        return []
    feeds = [f.strip() for f in s.rss_feeds.split(",") if f.strip()]
    client = client or httpx.Client(timeout=10, follow_redirects=True)
    kws = _keywords(spec)
    found: list[ContextItem] = []
    for url in feeds:
        try:
            resp = client.get(url)
            resp.raise_for_status()
            items = parse_rss(resp.text, source=url)
        except Exception:
            continue
        for it in items:
            fresh = created_at - timedelta(days=3) <= it.published_at < created_at
            if fresh and any(k in it.text.lower() for k in kws):
                found.append(it)
    found.sort(key=lambda it: it.published_at, reverse=True)
    return found[:max_items]
