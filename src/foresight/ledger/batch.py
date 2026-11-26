"""`foresight predict-batch`: auto-generated weekly questions + manual questions -> ledger.

Auto questions are built directly as QuestionSpecs (no LLM parsing needed) from a seed derived
from the ISO week, so a week's batch is reproducible and written at most once.
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import yaml

from foresight.data import store
from foresight.data.catalog import Catalog, SeriesSpec
from foresight.ledger import db
from foresight.llm.schemas import QuestionSpec

ALLOCATION = {"weather": 10, "markets": 6, "macro": 4}
DAILY_OFFSETS = [1, 2, 3, 5, 7]


def week_tag(d: date) -> str:
    y, w, _ = d.isocalendar()
    return f"auto-{y}-W{w:02d}"


def _round_sig(x: float, sig: int = 3) -> float:
    if x == 0:
        return 0.0
    return round(x, sig - 1 - math.floor(math.log10(abs(x))))


def _next_weekday(d: date) -> date:
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def _target(spec: SeriesSpec, today: date, last: date, rng) -> date | None:
    if spec.frequency == "M":
        m = last.month  # next month after the latest release
        return date(last.year + m // 12, m % 12 + 1, 1)
    d = today + timedelta(days=int(rng.choice(DAILY_OFFSETS)))
    if spec.calendar == "business":
        d = _next_weekday(d)
    return d if (d - last).days <= 30 else None


def _name(spec: SeriesSpec) -> str:
    return spec.aliases[0] if spec.aliases else spec.series_id


def make_question(spec: SeriesSpec, today: date, rng) -> tuple[str, QuestionSpec] | None:
    df = store.load_series(spec.series_id)
    if df.empty:
        return None
    last = df["ds"].max().date()
    target = _target(spec, today, last, rng)
    if target is None:
        return None
    name, unit, when = _name(spec), spec.unit, target.isoformat()
    base = dict(supported=True, series_id=spec.series_id, target_date=target, unit=unit)
    recent = df["y"].to_numpy()[-30:]
    kind = rng.choice(["threshold", "direction", "interval"], p=[0.55, 0.3, 0.15])
    if spec.series_id.endswith("_precip"):
        thr = float(rng.choice([0.0, 1.0, 5.0]))
        text = (
            f"Will {name} on {when} be more than {thr:g} mm?"
            if thr
            else f"Will there be any precipitation ({name}) on {when}?"
        )
        return text, QuestionSpec(**base, question_type="threshold", operator=">", threshold=thr)
    if kind == "interval":
        return (
            f"What is the 80% range for {name} on {when}?",
            QuestionSpec(**base, question_type="interval", interval_level=0.8),
        )
    if kind == "direction":
        op = ">" if rng.random() < 0.5 else "<"
        word = "higher" if op == ">" else "lower"
        return (
            f"Will {name} on {when} be {word} than its latest value?",
            QuestionSpec(**base, question_type="direction", operator=op),
        )
    thr = _round_sig(float(np.median(recent)))
    op = ">" if rng.random() < 0.5 else "<"
    word = "above" if op == ">" else "below"
    return (
        f"Will {name} be {word} {thr:g} {unit} on {when}?",
        QuestionSpec(**base, question_type="threshold", operator=op, threshold=thr),
    )


def weekly_questions(catalog: Catalog, today: date) -> list[tuple[str, QuestionSpec]]:
    tag = week_tag(today)
    rng = np.random.default_rng(int(tag[5:9]) * 100 + int(tag[-2:]))
    have = {sid for sid in catalog.ids() if not store.load_series(sid).empty}
    alloc = dict(ALLOCATION)
    domains_with_data = {catalog[s].domain for s in have}
    spare = sum(n for d, n in alloc.items() if d not in domains_with_data)
    for d in list(alloc):
        if d not in domains_with_data:
            alloc[d] = 0
    if spare:
        for d in [d for d in ("weather", "markets") if d in domains_with_data]:
            alloc[d] += spare // 2
    out = []
    for domain, n in alloc.items():
        pool = [s for s in catalog.by_domain(domain) if s.series_id in have]
        if not pool or n == 0:
            continue
        order = rng.permutation(len(pool))
        i = 0
        while sum(1 for _, q in out if catalog[q.series_id].domain == domain) < n and i < 5 * n:
            q = make_question(pool[order[i % len(pool)]], today, rng)
            i += 1
            if q and all(q[0] != t for t, _ in out):
                out.append(q)
    return out


def load_manual(path: Path = Path("questions/manual.yaml")) -> list[dict]:
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [q if isinstance(q, dict) else {"question": q} for q in raw.get("questions") or []]


def run_batch(
    with_llm: bool = True, include_auto: bool = True, echo=print, now: datetime | None = None
) -> dict[str, int]:
    from foresight.data.catalog import load_catalog
    from foresight.llm.context import pasted
    from foresight.pipeline import answer_spec, ask

    now = now or datetime.now(tz=UTC)
    catalog = load_catalog()
    con = db.connect()
    counts = {"auto": 0, "manual": 0, "refused": 0, "skipped": 0}
    tag = week_tag(now.date())
    if include_auto and not db.batch_exists(con, tag):
        for text, spec in weekly_questions(catalog, now.date()):
            p = answer_spec(
                text, spec, catalog, now, [], None, "none", source="auto", explain_with_llm=False
            )
            db.insert_prediction(con, p, batch=tag)
            counts["auto"] += 1
            echo(f"  auto   p={p.p_final:.2f}  {text}")
    elif include_auto:
        echo(f"  batch {tag} already logged; skipping auto questions")
    client = None
    if with_llm:
        from foresight.llm.client import LLMClient

        client = LLMClient()
        client.health_check()
    for item in load_manual():
        q = item["question"]
        if db.question_exists(con, q):
            counts["skipped"] += 1
            continue
        if client is None:
            echo(f"  skip manual (needs the LLM parser): {q}")
            counts["skipped"] += 1
            continue
        ctx = pasted(item["context"], None, now) if item.get("context") else []
        ans = ask(q, context=ctx, client=client, created_at=now, source="manual")
        if ans.prediction is None:
            echo(f"  refused: {q} -> {ans.refusal}")
            counts["refused"] += 1
            continue
        db.insert_prediction(con, ans.prediction, batch=f"manual-{tag[5:]}")
        counts["manual"] += 1
        echo(f"  manual p={ans.prediction.p_final:.2f}  {q}")
    con.close()
    return counts
