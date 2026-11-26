"""Question parser: plain English -> validated QuestionSpec.

The LLM fills a strict JSON schema; everything that can be checked in code is checked in code:
the series must exist, units are converted deterministically, and the target date must be in
the future and within the model's horizon. Anything else is refused with a reason.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from functools import lru_cache
from typing import Literal

from pydantic import create_model

from foresight.data.catalog import Catalog, SeriesSpec
from foresight.llm.client import LLMClient
from foresight.llm.schemas import ParsedQuestion, QuestionSpec, QuestionType
from foresight.models.common import MAX_HORIZON

SYSTEM = """You convert forecasting questions into JSON. You never forecast anything yourself.

Rules:
- Use ONLY series ids from the catalog below. If no series can settle the question (other city,
  other variable, other asset, an opinion, advice, or not a forecasting question), set
  supported=false and give a short reason.
- target_date is the single calendar date (YYYY-MM-DD) the question is about. Resolve relative
  dates ("tomorrow", "next Monday", "in 10 days") using the calendar below.
  For monthly series (CPI, unemployment) use the first day of the month, e.g. 2026-12-01.
- question_type:
  * threshold: above/below/at least/at most a number -> operator > >= < <= and threshold.
  * range: between two numbers -> operator "between", threshold (low) and threshold_high.
  * direction: higher/lower than today -> operator ">" (higher) or "<" (lower), threshold null.
  * interval: user asks for a range/interval with a confidence, e.g. "80% range" ->
    interval_level 0.8, operator null, threshold null.
    Open questions asking for a value ("what will X be", "how hot will it be",
    "what will the price of X be") are also interval with interval_level 0.8.
- "rain"/"any precipitation" means precipitation > 0 mm. "freezing" means 0 degC.
  "hit"/"reach"/"at least" means >=. "exceed"/"above"/"over"/"more than" means >.
  "below"/"under"/"less than" means <. "at or below" means <=.
- Write numbers in full (80k -> 80000, $4,000 -> 4000, 4.5% -> 4.5).
- unit: the unit the USER wrote: degC, degF, mm, inch, cm, percent, USD, index, or null.
- Questions about the past or today are still parsed normally (code checks dates).
- Asking whether to buy/sell/invest is financial advice: supported=false.
"""


_STOP = {
    "the",
    "will",
    "what",
    "be",
    "on",
    "in",
    "of",
    "and",
    "than",
    "today",
    "close",
    "daily",
    "above",
    "below",
    "over",
    "under",
    "more",
    "less",
    "give",
    "range",
    "for",
    "price",
}


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9&/]+", text.lower()) if len(t) > 1} - _STOP


def candidate_series(question: str, catalog: Catalog, k: int = 8) -> list[SeriesSpec]:
    """Keyword retrieval: the k series whose id/aliases/description overlap the question most.

    Shrinks the prompt ~4x (the CPU model's prompt processing dominates latency). If nothing
    overlaps, the full catalog is shown so the LLM can still refuse with a reason.
    """
    q = _tokens(question)
    scored = []
    for i, sp in enumerate(catalog.specs()):
        words = _tokens(" ".join([sp.series_id.replace("_", " "), sp.description, *sp.aliases]))
        scored.append((len(q & words), -i, sp))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    if not scored or scored[0][0] == 0:
        return list(catalog.specs())
    return [sp for score, _, sp in scored[:k] if score > 0]


def catalog_prompt(specs) -> str:
    """Compact catalog: one short line per series keeps the prompt small for a CPU model."""
    lines = [
        f"{sp.series_id} = {sp.aliases[0] if sp.aliases else sp.description} ({sp.unit})"
        for sp in specs
    ]
    return "Catalog (id = meaning (unit)):\n" + "\n".join(lines)


def calendar_prompt(today: date, days: int = 36) -> str:
    rows = []
    for i in range(days):
        d = today + timedelta(days=i)
        tag = "=today" if i == 0 else "=tomorrow" if i == 1 else ""
        rows.append(f"{d.strftime('%a')} {d.isoformat()}{tag}")
    return "Calendar: " + ", ".join(rows)


@lru_cache(maxsize=64)
def _schema_for(ids: tuple[str, ...]) -> type[ParsedQuestion]:
    """ParsedQuestion with series_id constrained to the candidate ids (enum in the JSON schema).

    series_id, target_date and question_type are *required* here: with nullable fields the
    small model tends to emit null instead of choosing. Refusals are carried by
    supported=false, in which case the other fields are ignored by `finalize`.
    """
    return create_model(
        "ParsedQuestionCatalog",
        __base__=ParsedQuestion,
        series_id=(Literal[ids], ...),  # type: ignore[valid-type]
        target_date=(date, ...),
        question_type=(QuestionType, ...),
    )


# ---------- deterministic post-processing ----------

_UNIT_ALIASES = {
    "c": "degC",
    "°c": "degC",
    "degc": "degC",
    "celsius": "degC",
    "degrees": "degC",
    "f": "degF",
    "°f": "degF",
    "degf": "degF",
    "fahrenheit": "degF",
    "mm": "mm",
    "millimeters": "mm",
    "inch": "inch",
    "inches": "inch",
    "in": "inch",
    "cm": "cm",
    "%": "percent",
    "percent": "percent",
}


def convert_threshold(value: float | None, unit: str | None, spec: SeriesSpec) -> float | None:
    """Convert a user threshold into the catalog unit of the series (F->C, inch/cm->mm)."""
    if value is None or unit is None:
        return value
    u = _UNIT_ALIASES.get(unit.strip().lower(), unit)
    if spec.unit == "degC" and u == "degF":
        return round((value - 32) * 5 / 9, 4)
    if spec.unit == "mm" and u == "inch":
        return round(value * 25.4, 4)
    if spec.unit == "mm" and u == "cm":
        return round(value * 10, 4)
    return value


def last_allowed_date(spec: SeriesSpec, last_obs: date) -> date:
    if spec.frequency == "M":
        m = last_obs.month - 1 + MAX_HORIZON["M"]
        return date(last_obs.year + m // 12, m % 12 + 1, 1)
    return last_obs + timedelta(days=MAX_HORIZON["D"])


def refuse(reason: str) -> QuestionSpec:
    return QuestionSpec(supported=False, reason_if_unsupported=reason)


def finalize(
    raw: ParsedQuestion,
    catalog: Catalog,
    today: date,
    last_obs: dict[str, date],
    question: str = "",
) -> QuestionSpec:
    """Validate the LLM output and turn it into a QuestionSpec (or a polite refusal)."""
    if not raw.supported:
        return refuse(raw.reason_if_unsupported or "No series in the catalog can settle this.")
    if not raw.series_id or raw.series_id not in catalog:
        return refuse(f"'{raw.series_id}' is not a series in the catalog.")
    spec = catalog[raw.series_id]
    if raw.target_date is None:
        return refuse("The question needs a specific target date.")
    target = raw.target_date
    if spec.frequency == "M":
        target = target.replace(day=1)
    qtype = raw.question_type
    op = raw.operator
    if qtype is None:
        return refuse("Could not tell what kind of question this is.")
    words_dir = re.search(
        r"\b(higher|lower|above|below|rise|fall|up|down|more|less)\b", question.lower()
    )
    no_comparison = raw.threshold is None or (qtype == "threshold" and op is None)
    if qtype == "direction" and op is None and not words_dir:
        no_comparison = True
    if (
        qtype in ("threshold", "range", "direction")
        and no_comparison
        and not (qtype == "direction" and words_dir)
    ):
        # A series and a date but no number to compare against ("what will X be on ...?"):
        # answer it as an open question instead of refusing.
        qtype = "interval"
    level = None
    if qtype == "interval":
        level = raw.interval_level or 0.8
        if level > 1:
            level = level / 100
        if not 0 < level < 1:
            return refuse("Interval level must be between 0 and 100%.")
        op = thr = thr_hi = None
    elif qtype == "direction":
        if op is None:  # small models often drop the operator; read it from the words
            ql = question.lower()
            if re.search(r"\b(higher|above|rise|up|more)\b", ql):
                op = ">"
            elif re.search(r"\b(lower|below|fall|down|less)\b", ql):
                op = "<"
        if op not in (">", "<", ">=", "<="):
            return refuse("Direction questions need 'higher' or 'lower'.")
        op = ">" if op in (">", ">=") else "<"
        thr = thr_hi = None
    else:
        thr = convert_threshold(raw.threshold, raw.unit, spec)
        thr_hi = convert_threshold(raw.threshold_high, raw.unit, spec)
        if qtype == "range" or op == "between":
            qtype, op = "range", "between"
            if thr is None or thr_hi is None:
                return refuse("A range question needs two numbers.")
            thr, thr_hi = min(thr, thr_hi), max(thr, thr_hi)
        elif op is None or thr is None:
            return refuse("A threshold question needs a comparison and a number.")
        if spec.unit == "mm" and op == ">=" and thr == 0:
            op = ">"  # ">= 0 mm" is always true; the user means "any rain at all"
    if spec.calendar == "business" and target.weekday() >= 5:
        return refuse(
            f"{target} is a {target.strftime('%A')}: {spec.series_id} has no close on weekends. "
            "Ask about a weekday."
        )
    lo = last_obs.get(spec.series_id)
    if lo is None:
        return refuse(f"No data has been ingested for {spec.series_id} yet.")
    # Monthly values are dated on the 1st but published weeks later, so for them "future"
    # means "after the latest release", not "after today".
    already_known = target <= lo if spec.frequency == "M" else (target <= today or target <= lo)
    if already_known:
        return refuse(
            f"{target} is not in the future. Foresight only forecasts dates after today "
            f"({today}) and after the latest data ({lo})."
        )
    if target > last_allowed_date(spec, lo):
        limit = "3 months" if spec.frequency == "M" else "30 days"
        return refuse(
            f"{target} is too far ahead: the model forecasts at most {limit} past the latest "
            f"data ({lo}), i.e. until {last_allowed_date(spec, lo)}."
        )
    return QuestionSpec(
        supported=True,
        series_id=spec.series_id,
        target_date=target,
        question_type=qtype,
        operator=op,
        threshold=thr,
        threshold_high=thr_hi,
        unit=spec.unit,
        interval_level=level,
    )


def parse_question(
    question: str,
    catalog: Catalog,
    today: date,
    last_obs: dict[str, date],
    client: LLMClient,
) -> tuple[QuestionSpec, ParsedQuestion]:
    specs = candidate_series(question, catalog)
    system = SYSTEM + "\n" + catalog_prompt(specs) + "\n\n" + calendar_prompt(today)
    ids = tuple(sp.series_id for sp in specs)
    raw = client.structured(system, f"Question: {question}", _schema_for(ids))
    return finalize(raw, catalog, today, last_obs, question), raw
