"""Bounded LLM adjustment. The LLM picks a category, never a number; code maps it to a fixed
log-odds shift. No context -> no call and adjustment 'none'. A non-'none' choice must quote a
sentence that actually appears in the context, otherwise it is forced back to 'none'."""

from __future__ import annotations

import math
import re
from datetime import datetime

from foresight.llm.client import LLMClient
from foresight.llm.schemas import AdjusterOutput, Adjustment, ContextItem, QuestionSpec

SHIFTS: dict[str, float] = {
    "strong_down": -0.8,
    "down": -0.4,
    "none": 0.0,
    "up": 0.4,
    "strong_up": 0.8,
}
P_MIN, P_MAX = 0.01, 0.99

SYSTEM = """You review a statistical forecast against short news/context snippets.
The probability comes from a time-series model that has NOT seen the context.
Decide whether the context gives specific, credible information that should move the
probability of the event. Choose one category:
strong_down, down, none, up, strong_up.
- Choose none unless a context sentence clearly bears on THIS event on THIS date.
- 'up' means the event becomes more likely.
- If you choose anything other than none, copy the single most relevant sentence from the
  context word for word into evidence_quote.
Do not output any probabilities or numbers of your own."""


def shift_probability(p: float, adjustment: Adjustment, shifts: dict[str, float] = SHIFTS):
    p = min(max(p, P_MIN), P_MAX)
    if shifts[adjustment] == 0:
        return p
    logit = math.log(p / (1 - p)) + shifts[adjustment]
    return min(max(1 / (1 + math.exp(-logit)), P_MIN), P_MAX)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s.%-]", "", s.lower())).strip()


def quote_in_context(quote: str | None, items: list[ContextItem]) -> bool:
    if not quote or len(_norm(quote)) < 12:
        return False
    q = _norm(quote)
    return any(q in _norm(it.text) for it in items)


def usable_context(items: list[ContextItem], created_at: datetime) -> list[ContextItem]:
    """Rule 4: only context published before the question was created."""
    return [it for it in items if it.published_at < created_at]


def adjust(
    question: str,
    spec: QuestionSpec,
    p_model: float,
    items: list[ContextItem],
    created_at: datetime,
    client: LLMClient | None,
) -> tuple[Adjustment, float, AdjusterOutput | None]:
    items = usable_context(items, created_at)
    if not items or client is None or spec.question_type == "interval":
        return "none", p_model, None
    ctx = "\n".join(
        f"[{i + 1}] ({it.published_at:%Y-%m-%d %H:%M} UTC, {it.source}) {it.text}"
        for i, it in enumerate(items)
    )
    user = (
        f"Question: {question}\nModel probability of YES: {p_model:.2f}\n"
        f"Target date: {spec.target_date}\n\nContext:\n{ctx}"
    )
    out = client.structured(SYSTEM, user, AdjusterOutput)
    adj: Adjustment = out.adjustment
    if adj != "none" and not quote_in_context(out.evidence_quote, items):
        adj = "none"  # unsupported claim -> no adjustment
    return adj, shift_probability(p_model, adj), out
