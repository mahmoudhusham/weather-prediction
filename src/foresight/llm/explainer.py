"""Plain-English explanation of a forecast. All numbers are supplied by code; the LLM only
phrases them. A template fallback is used when no LLM is available."""

from __future__ import annotations

from foresight.llm.client import LLMClient
from foresight.llm.schemas import ExplainerOutput

SYSTEM = """You explain a statistical forecast to a non-expert in 3-5 short sentences.
Use ONLY the numbers given to you; do not invent new numbers, dates or facts.
Mention the latest observed value, the forecast median and range, and the probability.
If an adjustment from news context was applied, say so briefly and why.
Educational use only: never give trading, betting or investment advice."""

DISCLAIMER = "Educational forecast only, not financial or betting advice."


def facts_block(f: dict) -> str:
    return "\n".join(f"- {k}: {v}" for k, v in f.items() if v is not None)


def template_explanation(f: dict) -> str:
    parts = [
        f"The latest observed value of {f['series']} was {f['latest_value']} "
        f"on {f['latest_date']}.",
        f"For {f['target_date']} the model's median forecast is {f['median']} "
        f"(80% range {f['range_80']}).",
    ]
    if f.get("probability") is not None:
        parts.append(f"That puts the probability of '{f['event']}' at {f['probability']}.")
    if f.get("adjustment") and f["adjustment"] != "none":
        parts.append(f"News context shifted it ({f['adjustment']}).")
    return " ".join(parts)


def explain(facts: dict, client: LLMClient | None, domain: str) -> str:
    text = template_explanation(facts)
    if client is not None:
        try:
            out = client.structured(SYSTEM, "Facts:\n" + facts_block(facts), ExplainerOutput)
            text = out.explanation.strip()
        except Exception:
            pass  # fall back to the template, never fail the answer because of prose
    if domain in ("markets", "macro"):
        text += " " + DISCLAIMER
    return text
