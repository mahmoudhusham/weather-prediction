"""Data contracts shared by the LLM layer, the pipeline and the ledger (CLAUDE.md section 4)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field

QuestionType = Literal["threshold", "range", "direction", "interval"]
Operator = Literal[">", ">=", "<", "<=", "between"]
Adjustment = Literal["strong_down", "down", "none", "up", "strong_up"]


class QuestionSpec(BaseModel):
    """Machine-readable question, produced by the LLM parser and then validated in code."""

    supported: bool
    reason_if_unsupported: str | None = None
    series_id: str | None = None
    target_date: date | None = None
    question_type: QuestionType | None = None
    operator: Operator | None = None
    threshold: float | None = None
    threshold_high: float | None = None
    unit: str | None = None
    interval_level: float | None = None


class ParsedQuestion(BaseModel):
    """What the LLM is asked to return (schema passed to Ollama `format=`).

    Kept separate from QuestionSpec so the LLM reports the unit the *user* wrote; conversion to
    the catalog unit is done deterministically in code, not by the LLM. Field order matters for
    a small model: it picks the series and date first and decides `supported` last.
    The parser narrows `series_id` to an enum of catalog ids at runtime.
    """

    series_id: str | None = Field(None, description="catalog id, or null if none fits")
    target_date: date | None = Field(None, description="YYYY-MM-DD")
    question_type: QuestionType | None = None
    operator: Operator | None = None
    threshold: float | None = Field(None, description="number as written by the user")
    threshold_high: float | None = Field(None, description="upper bound for 'between'")
    unit: str | None = Field(None, description="unit the user wrote, e.g. degC, degF, mm, inch")
    interval_level: float | None = Field(None, description="e.g. 0.8 for an 80% range")
    supported: bool = Field(description="false if no catalog series can settle the question")
    reason_if_unsupported: str | None = None


class ContextItem(BaseModel):
    text: str
    source: str = "pasted"
    published_at: datetime  # UTC; must be earlier than the question's creation time


class Forecast(BaseModel):
    series_id: str
    origin: datetime
    target_date: date
    quantiles: dict[float, float]
    model_name: str
    model_version: str


class AdjusterOutput(BaseModel):
    adjustment: Adjustment
    evidence_quote: str | None = Field(
        None, description="exact sentence from the context that justifies a non-none choice"
    )
    reasoning: str = Field(description="one or two sentences")


class ExplainerOutput(BaseModel):
    explanation: str = Field(description="3-5 plain-English sentences")


class Prediction(BaseModel):
    """One ledger row (append-only)."""

    prediction_id: str
    created_at: datetime
    question_text: str
    spec: QuestionSpec
    forecast: Forecast
    p_model: float
    llm_adjustment: Adjustment
    p_final: float
    explanation: str
    context_items: list[ContextItem] = Field(default_factory=list)
    llm_model: str
    llm_stated_cutoff: str | None = None  # rule 3: the LLM's self-reported training cutoff
    # Extras needed to score the live track record against simple references:
    p_climatology: float | None = None
    p_naive: float | None = None
    interval: tuple[float, float] | None = None
    origin_value: float | None = None
    source: Literal["manual", "auto", "ask", "api"] = "ask"
