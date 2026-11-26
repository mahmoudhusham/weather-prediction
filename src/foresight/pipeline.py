"""End-to-end answer: question -> spec -> forecast -> probability -> (adjust) -> explanation.

The time-series model produces every number. The LLM parses, optionally nudges within fixed
bounds, and phrases the explanation.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

import numpy as np

from foresight.data import store
from foresight.data.catalog import Catalog, load_catalog
from foresight.eval.events import central_interval, event_probability
from foresight.llm.adjuster import adjust
from foresight.llm.client import LLMClient
from foresight.llm.explainer import explain
from foresight.llm.parser import parse_question
from foresight.llm.schemas import ContextItem, Forecast, Prediction, QuestionSpec
from foresight.models.baselines import predict_baseline
from foresight.models.common import QUANTILES, SeriesData, date_to_unit, from_units, model_group
from foresight.models.registry import load_champion


@dataclass
class Answer:
    spec: QuestionSpec
    prediction: Prediction | None = None
    refusal: str | None = None
    timings: dict[str, float] = field(default_factory=dict)


def last_obs_dates(catalog: Catalog) -> dict[str, date]:
    meta = store.read_meta()
    out = {}
    for sid in catalog.ids():
        if sid in meta and "last" in meta[sid]:
            out[sid] = date.fromisoformat(meta[sid]["last"])
    return out


def event_text(spec: QuestionSpec, origin_value: float | None) -> str:
    u = spec.unit or ""
    if spec.question_type == "interval":
        return f"{int(spec.interval_level * 100)}% interval"
    if spec.question_type == "direction":
        word = "higher" if spec.operator == ">" else "lower"
        return f"{word} than the latest value ({origin_value:g} {u})"
    if spec.operator == "between":
        return f"between {spec.threshold:g} and {spec.threshold_high:g} {u}"
    return f"{spec.operator} {spec.threshold:g} {u}"


def probability_for(spec: QuestionSpec, q: np.ndarray, origin_value: float) -> float:
    if spec.question_type == "interval":
        return float(spec.interval_level)
    thr = origin_value if spec.question_type == "direction" else spec.threshold
    return float(event_probability(q, spec.operator, thr, spec.threshold_high)[0])


def forecast_for(spec: QuestionSpec, catalog: Catalog):
    """Champion forecast for the spec's series and date, from the latest observation."""
    sspec = catalog[spec.series_id]
    sd = SeriesData.from_frame(sspec, store.load_series(spec.series_id))
    origin_u = sd.last_unit()
    h = date_to_unit(spec.target_date, sspec.frequency) - origin_u
    forecaster, version = load_champion(model_group(sspec))
    q = forecaster.predict(sd, np.array([origin_u]), np.array([h]))[0]
    fc = Forecast(
        series_id=spec.series_id,
        origin=from_units([origin_u], sspec.frequency)[0].to_pydatetime().replace(tzinfo=UTC),
        target_date=spec.target_date,
        quantiles={tau: float(v) for tau, v in zip(QUANTILES, q, strict=True)},
        model_name=getattr(forecaster, "name", "model"),
        model_version=version,
    )
    refs = {}
    for name in ("climatology", "naive"):
        refs[name] = predict_baseline(name, sd, np.array([origin_u]), np.array([h]))[0]
    return fc, q, float(sd.y[-1]), refs, sd


def answer_spec(
    question: str,
    spec: QuestionSpec,
    catalog: Catalog,
    created_at: datetime,
    context: list[ContextItem],
    client: LLMClient | None,
    llm_model: str,
    source: str = "ask",
    explain_with_llm: bool = True,
    timings: dict | None = None,
) -> Prediction:
    timings = timings if timings is not None else {}
    t = time.perf_counter()
    fc, q, origin_value, refs, sd = forecast_for(spec, catalog)
    p_model = probability_for(spec, q, origin_value)
    p_clim = probability_for(spec, refs["climatology"], origin_value)
    p_naive = probability_for(spec, refs["naive"], origin_value)
    timings["forecast_s"] = time.perf_counter() - t
    t = time.perf_counter()
    adj, p_final, _ = adjust(question, spec, p_model, context, created_at, client)
    timings["adjust_s"] = time.perf_counter() - t
    lo80, hi80 = central_interval(q, 0.8)
    interval = None
    if spec.question_type == "interval":
        interval = central_interval(q, spec.interval_level)
    sspec = catalog[spec.series_id]
    unit = sspec.unit
    facts = {
        "question": question,
        "series": sspec.description,
        "latest_value": f"{origin_value:g} {unit}",
        "latest_date": str(sd_last_date(sd)),
        "target_date": str(spec.target_date),
        "median": f"{q[5]:.4g} {unit}",
        "range_80": f"{lo80:.4g} to {hi80:.4g} {unit}",
        "event": event_text(spec, origin_value),
        "probability": None if interval else f"{p_final:.0%}",
        "requested_interval": f"{interval[0]:.4g} to {interval[1]:.4g} {unit}"
        if interval
        else None,
        "adjustment": adj,
        "model": f"{fc.model_name} v{fc.model_version}",
    }
    t = time.perf_counter()
    text = explain(facts, client if explain_with_llm else None, sspec.domain)
    timings["explain_s"] = time.perf_counter() - t
    return Prediction(
        prediction_id=str(uuid.uuid4()),
        created_at=created_at,
        question_text=question,
        spec=spec,
        forecast=fc,
        p_model=p_model,
        llm_adjustment=adj,
        p_final=p_final,
        explanation=text,
        context_items=[c for c in context if c.published_at < created_at],
        llm_model=llm_model if client is not None else "none",
        llm_stated_cutoff=client.stated_cutoff() if client is not None else None,
        p_climatology=p_clim,
        p_naive=p_naive,
        interval=interval,
        origin_value=origin_value,
        source=source,
    )


def sd_last_date(sd: SeriesData) -> date:
    return from_units([sd.last_unit()], sd.freq)[0].date()


def ask(
    question: str,
    context: list[ContextItem] | None = None,
    client: LLMClient | None = None,
    created_at: datetime | None = None,
    source: str = "ask",
    explain_with_llm: bool = True,
) -> Answer:
    created_at = created_at or datetime.now(tz=UTC)
    catalog = load_catalog()
    client = client or LLMClient()
    timings: dict[str, float] = {}
    t = time.perf_counter()
    client.health_check()
    spec, _raw = parse_question(
        question, catalog, created_at.date(), last_obs_dates(catalog), client
    )
    timings["parse_s"] = time.perf_counter() - t
    if not spec.supported:
        return Answer(spec=spec, refusal=spec.reason_if_unsupported, timings=timings)
    pred = answer_spec(
        question,
        spec,
        catalog,
        created_at,
        context or [],
        client,
        client.model,
        source=source,
        explain_with_llm=explain_with_llm,
        timings=timings,
    )
    return Answer(spec=spec, prediction=pred, timings=timings)
