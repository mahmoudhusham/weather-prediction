"""FastAPI service: POST /ask, GET /predictions, GET /scoreboard, GET /health (+ helpers)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from foresight import __version__
from foresight.data import store
from foresight.data.catalog import load_catalog
from foresight.ledger import db
from foresight.ledger.resolve import scoreboard
from foresight.llm.client import LLMClient, LLMError
from foresight.llm.context import pasted
from foresight.llm.schemas import Prediction, QuestionSpec
from foresight.models.common import QCOLS, SeriesData, from_units, model_group
from foresight.models.registry import load_champion
from foresight.pipeline import ask as run_ask

app = FastAPI(
    title="Foresight",
    version=__version__,
    description="Forecast real-world events with a time-series model + local LLM. "
    "Educational project: no trading, betting or financial advice.",
)


class AskRequest(BaseModel):
    question: str = Field(min_length=5, max_length=500)
    context: str | None = Field(None, description="Pasted news/context text (optional)")
    context_published_at: datetime | None = None
    log: bool = Field(True, description="Write the prediction to the append-only ledger")
    explain: bool = True


class AskResponse(BaseModel):
    spec: QuestionSpec
    prediction: Prediction | None = None
    refusal: str | None = None
    timings: dict[str, float]
    logged: bool = False


@app.get("/health")
def health() -> dict:
    out: dict = {"status": "ok", "version": __version__}
    try:
        c = LLMClient()
        c.health_check()
        out["ollama"] = {"ok": True, "model": c.model}
    except Exception as e:
        out["ollama"] = {"ok": False, "error": str(e)}
        out["status"] = "degraded"
    champions = {}
    for group in ("weather", "markets", "macro_daily", "macro_monthly"):
        try:
            fc, version = load_champion(group)
            champions[group] = {"model": getattr(fc, "name", "?"), "version": version}
        except Exception:
            champions[group] = None
    out["champions"] = champions
    meta = store.read_meta()
    out["data_last_dates"] = {k: v.get("last") for k, v in meta.items()}
    return out


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    created = datetime.now(tz=UTC)
    items = pasted(req.context, req.context_published_at, created) if req.context else []
    try:
        ans = run_ask(
            req.question,
            context=items,
            created_at=created,
            source="api",
            explain_with_llm=req.explain,
        )
    except LLMError as e:
        raise HTTPException(status_code=503, detail=str(e)) from None
    logged = False
    if ans.prediction is not None and req.log:
        con = db.connect()
        db.insert_prediction(con, ans.prediction)
        con.close()
        logged = True
    return AskResponse(
        spec=ans.spec,
        prediction=ans.prediction,
        refusal=ans.refusal,
        timings=ans.timings,
        logged=logged,
    )


@app.get("/predictions")
def predictions(limit: int = 200) -> list[dict]:
    con = db.connect()
    df = db.predictions_df(con).tail(limit)
    con.close()
    return df.replace({np.nan: None}).to_dict(orient="records")


@app.get("/scoreboard")
def get_scoreboard() -> dict:
    con = db.connect()
    sb = scoreboard(db.predictions_df(con))
    con.close()
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in sb.items()}


@app.get("/catalog")
def catalog() -> list[dict]:
    return [
        s.model_dump(mode="json", include={"series_id", "domain", "unit", "description", "aliases"})
        for s in load_catalog().specs()
    ]


@app.get("/forecast/{series_id}")
def forecast(series_id: str, history: int = 90) -> dict:
    """Fan-chart data: recent history + champion quantiles for every horizon."""
    cat = load_catalog()
    if series_id not in cat:
        raise HTTPException(404, f"unknown series {series_id}")
    spec = cat[series_id]
    df = store.load_series(series_id)
    if df.empty:
        raise HTTPException(404, f"no data for {series_id}")
    sd = SeriesData.from_frame(spec, df)
    fc, version = load_champion(model_group(spec))
    last = sd.last_unit()
    hs = np.arange(1, (30 if sd.freq == "D" else 3) + 1)
    q = fc.predict(sd, np.full(len(hs), last), hs)
    dates = from_units(last + hs, sd.freq)
    n = history if sd.freq == "D" else 36
    return {
        "series_id": series_id,
        "unit": spec.unit,
        "description": spec.description,
        "model": getattr(fc, "name", "?"),
        "version": version,
        "history": [
            {"ds": str(d.date()), "y": float(y)}
            for d, y in zip(from_units(sd.u[-n:], sd.freq), sd.y[-n:], strict=True)
        ],
        "forecast": [
            {"ds": str(d.date()), **{c: float(v) for c, v in zip(QCOLS, row, strict=True)}}
            for d, row in zip(dates, q, strict=True)
        ],
        "as_of": str(date.today()),
    }
