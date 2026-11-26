"""FastAPI endpoints with the pipeline and ledger isolated (no Ollama, no real data)."""

from datetime import UTC, date, datetime

import pytest
from fastapi.testclient import TestClient

from foresight.api import main
from foresight.llm.schemas import Forecast, Prediction, QuestionSpec
from foresight.pipeline import Answer

SPEC = QuestionSpec(
    supported=True,
    series_id="nicosia_tmax",
    target_date=date(2026, 12, 10),
    question_type="threshold",
    operator=">",
    threshold=20.0,
    unit="degC",
)


def _prediction() -> Prediction:
    return Prediction(
        prediction_id="abc",
        created_at=datetime(2026, 11, 26, tzinfo=UTC),
        question_text="q",
        spec=SPEC,
        forecast=Forecast(
            series_id="nicosia_tmax",
            origin=datetime(2026, 11, 25, tzinfo=UTC),
            target_date=date(2026, 12, 10),
            quantiles={0.5: 21.0},
            model_name="lgbm",
            model_version="3",
        ),
        p_model=0.6,
        llm_adjustment="none",
        p_final=0.6,
        explanation="because",
        llm_model="test",
        p_climatology=0.5,
        p_naive=0.55,
        origin_value=19.0,
        source="api",
    )


@pytest.fixture
def client(tmp_path, monkeypatch):
    from foresight.config import get_settings

    get_settings.cache_clear()
    monkeypatch.setenv("FORESIGHT_DATA_DIR", str(tmp_path))
    yield TestClient(main.app)
    get_settings.cache_clear()


def test_ask_logs_prediction_and_scoreboard_counts_it(client, monkeypatch):
    monkeypatch.setattr(
        main,
        "run_ask",
        lambda *a, **k: Answer(spec=SPEC, prediction=_prediction(), timings={"parse_s": 0.1}),
    )
    r = client.post("/ask", json={"question": "Will Nicosia be above 20C on 10 Dec?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["logged"] is True and body["prediction"]["p_final"] == 0.6
    rows = client.get("/predictions").json()
    assert len(rows) == 1 and rows[0]["prediction_id"] == "abc"
    sb = client.get("/scoreboard").json()
    assert sb["n_predictions"] == 1 and sb["n_pending"] == 1


def test_ask_refusal_is_not_logged(client, monkeypatch):
    refused = QuestionSpec(supported=False, reason_if_unsupported="Paris is not covered")
    monkeypatch.setattr(
        main, "run_ask", lambda *a, **k: Answer(spec=refused, refusal="Paris is not covered")
    )
    body = client.post("/ask", json={"question": "Will it rain in Paris?"}).json()
    assert body["prediction"] is None and body["logged"] is False
    assert client.get("/predictions").json() == []


def test_ollama_down_gives_503(client, monkeypatch):
    from foresight.llm.client import LLMError

    def boom(*a, **k):
        raise LLMError("Cannot reach Ollama")

    monkeypatch.setattr(main, "run_ask", boom)
    r = client.post("/ask", json={"question": "Will Nicosia be above 20C on 10 Dec?"})
    assert r.status_code == 503 and "Ollama" in r.json()["detail"]


def test_health_reports_degraded_without_ollama(client, monkeypatch):
    class Down:
        model = "m"

        def health_check(self):
            raise RuntimeError("down")

    def no_champion(group):
        raise LookupError(group)

    monkeypatch.setattr(main, "LLMClient", Down)
    monkeypatch.setattr(main, "load_champion", no_champion)
    h = client.get("/health").json()
    assert h["champions"]["weather"] is None
    assert h["status"] == "degraded" and h["ollama"]["ok"] is False
