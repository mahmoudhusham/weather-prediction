"""LLM layer with Ollama mocked: parser post-processing, retries, adjuster bounds, health check."""

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from foresight.data.catalog import load_catalog
from foresight.llm.adjuster import adjust, quote_in_context, shift_probability
from foresight.llm.client import LLMClient, LLMError
from foresight.llm.context import parse_rss, pasted
from foresight.llm.parser import finalize, parse_question
from foresight.llm.schemas import ContextItem, ParsedQuestion, QuestionSpec

ROOT = Path(__file__).resolve().parents[1]
CAT = load_catalog(ROOT / "data" / "catalog.yaml")
TODAY = date(2026, 11, 26)
LAST = {
    s.series_id: (date(2026, 10, 1) if s.frequency == "M" else date(2026, 11, 25))
    for s in CAT.specs()
}


class FakeOllama:
    """Mimics ollama.Client: returns queued JSON replies and records calls."""

    def __init__(self, replies, models=("qwen3.5:4b",)):
        self.replies = list(replies)
        self.calls = []
        self.models = models

    def list(self):
        return {"models": [{"model": m} for m in self.models]}

    def chat(self, **kw):
        self.calls.append(kw)
        content = self.replies.pop(0)
        return {
            "message": {"content": content if isinstance(content, str) else json.dumps(content)}
        }


def client(replies, **kw):
    return LLMClient(host="http://x", model="qwen3.5:4b", client=FakeOllama(replies, **kw))


def raw(**kw) -> ParsedQuestion:
    return ParsedQuestion(**{"supported": True, **kw})


# ---------- client ----------


def test_structured_output_passes_schema_and_temperature_zero():
    c = client([{"supported": False, "reason_if_unsupported": "nope"}])
    out = c.structured("sys", "q", ParsedQuestion)
    assert out.supported is False
    call = c._client.calls[0]
    assert call["format"] == ParsedQuestion.model_json_schema()
    assert call["options"]["temperature"] == 0


def test_retries_then_fails_clearly():
    c = client(["not json", {"supported": "maybe?"}, {"supported": True, "series_id": "eurusd"}])
    assert c.structured("s", "q", ParsedQuestion).series_id == "eurusd"
    assert len(c._client.calls) == 3
    with pytest.raises(LLMError, match="3 attempts"):
        client(["bad"] * 3).structured("s", "q", ParsedQuestion)


def test_health_check_messages():
    with pytest.raises(LLMError, match="ollama pull"):
        client([], models=("other:1b",)).health_check()

    class Down:
        def list(self):
            raise ConnectionError("refused")

    with pytest.raises(LLMError, match="ollama serve"):
        LLMClient(host="http://x", model="m", client=Down()).health_check()


# ---------- parser post-processing ----------


def test_parse_question_end_to_end_with_mock():
    c = client(
        [
            {
                "supported": True,
                "series_id": "nicosia_tmax",
                "target_date": "2026-12-10",
                "question_type": "threshold",
                "operator": ">",
                "threshold": 20,
                "unit": "degC",
            }
        ]
    )
    spec, _ = parse_question("Nicosia above 20C on 10 Dec?", CAT, TODAY, LAST, c)
    assert spec == QuestionSpec(
        supported=True,
        series_id="nicosia_tmax",
        target_date=date(2026, 12, 10),
        question_type="threshold",
        operator=">",
        threshold=20,
        unit="degC",
    )
    prompt = c._client.calls[0]["messages"][0]["content"]
    assert "nicosia_tmax" in prompt and "2026-11-27=tomorrow" in prompt


def test_unit_conversion_is_done_in_code():
    s = finalize(
        raw(
            series_id="london_tmax",
            target_date=date(2026, 12, 1),
            question_type="threshold",
            operator=">",
            threshold=50,
            unit="degF",
        ),
        CAT,
        TODAY,
        LAST,
    )
    assert s.threshold == pytest.approx(10.0)
    s = finalize(
        raw(
            series_id="newyork_precip",
            target_date=date(2026, 12, 4),
            question_type="threshold",
            operator=">",
            threshold=1,
            unit="inches",
        ),
        CAT,
        TODAY,
        LAST,
    )
    assert s.threshold == pytest.approx(25.4)


@pytest.mark.parametrize(
    "kw, reason",
    [
        (dict(series_id="paris_tmax", target_date=date(2026, 12, 1)), "not a series"),
        (dict(series_id="london_tmax", target_date=date(2026, 11, 1)), "not in the future"),
        (dict(series_id="eurusd", target_date=date(2026, 12, 31)), "too far"),
        (dict(series_id="eurusd", target_date=None), "target date"),
    ],
)
def test_refusals(kw, reason):
    s = finalize(raw(question_type="threshold", operator=">", threshold=1, **kw), CAT, TODAY, LAST)
    assert not s.supported and reason in s.reason_if_unsupported


def test_monthly_target_after_latest_release_is_allowed():
    s = finalize(
        raw(
            series_id="us_cpi",
            target_date=date(2026, 11, 15),
            question_type="threshold",
            operator=">",
            threshold=330,
        ),
        CAT,
        TODAY,
        LAST,
    )
    assert s.supported and s.target_date == date(2026, 11, 1)


def test_range_is_ordered_and_interval_level_normalised():
    s = finalize(
        raw(
            series_id="gbpusd",
            target_date=date(2026, 12, 15),
            question_type="range",
            operator="between",
            threshold=1.35,
            threshold_high=1.25,
        ),
        CAT,
        TODAY,
        LAST,
    )
    assert (s.threshold, s.threshold_high) == (1.25, 1.35)
    s = finalize(
        raw(
            series_id="brent",
            target_date=date(2026, 12, 15),
            question_type="interval",
            interval_level=80,
        ),
        CAT,
        TODAY,
        LAST,
    )
    assert s.interval_level == 0.8 and s.operator is None


def test_llm_refusal_is_kept():
    s = finalize(
        ParsedQuestion(supported=False, reason_if_unsupported="Paris is not covered"),
        CAT,
        TODAY,
        LAST,
    )
    assert not s.supported and "Paris" in s.reason_if_unsupported


# ---------- adjuster ----------

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)
SPEC = QuestionSpec(
    supported=True,
    series_id="brent",
    target_date=date(2026, 12, 7),
    question_type="threshold",
    operator=">",
    threshold=70,
)


def test_shift_is_bounded_and_symmetric():
    assert shift_probability(0.5, "none") == 0.5
    up, down = shift_probability(0.5, "up"), shift_probability(0.5, "down")
    assert up == pytest.approx(1 - down)
    assert 0.59 < up < 0.61  # logit shift of 0.4
    assert shift_probability(0.99, "strong_up") == 0.99


def test_no_context_means_no_llm_call_and_none():
    c = client([])
    adj, p, _ = adjust("q", SPEC, 0.3, [], NOW, c)
    assert (adj, p) == ("none", 0.3) and c._client.calls == []


def test_future_context_is_ignored():
    future = ContextItem(
        text="OPEC announces a huge production cut today.",
        source="x",
        published_at=NOW + timedelta(hours=1),
    )
    c = client([])
    assert adjust("q", SPEC, 0.3, [future], NOW, c)[0] == "none"
    assert c._client.calls == []


def test_adjustment_requires_a_real_quote():
    item = ContextItem(
        text="OPEC agreed to cut output by two million barrels per day.",
        source="x",
        published_at=NOW - timedelta(hours=2),
    )
    good = {
        "adjustment": "up",
        "evidence_quote": "OPEC agreed to cut output by two million barrels per day.",
        "reasoning": "supply cut",
    }
    adj, p, _ = adjust("q", SPEC, 0.3, [item], NOW, client([good]))
    assert adj == "up" and p > 0.3
    fake = {
        "adjustment": "strong_up",
        "evidence_quote": "Oil demand is booming worldwide.",
        "reasoning": "made up",
    }
    adj, p, _ = adjust("q", SPEC, 0.3, [item], NOW, client([fake]))
    assert (adj, p) == ("none", 0.3)
    assert not quote_in_context("short", [item])


# ---------- context ----------


def test_pasted_context_is_before_creation_and_split():
    items = pasted("First para.\n\nSecond para.", None, NOW)
    assert len(items) == 2 and all(i.published_at < NOW for i in items)


def test_rss_parsing():
    xml = """<rss><channel>
      <item><title>Oil jumps</title><description>Brent rises</description>
        <pubDate>Wed, 25 Nov 2026 10:00:00 GMT</pubDate></item>
      <item><title>No date</title></item></channel></rss>"""
    items = parse_rss(xml, "feed")
    assert len(items) == 1 and items[0].published_at == datetime(2026, 11, 25, 10, tzinfo=UTC)


def test_parser_eval_file_is_well_formed():
    lines = (ROOT / "eval" / "parser_questions.jsonl").read_text(encoding="utf-8").splitlines()
    items = [json.loads(x) for x in lines if x.strip()]
    assert len(items) == 60
    assert sum(not i["gold"]["supported"] for i in items) == 15
    for i in items:
        if i["gold"]["supported"]:
            assert i["gold"]["series_id"] in CAT
    assert SimpleNamespace  # keep import used


def test_open_question_without_number_becomes_interval():
    s = finalize(
        raw(series_id="nicosia_tmax", target_date=date(2026, 12, 10), question_type="threshold"),
        CAT,
        TODAY,
        LAST,
        "What will the high temperature in Nicosia be on 10 December?",
    )
    assert s.supported and s.question_type == "interval" and s.interval_level == 0.8


def test_interval_questions_get_date_checks():
    s = finalize(
        raw(series_id="brent", target_date=date(2026, 11, 2), question_type="interval"),
        CAT,
        TODAY,
        LAST,
    )
    assert not s.supported and "not in the future" in s.reason_if_unsupported


def test_direction_operator_read_from_words():
    s = finalize(
        raw(series_id="sp500", target_date=date(2026, 12, 11), question_type="direction"),
        CAT,
        TODAY,
        LAST,
        "Will the S&P 500 close higher on December 11 than today?",
    )
    assert s.supported and s.operator == ">"


def test_open_question_mislabelled_as_direction_becomes_interval():
    s = finalize(
        raw(series_id="nicosia_tmax", target_date=date(2026, 12, 10), question_type="direction"),
        CAT,
        TODAY,
        LAST,
        "What will the high temperature in Nicosia be on 10 December?",
    )
    assert s.supported and s.question_type == "interval"
