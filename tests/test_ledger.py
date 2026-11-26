"""Ledger: append-only enforcement, resolution and scoring."""

import sqlite3
from datetime import UTC, date, datetime

import pandas as pd
import pytest

from foresight.data import store
from foresight.ledger import db
from foresight.ledger.batch import _round_sig, week_tag
from foresight.ledger.resolve import outcome_of, resolve_all, scoreboard
from foresight.llm.schemas import Forecast, Prediction, QuestionSpec

NOW = datetime(2026, 11, 26, 12, tzinfo=UTC)


def make_pred(
    pid="p1", target=date(2026, 11, 28), op=">", thr=20.0, p=0.7, qtype="threshold", interval=None
):
    spec = QuestionSpec(
        supported=True,
        series_id="s",
        target_date=target,
        question_type=qtype,
        operator=op,
        threshold=thr,
        unit="degC",
        interval_level=0.8 if qtype == "interval" else None,
    )
    fc = Forecast(
        series_id="s",
        origin=datetime(2026, 11, 25, tzinfo=UTC),
        target_date=target,
        quantiles={0.5: 21.0},
        model_name="lgbm",
        model_version="1",
    )
    return Prediction(
        prediction_id=pid,
        created_at=NOW,
        question_text=f"q {pid}",
        spec=spec,
        forecast=fc,
        p_model=p,
        llm_adjustment="none",
        p_final=p,
        explanation="x",
        llm_model="none",
        p_climatology=0.5,
        p_naive=0.6,
        origin_value=19.0,
        interval=interval,
        source="auto",
    )


@pytest.fixture
def con(tmp_path):
    c = db.connect(tmp_path / "ledger.sqlite")
    yield c
    c.close()


def test_predictions_are_append_only(con):
    db.insert_prediction(con, make_pred())
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        con.execute("UPDATE predictions SET p_final = 0.1")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        con.execute("DELETE FROM predictions")
    with pytest.raises(sqlite3.IntegrityError):
        db.insert_prediction(con, make_pred())  # same id twice
    assert db.load_prediction(con, "p1").p_final == 0.7


def test_outcome_rules():
    row = pd.Series(
        dict(
            question_type="threshold",
            operator=">",
            threshold=20.0,
            threshold_high=None,
            origin_value=19.0,
            interval_lo=None,
            interval_hi=None,
        )
    )
    assert outcome_of(row, 20.5) == 1 and outcome_of(row, 20.0) == 0
    assert outcome_of(row.copy().replace({">": ">="}), 20.0) == 1
    d = row.copy()
    d["question_type"], d["operator"] = "direction", "<"
    assert outcome_of(d, 18.0) == 1
    iv = row.copy()
    iv["question_type"], iv["interval_lo"], iv["interval_hi"] = "interval", 18.0, 22.0
    assert outcome_of(iv, 22.0) == 1 and outcome_of(iv, 22.1) == 0


def test_resolve_scores_once_and_keeps_pending(con, tmp_path):
    db.insert_prediction(con, make_pred("hit", target=date(2026, 11, 28)))
    db.insert_prediction(con, make_pred("future", target=date(2026, 12, 20)))
    db.insert_prediction(con, make_pred("holiday", target=date(2026, 11, 27)))
    df = pd.DataFrame(
        {
            "series_id": pd.Series(["s", "s"], dtype="string"),
            "ds": pd.to_datetime(["2026-11-26", "2026-11-28"]),
            "y": [18.0, 21.5],
        }
    )
    store.write_series(df, "s", tmp_path)
    counts = resolve_all(con, NOW, data_dir=tmp_path)
    assert counts == {"resolved": 1, "void": 1, "pending": 1}
    assert resolve_all(con, NOW, data_dir=tmp_path) == {"resolved": 0, "void": 0, "pending": 1}
    out = db.predictions_df(con).set_index("prediction_id")
    assert out.loc["hit", "outcome"] == 1
    assert out.loc["hit", "brier_final"] == pytest.approx(0.09)
    assert out.loc["hit", "brier_climatology"] == pytest.approx(0.25)
    sb = scoreboard(out.reset_index())
    assert sb["n_resolved"] == 1 and sb["n_pending"] == 1 and sb["n_void"] == 1
    assert sb["bss_vs_climatology"] == pytest.approx(1 - 0.09 / 0.25)
    with pytest.raises(sqlite3.DatabaseError):
        con.execute("DELETE FROM resolutions")


def test_week_tag_and_rounding():
    assert week_tag(date(2026, 11, 26)) == "auto-2026-W48"
    assert _round_sig(1.08765) == 1.09 and _round_sig(6523.4) == 6520 and _round_sig(0) == 0
