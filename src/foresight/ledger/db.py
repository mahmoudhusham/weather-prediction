"""SQLite prediction ledger.

- `predictions` is append-only: SQLite triggers abort any UPDATE or DELETE (rule 5).
- `resolutions` holds outcomes and scores, one row per prediction, linked by prediction_id,
  written once when the real value is known. It is append-only too.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

from foresight.llm.schemas import Prediction

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id   TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,           -- UTC ISO-8601
    source          TEXT NOT NULL,           -- auto | manual | ask | api
    batch           TEXT,                    -- e.g. auto-2026-W48
    question_text   TEXT NOT NULL,
    series_id       TEXT NOT NULL,
    target_date     TEXT NOT NULL,
    question_type   TEXT NOT NULL,
    operator        TEXT,
    threshold       REAL,
    threshold_high  REAL,
    interval_level  REAL,
    interval_lo     REAL,
    interval_hi     REAL,
    origin          TEXT NOT NULL,           -- date of the last observation used
    origin_value    REAL,
    p_model         REAL NOT NULL,
    llm_adjustment  TEXT NOT NULL,
    p_final         REAL NOT NULL,
    p_climatology   REAL,
    p_naive         REAL,
    model_name      TEXT NOT NULL,
    model_version   TEXT NOT NULL,
    llm_model       TEXT NOT NULL,
    explanation     TEXT,
    payload_json    TEXT NOT NULL            -- the full Prediction object
);
CREATE TRIGGER IF NOT EXISTS predictions_no_update BEFORE UPDATE ON predictions
BEGIN SELECT RAISE(ABORT, 'ledger is append-only: predictions cannot be updated'); END;
CREATE TRIGGER IF NOT EXISTS predictions_no_delete BEFORE DELETE ON predictions
BEGIN SELECT RAISE(ABORT, 'ledger is append-only: predictions cannot be deleted'); END;

CREATE TABLE IF NOT EXISTS resolutions (
    prediction_id   TEXT PRIMARY KEY REFERENCES predictions(prediction_id),
    resolved_at     TEXT NOT NULL,
    status          TEXT NOT NULL,           -- resolved | void (no observation on target date)
    outcome_value   REAL,
    outcome         INTEGER,                 -- 1 if the event happened (interval: inside)
    brier_final     REAL,
    brier_model     REAL,
    brier_climatology REAL,
    brier_naive     REAL
);
CREATE TRIGGER IF NOT EXISTS resolutions_no_update BEFORE UPDATE ON resolutions
BEGIN SELECT RAISE(ABORT, 'resolutions are append-only'); END;
CREATE TRIGGER IF NOT EXISTS resolutions_no_delete BEFORE DELETE ON resolutions
BEGIN SELECT RAISE(ABORT, 'resolutions are append-only'); END;
"""


def default_path() -> Path:
    from foresight.config import get_settings

    return get_settings().ledger_path


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = Path(path or default_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    return con


def insert_prediction(con: sqlite3.Connection, p: Prediction, batch: str | None = None) -> None:
    s = p.spec
    lo, hi = p.interval if p.interval else (None, None)
    con.execute(
        """INSERT INTO predictions VALUES (:prediction_id, :created_at, :source, :batch,
        :question_text, :series_id, :target_date, :question_type, :operator, :threshold,
        :threshold_high, :interval_level, :interval_lo, :interval_hi, :origin, :origin_value,
        :p_model, :llm_adjustment, :p_final, :p_climatology, :p_naive, :model_name,
        :model_version, :llm_model, :explanation, :payload_json)""",
        {
            "prediction_id": p.prediction_id,
            "created_at": p.created_at.isoformat(),
            "source": p.source,
            "batch": batch,
            "question_text": p.question_text,
            "series_id": s.series_id,
            "target_date": s.target_date.isoformat(),
            "question_type": s.question_type,
            "operator": s.operator,
            "threshold": s.threshold,
            "threshold_high": s.threshold_high,
            "interval_level": s.interval_level,
            "interval_lo": lo,
            "interval_hi": hi,
            "origin": p.forecast.origin.date().isoformat(),
            "origin_value": p.origin_value,
            "p_model": p.p_model,
            "llm_adjustment": p.llm_adjustment,
            "p_final": p.p_final,
            "p_climatology": p.p_climatology,
            "p_naive": p.p_naive,
            "model_name": p.forecast.model_name,
            "model_version": p.forecast.model_version,
            "llm_model": p.llm_model,
            "explanation": p.explanation,
            "payload_json": p.model_dump_json(),
        },
    )
    con.commit()


def insert_resolution(con: sqlite3.Connection, row: dict) -> None:
    con.execute(
        """INSERT INTO resolutions VALUES (:prediction_id, :resolved_at, :status, :outcome_value,
        :outcome, :brier_final, :brier_model, :brier_climatology, :brier_naive)""",
        row,
    )
    con.commit()


def predictions_df(con: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        """SELECT p.*, r.resolved_at, r.status, r.outcome_value, r.outcome, r.brier_final,
                  r.brier_model, r.brier_climatology, r.brier_naive
           FROM predictions p LEFT JOIN resolutions r USING (prediction_id)
           ORDER BY p.created_at""",
        con,
    ).drop(columns=["payload_json"])


def load_prediction(con: sqlite3.Connection, prediction_id: str) -> Prediction:
    row = con.execute(
        "SELECT payload_json FROM predictions WHERE prediction_id = ?", (prediction_id,)
    ).fetchone()
    if row is None:
        raise KeyError(prediction_id)
    return Prediction.model_validate(json.loads(row[0]))


def batch_exists(con: sqlite3.Connection, batch: str) -> bool:
    return (
        con.execute("SELECT 1 FROM predictions WHERE batch = ? LIMIT 1", (batch,)).fetchone()
        is not None
    )


def question_exists(con: sqlite3.Connection, text: str) -> bool:
    return (
        con.execute("SELECT 1 FROM predictions WHERE question_text = ? LIMIT 1", (text,)).fetchone()
        is not None
    )
