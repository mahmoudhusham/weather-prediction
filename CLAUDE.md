# CLAUDE.md — Foresight: time-series model + local LLM that forecasts real-world events

Save this file as `CLAUDE.md` in the repo root. Claude Code loads it automatically every session.

## 0. Who I am and how you work with me

- I'm Mahmoud, an AI Engineering student. This is a university project I have to **present and defend**, and I also want it as an **MLOps portfolio piece**.
- **You (Claude Code) build the project.** Write the code, run it, test it and fix it yourself.
- I need to understand what you built. After every phase, add a short entry to `docs/LEARNING_LOG.md`: what you built, the 2–3 key decisions and why, and one question an examiner might ask with its answer. Keep each entry under 15 lines.
- **Start ugly, then iterate.** Get each phase working end-to-end on a small scale first, then improve it. No gold-plating.
- Before each phase, show me a short plan (5–10 bullets) and wait for my "go". At the end of each phase, stop and show me: what runs, the command to run it, and the real numbers it produced.
- **Never invent or estimate metrics.** Every number in a report, README or log must come from code you actually ran. If something fails, say so plainly.
- Ask before adding any heavy dependency (anything over ~200 MB or needing a GPU) or any paid service.
- Make small commits with clear messages, on one branch per phase (`phase-1-data`, `phase-2-baselines`, ...).
- Educational project only: no trading, no betting, no financial advice in any output.

## 1. What we are building (big picture)

A user asks a real-world forecasting question in plain English, for example:

- "Will the high temperature in Nicosia be above 20 °C on 10 December?"
- "Will EUR/USD close above 1.10 on 31 December?"
- "What will Brent crude be on 15 January? Give me an 80% range."
- "Will US 10-year Treasury yields be higher at the end of next month than today?"

The system then:

1. **The LLM parses the question** into a strict, machine-readable spec: which data series, which date, which comparison, which threshold. If no series in our catalog can settle the question, it refuses politely.
2. **The trained time-series model** produces a probabilistic forecast for that series (quantiles, not a single number).
3. **The event layer** converts the forecast distribution into a probability for the event (e.g. P(temp > 20 °C) = 0.34) and calibrates it.
4. **The LLM (optional) adjusts and explains.** It may nudge the probability within strict bounds using text context (pasted news or headlines), and it writes a short plain-English explanation. **The LLM never produces the base numbers. All numbers come from the time-series model.**
5. **Every prediction is logged** to a ledger *before* the answer is known. A resolver job later fetches the real outcome and scores the prediction. This is how we prove it makes **real predictions**, not just backtests.

Core principle: the time-series model does the math, the LLM handles language. We measure whether the LLM layer actually helps, and report it honestly even if it doesn't.

## 2. Fixed technical decisions

| Area | Decision |
|---|---|
| Language / env | Python 3.11+, `uv` for env and dependencies, `pyproject.toml`, `ruff`, `pytest` |
| OS | My Windows laptop. Code must be cross-platform (`pathlib`, no shell-only scripts). Docker Desktop for compose. |
| LLM | **Local, via Ollama** (`ollama` Python client, `http://localhost:11434`). Model name comes from `OLLAMA_MODEL` in `.env`. Default to a current small Qwen 3.x instruct model (~4–8B; check `ollama list` on my machine). Temperature 0. **Always use Ollama structured outputs**: pass a Pydantic model's JSON schema to `format=` and validate the reply with Pydantic. Retry up to 2 times on validation failure, then fail clearly. |
| Data sources (free) | **Open-Meteo** (weather, historical archive + forecast, no API key), **FRED** (macro and rates, free key in `.env` as `FRED_API_KEY`), **yfinance** (FX, indices, commodities, crypto). Everything sits behind a `DataSource` interface so sources can be swapped. |
| Storage | Parquet, long format: `series_id, ds, y` + `data/catalog.yaml` with metadata (source, frequency, unit, timezone, description, aliases). SQLite for the prediction ledger. |
| Trained model (primary) | **Global LightGBM quantile model** trained across all series in a domain. Quantile levels: 0.05, 0.1, 0.2, …, 0.9, 0.95. Features: lags, rolling mean/std, calendar (day-of-week, day-of-year sin/cos, month), and series-level scale normalization. Direct multi-horizon strategy (horizon as a feature or one model per horizon bucket, your choice; justify it in the log). |
| Calibration | Split-conformal adjustment of the quantiles (conformalized quantile regression) on a held-out calibration window, per domain. |
| Baselines (must beat or honestly report losing to) | Naive (last value), seasonal naive (weekly/yearly where relevant), climatology (historical distribution for that calendar window), and **Chronos-2** zero-shot (`chronos-forecasting`, CPU is fine) as a pretrained benchmark. |
| Tracking | **MLflow** (local `mlruns/` or the compose service). Log params, metrics, model, **and the raw prediction tables as artifacts** for every run, so every figure can be regenerated without re-running. Use the model registry with a `champion` alias per domain. |
| Serving | **FastAPI** service + a simple **Streamlit** UI. |
| Scheduling | A `foresight` CLI (Typer) with commands `ingest`, `train`, `backtest`, `ask`, `predict-batch`, `resolve`, `report`. Daily runs via Windows Task Scheduler or cron; document both. |
| Packaging / CI | `docker-compose.yml` (api, ui, mlflow; Ollama runs on the host and is reached via `host.docker.internal`). GitHub Actions: ruff + pytest on every push, with Ollama **mocked** in CI. |

## 3. Non-negotiable rules (correctness)

1. **No look-ahead.** Every feature at forecast origin *t* uses only data with timestamp ≤ *t*. Write a test that perturbs all values after *t* and asserts the forecast doesn't change.
2. **Walk-forward evaluation only** (rolling origin). Never a random split.
3. **LLM contamination guard.** The LLM may already "know" what happened on past dates. So the LLM adjuster is **only evaluated on questions whose resolution date is after the model's training cutoff**, or live. Backtests of the pure time-series pipeline are fine on any date. Record the LLM model name and its stated cutoff in every run.
4. **Point-in-time text context.** Any news or headline fed to the LLM must have a publish time earlier than the question's creation time. Store that timestamp.
5. **Ledger is append-only.** A prediction row is written before resolution and never edited. Resolution and scores go in a separate table linked by `prediction_id`.
6. **FRED revisions.** Macro series get revised. Use the value as first published where practical (ALFRED vintages) or clearly flag this as a limitation in the report.
7. Timestamps are stored in UTC. Daily weather values use the city's local calendar day, stated in the catalog.
8. Fixed random seeds everywhere. Every run must be reproducible from its MLflow run ID.

## 4. Key data contracts

```python
class QuestionSpec(BaseModel):          # produced by the LLM parser
    supported: bool
    reason_if_unsupported: str | None
    series_id: str | None               # must exist in catalog.yaml
    target_date: date | None
    question_type: Literal["threshold", "range", "direction", "interval"] | None
    operator: Literal[">", ">=", "<", "<=", "between"] | None
    threshold: float | None
    threshold_high: float | None        # for "between"
    unit: str | None
    interval_level: float | None        # for "interval", e.g. 0.8

class Forecast(BaseModel):
    series_id: str; origin: datetime; target_date: date
    quantiles: dict[float, float]; model_name: str; model_version: str

class Prediction(BaseModel):            # one ledger row
    prediction_id: str; created_at: datetime; question_text: str
    spec: QuestionSpec; forecast: Forecast
    p_model: float                      # from the time-series model + calibration
    llm_adjustment: Literal["strong_down", "down", "none", "up", "strong_up"]
    p_final: float                      # after bounded LLM adjustment
    explanation: str; context_items: list[ContextItem]; llm_model: str
```

- **Quantiles → probability:** build a monotone CDF by interpolating between quantiles (linear in the interior, conservative tail extrapolation beyond 0.05/0.95). Clip probabilities to [0.01, 0.99]. Unit-test this thoroughly.
- **Bounded LLM adjustment:** the LLM picks a category, not a number (LLMs are bad at producing calibrated numbers). Map it to a log-odds shift: `none=0`, `up/down=±0.4`, `strong=±0.8` (configurable). The LLM must also return the specific context sentence that justifies any non-`none` choice. No context → the adjustment is forced to `none`.

## 5. Series catalog (start ugly, ~30 series)

- **Weather (daily):** max temp, min temp and precipitation for Nicosia, Riyadh, Dubai, Abu Dhabi, Istanbul, London, New York, Tokyo (Open-Meteo).
- **Markets (daily close):** EUR/USD, GBP/USD, USD/JPY, USD/TRY, S&P 500, Gold, Brent, BTC-USD (yfinance).
- **Macro and rates (FRED):** US 10Y yield (daily), Fed funds effective (daily), US CPI (monthly), US unemployment rate (monthly).
- History: from 2010 or as far back as the source allows. Horizons: 1–30 days for daily series, 1–3 months for monthly series.

Expectation to verify, not assume: the trained model should clearly beat naive on **weather** (strong seasonality). On **liquid markets** it will likely tie naive (my earlier NVDA study found nothing beat a naive forecast). Report results **per domain**, and if naive wins somewhere, say so and keep the champion as whatever actually wins.

## 6. Evaluation

- **Forecast level:** MASE, pinball loss / CRPS, 80% interval coverage and width. Per domain and per horizon bucket.
- **Event level:** auto-generate historical event questions from the backtest (thresholds at the 25th/50th/75th percentile of recent history, plus "higher than today") so we have thousands of resolved questions. Metrics: **Brier score**, log loss, Brier skill score vs climatology, and a **reliability diagram**.
- **LLM parser:** a hand-labelled set of 60 questions in `eval/parser_questions.jsonl` (including 15 that should be refused, and tricky dates and units) → exact-match accuracy per field.
- **LLM adjuster ablation:** `p_model` vs `p_final` Brier on forward-only questions (see rule 3). Report even if the difference is not significant.
- **Live track record:** `foresight report` produces a page with all resolved live predictions, running Brier vs climatology and naive, and a reliability plot. This is the headline result for the presentation.

## 7. Build phases (stop and show me after each one)

**Phase 0 — Scaffold.** Repo layout, `uv` project, `.env.example`, ruff, pytest, pre-commit, Typer CLI skeleton, GitHub Actions running lint + tests, README stub. *Checkpoint:* `uv run foresight --help` works and CI is green.

**Phase 1 — Data.** `DataSource` interface + Open-Meteo, FRED and yfinance adapters, `catalog.yaml`, `foresight ingest` (incremental, idempotent), schema validation, Parquet output, and a data quality report (gaps, outliers, last update). *Checkpoint:* all catalog series ingested; I see a table of series with row counts and date ranges.

**Phase 2 — Backtest harness + baselines.** Rolling-origin backtester, naive / seasonal naive / climatology, all metrics from §6 (forecast level), and MLflow logging including prediction artifacts. *Checkpoint:* a baseline results table per domain and horizon.

**Phase 3 — Trained model.** LightGBM global quantile model, conformal calibration, Chronos-2 zero-shot benchmark, the leakage test from rule 1, and registry with a `champion` alias per domain. *Checkpoint:* comparison table (ours vs baselines vs Chronos-2) and fan charts for 3 example series.

**Phase 4 — Event layer.** Quantile→probability, auto-generated historical event questions, Brier, Brier skill score and reliability diagrams. *Checkpoint:* event-level results per domain + reliability plots.

**Phase 5 — LLM layer (Ollama).** Health check (clear error if Ollama isn't running or the model isn't pulled), question parser with structured output, refusal for unsupported questions, parser eval set + accuracy, bounded adjuster, explainer, and an optional context fetcher (pasted text first; RSS headlines behind a config flag, with publish-time filtering). Mock Ollama in tests. *Checkpoint:* `foresight ask "Will Nicosia max temp be above 20C on <date>?"` prints the spec, forecast, probability and explanation in under ~15 s on my laptop.

**Phase 6 — Real predictions.** SQLite ledger, `predict-batch` (auto-generates ~20 questions/week across domains + any questions I add in `questions/manual.yaml`), `resolve` (fetches outcomes and scores them), `report`, and Task Scheduler/cron instructions. *Checkpoint:* the first batch of live predictions is logged with timestamps.

**Phase 7 — Serving and packaging.** FastAPI (`POST /ask`, `GET /predictions`, `GET /scoreboard`, `GET /health`), Streamlit UI (ask box, fan chart, probability gauge, explanation, live scoreboard and reliability plot), docker-compose, final README with architecture diagram, how to run, results tables from real runs, and limitations. *Checkpoint:* `docker compose up` and I can ask a question from the browser.

## 8. Repo layout (suggested)

```
foresight/
  src/foresight/
    data/        sources/ (openmeteo.py, fred.py, yf.py), catalog.py, ingest.py
    models/      baselines.py, lgbm_quantile.py, chronos_bench.py, conformal.py
    eval/        backtest.py, metrics.py, events.py, reliability.py
    llm/         client.py, parser.py, adjuster.py, explainer.py, context.py, schemas.py
    ledger/      db.py, resolve.py, report.py
    api/         main.py
    ui/          app.py
    cli.py, config.py
  data/          catalog.yaml (raw/ and processed/ are git-ignored)
  eval/          parser_questions.jsonl
  questions/     manual.yaml
  tests/
  docs/          LEARNING_LOG.md, DECISIONS.md, architecture.md
  docker-compose.yml, Dockerfile, pyproject.toml, .env.example, README.md
```

## 9. Definition of done

- One command per step works from a fresh clone (documented in the README).
- Tests pass in CI, including the leakage test and the quantile→probability tests.
- MLflow shows every training and backtest run with prediction artifacts.
- The README results tables are copied from real runs, with run IDs.
- At least 2 weeks of live predictions logged, with the resolved ones scored, before the final presentation.
- `docs/LEARNING_LOG.md` lets me explain every design decision without opening the code.

Start with Phase 0: show me your plan and wait for my go.
