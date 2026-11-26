# Learning log

One entry per phase: what was built, key decisions, and one likely examiner question.

## Phase 0 — Scaffold (2026-11-26)

**Built:** a `uv` project with a `src/` layout, a Typer CLI (`foresight`) with stub commands for
every later phase, settings loaded from `.env` via pydantic-settings, ruff + pytest + pre-commit,
and a GitHub Actions workflow that lints and tests on every push.

**Decisions:**
- *`src/` layout:* tests run against the installed package, not loose files, so import mistakes
  show up locally instead of only in Docker or CI.
- *Typed settings with `SecretStr`:* one place for all config; the FRED key can't leak into logs.
- *Light dependencies only:* heavy packages (LightGBM, MLflow, torch for Chronos) arrive with the
  phase that needs them, so CI stays fast and every dependency has a reason.

**Examiner Q:** Why `uv` and a lockfile instead of `pip install -r requirements.txt`?
**A:** `uv.lock` pins every transitive dependency, and CI runs `uv sync --locked`, so CI, Docker and
my laptop install identical versions. That is part of making runs reproducible.

## Phase 1 — Data (2026-11-26)

**Built:** a `DataSource` interface with Open-Meteo, FRED/ALFRED and yfinance adapters, a
36-series `catalog.yaml`, `foresight ingest` (incremental + idempotent, one Parquet file per series)
with schema validation, and a data quality report (`foresight quality`, `reports/data_quality.md`).
First run: 32/36 series ingested (2010-01-01 → 2026-11-25); the 4 FRED series need `FRED_API_KEY`.

**Decisions:**
- *Never store a partial day:* the weather archive and Yahoo both serve today's still-changing value,
  so each adapter stops at the last *complete* local day. Otherwise the model trains on half-days.
- *Overlap re-fetch (7 days; 10 for weather):* each run re-downloads a short window and upserts, so
  preliminary weather values get replaced by final reanalysis. Re-running changes nothing (tested).
- *First-release macro data (ALFRED `output_type=4`):* the model only sees CPI/unemployment as they
  were first published, not revised values that were unknown at the time.

**Examiner Q:** Precipitation shows 700–1900 "outliers". Is the data broken?
**A:** No. The check flags day-to-day changes > 6 robust SDs. Rain is mostly 0 with sudden spikes,
so every rainy day looks extreme. It's a flag for inspection, not a filter; values are bounds-checked.

## Phase 2 — Backtest harness + baselines (2026-11-26)

**Built:** a rolling-origin backtester (`foresight backtest`), three probabilistic baselines
(naive, seasonal naive, climatology), forecast metrics (MASE, CRPS, 80% coverage and width) per
domain × horizon bucket, and MLflow logging of params, metrics and the full prediction tables.
First run (MLflow `fe4df92f…`, 94,264 tasks from 2024-01-01): weather climatology MASE 1.39 vs
naive 1.92; markets naive MASE 5.19 vs climatology 35.7.

**Decisions:**
- *Time as integer units + `asof` lookups:* every model reads history only through "last value at
  or before t". Baselines are tested by scrambling all data after t and checking nothing changes.
- *Baselines are probabilistic too:* naive = last value + empirical quantiles of past h-step changes
  (trailing 3 years), so CRPS and coverage compare like with like.
- *Errors scaled by the series' 1-step change (MASE scale):* makes °C, mm and dollars averageable.

**Examiner Q:** Why is weather naive MASE above 1 even at 1–3 days?
**A:** MASE's scale is the average *1-day* change; the bucket also holds 2- and 3-day horizons, where
errors are larger. Climatology wins because temperature reverts to the seasonal norm quickly.

## Phase 3 — Trained model (2026-11-26)

**Built:** a global LightGBM quantile model (11 quantiles, horizon as a feature) per group, CQR
conformal calibration, a Chronos-2 zero-shot benchmark, the look-ahead test, and an MLflow
registry with a `champion` alias per group. Test origins 2024-01-01 → 2026-11-25, scaled CRPS:
weather LightGBM 0.996 vs climatology 1.043 vs naive 1.498 (run `768a6fd5…`); markets naive 3.797
beats LightGBM 3.944 (run `6946cf17…`). Champions: weather = LightGBM, markets = naive.

**Decisions:**
- *Horizon as a feature (direct strategy):* one fit per quantile serves 1–30 days, and horizons
  share data. Recursive forecasting would compound errors through the quantiles.
- *Targets = change since origin ÷ local volatility:* lets °C, mm and prices share one model.
- *Chronos-2 is a benchmark, not a champion:* it is slightly better (CRPS 0.946 vs 0.949 on the
  same rows) but needs torch at serving time; I report it rather than hide it.

**Examiner Q:** How do you know there is no look-ahead?
**A:** All history is read via `asof(t)`. `test_leakage.py` overwrites every value after t with noise
and asserts features and forecasts are bit-identical; a control test shows changes *before* t do move it.

## Phase 4 — Event layer (2026-11-26)

**Built:** quantiles → CDF → P(event) (linear inside, heavier exponential tails, point masses,
clipped to [0.01, 0.99]), 302,592 auto-generated weather and 74,464 markets historical questions,
Brier / log loss / BSS vs climatology, reliability diagrams. Weather LightGBM BSS +0.036 (run
`f934e30b…`); markets naive BSS +0.679, LightGBM +0.669 (run `3bc3001e…`).

**Decisions:**
- *Snap precipitation below 0.1 mm to 0:* the first run showed weather BSS −0.25 although CRPS was
  better. Cause: tiny 0.03 mm quantiles made P(rain > 0) ≈ 1 on dry days. The data's resolution
  is 0.1 mm, so the fix is principled; it flipped BSS to +0.036.
- *Conservative tails + clipping:* a forecast is never allowed to claim certainty.

**Examiner Q:** Why is markets BSS so high if the model doesn't beat naive?
**A:** The reference is climatology (last year's level distribution), which is a weak reference for
trending prices. The honest comparison is LightGBM vs naive, and naive wins.

## Phase 5 — LLM layer (2026-11-26)

**Built:** Ollama client (health check, JSON-schema structured output, Pydantic validation, 2
retries), question parser with code-side validation, bounded adjuster, explainer, pasted/RSS
context, and a 60-question labelled eval set. Model `qwen3.5:4b`, stated cutoff "2026-01".
Partial eval (first 23 questions, before the last two code fixes): 16 exact. Full results:
`reports/parser_eval.csv` once `foresight parser-eval` finishes.

**Decisions:**
- *Required enum fields:* with nullable `series_id` the 4B model answered `null` for valid questions;
  making it a required enum of catalog ids fixed that.
- *Code does units/dates checks:* F→C, inch→mm, "≥0 mm"→">0 mm", horizon, weekends.
- *Keyword retrieval of ≤8 catalog rows:* CPU prompt processing dominated latency (~19 s for 1,430 tokens).

**Examiner Q:** Can the LLM invent a probability?
**A:** No. It picks a category; code maps it to ±0.4/±0.8 log-odds, only if it quotes the context verbatim.

## Phase 6 — Live predictions (2026-11-26)

**Built:** append-only SQLite ledger (triggers block UPDATE/DELETE), weekly auto batch (seeded by
ISO week, written once), manual questions, resolver, HTML report, `foresight daily`, scheduling docs.
First live batch: 20 predictions logged 2026-11-26 15:25 UTC, targets 2026-11-27 → 2026-12-03.

**Examiner Q:** How do you prove predictions weren't edited after the fact?
**A:** SQLite triggers abort any UPDATE/DELETE on `predictions`; outcomes go in a separate table.

## Phase 7 — Serving (2026-11-26, functional part)

**Built:** FastAPI (`/ask`, `/predictions`, `/scoreboard`, `/health`, `/forecast/{id}`) and a
Streamlit UI. Smoke-tested `/health`, `/scoreboard`, `/forecast` against a live server.
Docker/compose files are drafted but not yet verified (deferred on request).

## Update — open questions + "most likely outcome" (2026-11-26)

**Built:** the GUI shows the model's most likely outcome (Yes/No with its probability, and the
median value with an 80% range). Open questions ("what will X be on ...?") are accepted and
answered as an 80% interval.

**Decisions:** the LLM labels open questions inconsistently (seen: "threshold" with no number,
"direction" with no operator), so code turns any question with no comparison word and no number
into an open question. Also fixed: interval questions skipped the date checks, and the
"higher/lower" word rule never matched (mangled regex).

**Accuracy caveat:** the extra question type gives the 4B model one more way to mislabel a
yes/no question. Last measured parser accuracy, before this change: 36/48 exact (75%) on the
first 48 eval questions. Not re-measured yet: run `foresight parser-eval` (Colab is fastest).
