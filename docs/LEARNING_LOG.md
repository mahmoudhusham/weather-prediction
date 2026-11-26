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
