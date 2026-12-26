# Foresight

Ask a real-world forecasting question in plain English ("Will the high temperature in Nicosia be
above 20 °C on 10 December?") and get a calibrated probability.

- A **trained time-series model** (global LightGBM quantile model, or a baseline where that wins)
  produces the forecast distribution.
- An **event layer** turns the distribution into a probability.
- A **local LLM** (Ollama, `qwen3.5:4b`) parses the question, may nudge the probability within
  fixed bounds using pasted context, and explains. It never produces the base numbers.
- Every live prediction is **logged before the outcome is known** and scored afterwards.

> Educational university project. No trading, betting or financial advice.

Architecture: [docs/architecture.md](docs/architecture.md). Design decisions:
[docs/DECISIONS.md](docs/DECISIONS.md). Phase-by-phase notes: [docs/LEARNING_LOG.md](docs/LEARNING_LOG.md).

## Pictures

**Ask a question, get a probability and a chart**

![Foresight answering a question about the temperature in Nicosia](docs/pictures/ask.png)

**A 30-day forecast with its likely range**

![Forecast fan chart for Nicosia daily high temperature](docs/pictures/fan_nicosia.png)

**Are the probabilities honest? Predicted chance against what really happened (weather, backtest)**

![Reliability diagram for weather questions](docs/pictures/reliability.png)

## Status

| Phase | What | Status |
|---|---|---|
| 0 | Scaffold: uv project, CLI, lint, tests, CI workflow | done (CI not yet run on GitHub) |
| 1 | Data ingestion (Open-Meteo, FRED, yfinance) | done — FRED series need `FRED_API_KEY` |
| 2 | Backtest harness + baselines | done |
| 3 | LightGBM quantile model, conformal calibration, Chronos-2 benchmark, registry | done |
| 4 | Event layer (quantiles → probabilities, Brier, reliability) | done |
| 5 | LLM layer (parser, bounded adjuster, explainer) | done — latency above target on CPU |
| 6 | Live ledger, predict-batch, resolve, report, scheduling docs | done — first batch logged 2026-11-26 |
| 7 | FastAPI + Streamlit | functional; Docker/compose drafted but not yet verified |

## Setup

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com) with
`ollama pull qwen3.5:4b`.

```bash
uv sync                          # core + dev dependencies
uv sync --group bench            # optional: Chronos-2 benchmark (CPU torch, ~0.5 GB)
cp .env.example .env             # add FRED_API_KEY (free) for the macro series
```

## GUI

```bash
uv run streamlit run src/foresight/ui/app.py      # opens http://localhost:8501
```

One page: type a question, get the probability, a one-line explanation and a forecast chart.
Start the Ollama app first (the local LLM reads the question; ~30-90 s per question on CPU).

## One command per step

```bash
uv run foresight ingest                     # download/update all series (idempotent)
uv run foresight quality                    # data quality report
uv run foresight backtest --models naive,snaive,climatology,lgbm   # add chronos2 with the bench group
uv run foresight train                      # fit production models, set champion per group
uv run foresight events                     # historical event questions: Brier, BSS, reliability
uv run foresight parser-eval                # LLM parser accuracy on eval/parser_questions.jsonl
uv run foresight ask "Will the high temperature in Nicosia be above 20 °C on 10 December?"
uv run foresight predict-batch              # this week's auto questions + questions/manual.yaml
uv run foresight resolve                    # score predictions whose outcome is now known
uv run foresight report                     # reports/track_record.html
uv run foresight daily                      # ingest -> resolve -> predict-batch -> report
uv run uvicorn foresight.api.main:app       # API on :8000 (/docs)
uv run streamlit run src/foresight/ui/app.py
```

Daily scheduling (Task Scheduler / cron): [docs/scheduling.md](docs/scheduling.md).
MLflow UI: `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Results (from real runs)

Data: 32 of 36 catalog series ingested, 2010-01-01 → 2026-11-25 (the 4 FRED series need an API
key, so the macro domain has no results yet). Test period: forecast origins 2024-01-01 →
2026-11-25, every 3 days, horizons 1–30 days. Errors are scaled by each series' mean absolute
1-day change; CRPS_s lower is better.

### Forecast level — weather (24 series, MLflow run `768a6fd5e2384322a70880909c5531c4`)

| model | MASE | CRPS_s | 80% coverage | n |
|---|---|---|---|---|
| **LightGBM + CQR (champion)** | 1.305 | 0.996 | 81.7% | 75,648 |
| climatology | 1.387 | 1.043 | 79.9% | 75,648 |
| seasonal naive | 1.890 | 1.461 | 80.3% | 75,648 |
| naive | 1.919 | 1.498 | 80.3% | 75,648 |
| Chronos-2 zero-shot (every 3rd origin) | 1.250 | 0.946 | 82.3% | 25,296 |
| LightGBM on the same Chronos rows | 1.253 | 0.949 | 82.2% | 25,296 |

### Forecast level — markets (8 series, MLflow run `6946cf17eafa4dda995875a3dfb4c17a`)

| model | MASE | CRPS_s | 80% coverage | n |
|---|---|---|---|---|
| **naive (champion)** | 5.188 | 3.797 | 83.3% | 18,616 |
| LightGBM + CQR | 5.455 | 3.944 | 78.9% | 18,616 |
| climatology (trailing year) | 35.709 | 23.679 | 46.5% | 18,616 |
| Chronos-2 zero-shot (every 3rd origin) | 5.185 | 3.690 | 80.5% | 6,244 |
| naive on the same Chronos rows | 5.056 | 3.725 | 84.0% | 6,244 |

As expected, the trained model beats naive on weather and does **not** beat naive on liquid
markets, so naive is the markets champion. Chronos-2 is reported as a benchmark only.

### Event level (auto-generated historical questions)

Questions: "above the 25th/50th/75th percentile of the last year" and "higher than today".
BSS = 1 − Brier / Brier(climatology), higher is better.

| domain | model | Brier | BSS vs climatology | questions | run |
|---|---|---|---|---|---|
| weather | LightGBM | 0.1194 | +0.036 | 302,592 | `f934e30bb1794d389ddb4b57313bbda4` |
| weather | climatology | 0.1239 | 0 | 302,592 | same |
| weather | naive | 0.1578 | −0.274 | 302,592 | same |
| weather | Chronos-2 | 0.1193 | +0.035 | 101,184 | same |
| markets | naive | 0.0960 | +0.679 | 74,464 | `3bc3001ed5c247c69ab829d4bdd5efa9` |
| markets | LightGBM | 0.0991 | +0.669 | 74,464 | same |

Reliability diagrams: `reports/figures/reliability_*.png` (also logged to MLflow).

### LLM parser and live track record

See `reports/parser_eval.csv` / MLflow experiment `foresight-parser-eval`, and
`reports/track_record.html`. The live ledger started on 2026-11-26 with 20 auto-generated
predictions (targets 2026-11-27 → 2026-12-03); no outcome had resolved when this was written.

## Limitations

- **CPU-only LLM latency.** On this laptop (no GPU) `qwen3.5:4b` takes ~20–40 s per call, so
  `ask` is well above the ~15 s target. All numbers still come from the time-series model.
- **FRED revisions:** monthly CPI/unemployment use ALFRED first releases; daily rates use
  current values (rarely revised). Macro results are pending a FRED key.
- **Precipitation** is hard: thresholds near 0 mm depend on the 0.1 mm trace convention.
- **LLM adjuster** can only be evaluated on live, forward-only questions (contamination guard),
  so its effect needs weeks of predictions before it can be measured.
- Docker/compose files exist but have not been verified yet.

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest            # Ollama is mocked; no network needed
```
