# Foresight

Ask a real-world forecasting question in plain English ("Will the high temperature in Nicosia be
above 20 °C on 10 December?") and get a calibrated probability.

- A **trained time-series model** (global LightGBM quantile model) produces the forecast distribution.
- An **event layer** turns that distribution into a calibrated probability.
- A **local LLM** (Ollama) only parses the question and explains the answer. It never produces the base numbers.
- Every live prediction is **logged before the outcome is known** and scored afterwards.

> Educational university project. No trading, betting or financial advice.

## Status

| Phase | What | Status |
|---|---|---|
| 0 | Scaffold: uv project, CLI skeleton, lint, tests, CI | done |
| 1 | Data ingestion (Open-Meteo, FRED, yfinance) | done |
| 2 | Backtest harness + baselines | not started |
| 3 | LightGBM quantile model, conformal calibration, Chronos-2 benchmark | not started |
| 4 | Event layer (quantiles → probabilities, Brier, reliability) | not started |
| 5 | LLM layer (parser, bounded adjuster, explainer) | not started |
| 6 | Live predictions ledger, resolver, report | not started |
| 7 | FastAPI, Streamlit, docker-compose | not started |

## Setup

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), and (from Phase 5) [Ollama](https://ollama.com).

```bash
git clone <repo-url> && cd forecasting
uv sync                      # create .venv and install dependencies
cp .env.example .env         # then fill in FRED_API_KEY
uv run foresight --help
```

## Data

```bash
uv run foresight ingest              # all series (incremental, safe to re-run)
uv run foresight ingest -d weather   # one domain
uv run foresight quality             # data quality report -> reports/data_quality.md
```

Series are defined in [data/catalog.yaml](data/catalog.yaml) and stored as Parquet in `data/raw/`.

## Development

```bash
uv run ruff check .          # lint
uv run ruff format .         # format
uv run pytest                # tests
uv run pre-commit install    # run ruff on every commit
```

## Docs

- [docs/LEARNING_LOG.md](docs/LEARNING_LOG.md): what was built in each phase and why
- [docs/DECISIONS.md](docs/DECISIONS.md): design decisions
- [docs/architecture.md](docs/architecture.md): architecture overview
