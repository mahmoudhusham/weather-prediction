# Architecture

```mermaid
flowchart LR
    subgraph Data["Data (Phase 1)"]
        OM[Open-Meteo] --> ING
        FRED[FRED / ALFRED] --> ING
        YF[yfinance] --> ING
        ING[foresight ingest<br/>incremental + validated] --> PQ[(Parquet<br/>data/raw)]
    end

    subgraph Models["Models (Phases 2-3)"]
        PQ --> BT[Rolling-origin backtest]
        BT --> BASE[naive / seasonal naive / climatology]
        BT --> LGBM[Global LightGBM quantile<br/>+ conformal calibration]
        BT --> CHR[Chronos-2 zero-shot<br/>benchmark only]
        BT --> MLF[(MLflow<br/>runs, metrics, prediction tables)]
        LGBM --> REG[Registry: champion alias per group]
        BASE --> REG
        REG --> BUNDLE[(data/champions<br/>serving bundle)]
    end

    subgraph Answer["Answering a question (Phases 4-5)"]
        Q[Question] --> PARSE[LLM parser<br/>Ollama, JSON schema]
        PARSE --> SPEC[QuestionSpec<br/>validated in code]
        SPEC --> FC[Champion forecast<br/>11 quantiles]
        BUNDLE --> FC
        FC --> EV[Event layer<br/>quantiles -> CDF -> P]
        EV --> ADJ[Bounded LLM adjuster<br/>category -> +-0.4/0.8 log-odds]
        CTX[Context text<br/>published before question] --> ADJ
        ADJ --> EXP[LLM explainer]
    end

    subgraph Live["Live track record (Phase 6)"]
        EXP --> LED[(SQLite ledger<br/>append-only)]
        LED --> RES[resolve<br/>real outcome + Brier]
        PQ --> RES
        RES --> REP[report<br/>scoreboard + reliability]
    end

    subgraph Serve["Serving (Phase 7)"]
        API[FastAPI] --> Answer
        UI[Streamlit] --> API
    end
```

## Who does what

| Component | Produces numbers? | Notes |
|---|---|---|
| Time-series model (champion) | Yes: all quantiles | LightGBM or a baseline, whichever won the backtest |
| Event layer | Yes: probabilities | Deterministic function of the quantiles |
| LLM parser | No | Fills a JSON schema; code validates series, dates, units, horizon |
| LLM adjuster | No (picks a category) | Fixed log-odds shift, needs a verbatim quote from context |
| LLM explainer | No | Only rephrases numbers it is given; template fallback |

## Key modules

- `models/common.py`: time units and `asof()` lookups — the only way any model reads history.
- `models/features.py`: lag / rolling / climatology features, scaled by local volatility.
- `models/lgbm_quantile.py`: global model, one LightGBM per quantile, horizon as a feature.
- `models/conformal.py`: conformalized quantile regression per group and horizon bucket.
- `eval/backtest.py`, `eval/runner.py`: walk-forward evaluation, MLflow logging.
- `eval/events.py`: quantile → probability, Brier / log loss / skill.
- `llm/*`: Ollama client, parser, adjuster, explainer, context.
- `ledger/*`: append-only SQLite, resolver, weekly batch, report.
