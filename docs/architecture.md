# Architecture

Filled in as phases land. Planned flow:

```
question ──▶ LLM parser ──▶ QuestionSpec ──▶ LightGBM quantile forecast ──▶ conformal calibration
                                                                                 │
answer ◀── LLM explainer ◀── bounded LLM adjustment ◀── event probability ◀─────┘
   │
   └──▶ append-only SQLite ledger ──▶ resolver (real outcome) ──▶ scores ──▶ report
```
