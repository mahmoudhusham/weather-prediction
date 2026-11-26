# Design decisions

Short records of decisions and their reasons. Newest last.

1. **Time-series model does the math, LLM handles language.** All probabilities come from the
   forecast distribution; the LLM may only parse, nudge within fixed log-odds bounds, and explain.
2. **Local LLM via Ollama** (`qwen3.5:4b` by default): free, private, and runs on a laptop.
3. **`src/` layout + `uv` lockfile** for reproducible installs across laptop, Docker and CI.
4. **Time as integer units + `asof()` lookups.** All history access goes through "last value at or
   before t"; the leakage test perturbs everything after t and checks forecasts are identical.
5. **One global LightGBM per model group, one model per quantile, horizon as a feature.**
   Groups: weather, markets, macro_daily, macro_monthly. Horizon-as-feature (direct strategy)
   needs one fit instead of 30 and shares information across horizons; quantile crossing is
   fixed by sorting. Targets are changes scaled by trailing-year volatility so series mix.
6. **Walk-forward with yearly refits.** For each test year: train on targets up to 1 year before
   it, calibrate (CQR) on that last year, predict the test year. Calibration targets never
   reach past the test start.
7. **Champion = lowest test CRPS among deployable models** (LightGBM + baselines), compared on
   identical rows. Chronos-2 is a benchmark only (serving it would need torch in the image).
8. **Event probabilities from quantiles** with linear interpolation, point masses for ties
   (rain = 0), heavier-than-fitted exponential tails, and clipping to [0.01, 0.99].
9. **LLM never produces numbers.** Parser output is validated and converted (F→C, inch→mm) in
   code; the adjuster picks a category mapped to a fixed log-odds shift and must quote the
   context verbatim; the explainer has a template fallback.
10. **Append-only ledger enforced by SQLite triggers**, outcomes in a separate table.
11. **Serving bundle.** `train` exports the champion object next to setting the MLflow alias, so
    the API works in Docker even though MLflow stores Windows artifact paths.
