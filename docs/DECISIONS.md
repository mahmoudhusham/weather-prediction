# Design decisions

Short records of decisions and their reasons. Newest last.

1. **Time-series model does the math, LLM handles language.** All probabilities come from the
   forecast distribution; the LLM may only parse, nudge within fixed log-odds bounds, and explain.
2. **Local LLM via Ollama** (`qwen3.5:4b` by default): free, private, and runs on a laptop.
3. **`src/` layout + `uv` lockfile** for reproducible installs across laptop, Docker and CI.
