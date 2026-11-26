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
