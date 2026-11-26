"""`foresight events`: score auto-generated historical event questions from a backtest run.

Reads the prediction table logged by a backtest run (no re-forecasting), generates questions,
converts every model's quantiles into probabilities and reports Brier / log loss / BSS vs
climatology per domain, plus reliability diagrams. Everything is logged to MLflow.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from foresight.data import store
from foresight.data.catalog import load_catalog
from foresight.eval.events import event_summary, generate_questions, score_questions
from foresight.eval.runner import to_md
from foresight.models.common import to_units

EXPERIMENT = "foresight-events"
FIG_DIR = Path("reports/figures")


def _history(series_ids) -> dict:
    cat = load_catalog()
    out = {}
    for sid in series_ids:
        df = store.load_series(sid)
        out[sid] = (to_units(df["ds"], cat[sid].frequency), df["y"].to_numpy(float))
    return out


def _fmt(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ("brier", "log_loss", "brier_ref", "BSS", "base_rate"):
        if c in out:
            pattern = "{:+.3f}" if c == "BSS" else "{:.4f}"
            out[c] = out[c].map(pattern.format)
    return out


def run_events(run_id: str | None, echo=print, print_table=None) -> str:
    from foresight import tracking
    from foresight.models.train import latest_backtest_predictions
    from foresight.viz import reliability_diagram

    mf = tracking.mlflow()
    if run_id:
        path = mf.artifacts.download_artifacts(
            run_id=run_id, artifact_path="tables/predictions.parquet"
        )
        preds = pd.read_parquet(path)
    else:
        found = latest_backtest_predictions(require_model="lgbm")
        if found is None:
            raise SystemExit("No backtest run with lgbm. Run `foresight backtest` first.")
        run_id, preds = found
    echo(f"Using backtest run {run_id}: {len(preds)} prediction rows.")
    questions = generate_questions(preds, _history(preds["series_id"].unique()))
    scored = score_questions(preds, questions)
    echo(f"{len(questions)} resolved historical questions, {len(scored)} model-question pairs.")

    overall = event_summary(scored, ["domain", "model"])
    by_kind = event_summary(scored, ["domain", "model", "kind"])
    by_bucket = event_summary(scored, ["domain", "model", "bucket"])

    with tracking.start_run(EXPERIMENT, "events") as run:
        mf.log_params(
            {
                "backtest_run_id": run_id,
                "n_questions": len(questions),
                "kinds": "above_p25,above_p50,above_p75,higher_than_today",
                "reference": "climatology",
                "prob_clip": "0.01-0.99",
                "tail_inflate": 1.5,
            }
        )
        tracking.log_table(scored, "event_predictions")
        for name, t in [("overall", overall), ("by_kind", by_kind), ("by_bucket", by_bucket)]:
            tracking.log_table(t, f"events_{name}")
        tracking.log_metrics_table(overall, ["domain", "model"], ["brier", "log_loss", "BSS"])
        figs = []
        for domain, g in scored.groupby("domain"):
            show = g[g["model"].isin(["lgbm", "naive", "climatology", "chronos2"])]
            figs.append(
                reliability_diagram(
                    show, f"Reliability - {domain}", FIG_DIR / f"reliability_{domain}.png"
                )
            )
        for f in figs:
            mf.log_artifact(str(f), "figures")
        events_run = run.info.run_id

    if print_table:
        print_table(_fmt(overall), "Event-level scores (BSS vs climatology)")
        print_table(
            _fmt(by_kind[by_kind["model"].isin(["lgbm", "naive", "climatology"])]),
            "By question type",
        )
    out = Path("reports/events.md")
    out.write_text(
        f"# Event-level results\n\nEvents run `{events_run}` from backtest run `{run_id}`.  \n"
        f"{len(questions)} auto-generated questions resolved against real data. "
        "BSS = 1 - Brier / Brier(climatology) on identical questions (higher is better).\n\n"
        "## Overall\n\n"
        + to_md(_fmt(overall))
        + "\n\n## By question type\n\n"
        + to_md(_fmt(by_kind))
        + "\n\n## By horizon bucket\n\n"
        + to_md(_fmt(by_bucket))
        + "\n",
        encoding="utf-8",
    )
    echo(f"MLflow run {events_run}; saved {out} and reliability plots in {FIG_DIR}")
    return events_run
