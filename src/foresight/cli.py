"""`foresight` command-line interface. Each command is filled in during its build phase."""

from pathlib import Path

import typer

from foresight import __version__

app = typer.Typer(
    name="foresight",
    help="Forecast real-world events with a time-series model and a local LLM. "
    "Educational project: no trading, betting or financial advice.",
    no_args_is_help=True,
    add_completion=False,
)


def _not_implemented(command: str, phase: int) -> None:
    typer.echo(f"`foresight {command}` is not implemented yet (Phase {phase}).")


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(f"foresight {__version__}")


def _print_table(df, title: str) -> None:
    import pandas as pd
    from rich.console import Console
    from rich.table import Table

    table = Table(title=title)
    for col in df.columns:
        table.add_column(str(col))
    for row in df.itertuples(index=False):
        table.add_row(*["-" if pd.isna(v) else str(v) for v in row])
    Console(width=200).print(table)


def _write_quality_report() -> None:
    from pathlib import Path

    from foresight.data.catalog import load_catalog
    from foresight.data.quality import quality_report, to_markdown

    report = quality_report(load_catalog())
    _print_table(report, "Data quality")
    out = Path("reports") / "data_quality.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("# Data quality report\n\n" + to_markdown(report) + "\n", encoding="utf-8")
    typer.echo(f"Saved {out}")


@app.command()
def ingest(
    series: list[str] = typer.Option(None, "--series", "-s", help="Only these series ids."),
    domain: str = typer.Option(None, "--domain", "-d", help="Only this domain."),
) -> None:
    """Download or update catalog series into Parquet (incremental, idempotent)."""
    from foresight.data.catalog import load_catalog
    from foresight.data.ingest import ingest_all

    def show(r) -> None:
        if r.ok:
            note = "updated" if r.changed else "unchanged"
            typer.echo(
                f"  ok   {r.series_id:<18} fetched {r.fetched_rows:>5}  "
                f"total {r.total_rows:>6}  {note}"
            )
        else:
            typer.echo(f"  FAIL {r.series_id:<18} {r.error}")

    results = ingest_all(load_catalog(), series_ids=series or None, domain=domain, on_result=show)
    failed = [r for r in results if not r.ok]
    typer.echo(f"\n{len(results) - len(failed)}/{len(results)} series ingested.")
    _write_quality_report()
    if failed:
        typer.echo("Failed: " + ", ".join(r.series_id for r in failed), err=True)
        raise typer.Exit(code=1)


@app.command()
def quality() -> None:
    """Print the data quality report (gaps, outliers, freshness) without fetching."""
    _write_quality_report()


FAN_SERIES = ["nicosia_tmax", "london_precip", "eurusd"]


@app.command()
def train(
    group: list[str] = typer.Option(None, "--group", "-g", help="Only these model groups."),
    fan: bool = typer.Option(True, help="Draw fan charts for example series."),
) -> None:
    """Fit the production LightGBM model per group, register it, set the champion alias."""
    from foresight.models.train import train_all

    train_all(groups=group or None, echo=typer.echo)
    if fan:
        fan_charts(FAN_SERIES)


@app.command("fan-charts")
def fan_charts(series: list[str] = typer.Argument(None, help="Series ids.")) -> None:
    """Draw fan charts from the latest data with each group's champion (and LightGBM)."""
    from pathlib import Path

    from foresight import tracking
    from foresight.data import store
    from foresight.data.catalog import load_catalog
    from foresight.models.common import SeriesData, model_group
    from foresight.models.registry import load_champion
    from foresight.viz import fan_chart

    cat = load_catalog()
    paths = []
    for sid in series or FAN_SERIES:
        spec = cat[sid]
        df = store.load_series(sid)
        if df.empty:
            typer.echo(f"  skip {sid}: no data")
            continue
        sd = SeriesData.from_frame(spec, df)
        fc, version = load_champion(model_group(spec))
        name = getattr(fc, "name", "model")
        title = f"{spec.description} - champion: {name} v{version}"
        paths.append(fan_chart(sd, fc, title, Path("reports/figures") / f"fan_{sid}.png"))
        typer.echo(f"  saved {paths[-1]}")
    if paths:
        with tracking.start_run("foresight-train", "fan-charts"):
            for p in paths:
                tracking.mlflow().log_artifact(str(p), "figures")


@app.command()
def backtest(
    models: str = typer.Option("naive,snaive,climatology", help="Comma-separated model names."),
    domain: str = typer.Option(None, "--domain", "-d", help="Only this domain."),
    test_start: str = typer.Option("2024-01-01", help="First forecast origin of the test period."),
    origin_step: int = typer.Option(3, help="Days between forecast origins (daily series)."),
    from_run: str = typer.Option(
        None, help="Re-summarise the prediction table of an existing run (no re-forecasting)."
    ),
) -> None:
    """Run a rolling-origin backtest and log metrics + prediction tables to MLflow."""
    from datetime import date

    from foresight.eval.runner import run_backtest

    run_backtest(
        models=[m.strip() for m in models.split(",") if m.strip()],
        domain=domain,
        test_start=date.fromisoformat(test_start),
        origin_step=origin_step,
        echo=typer.echo,
        print_table=_print_table,
        from_run=from_run,
    )


@app.command()
def ask(
    question: str = typer.Argument(..., help="A forecasting question in plain English."),
    context: str = typer.Option(None, "--context", "-c", help="Pasted news/context text."),
    context_file: Path = typer.Option(None, help="File with context text (paragraphs)."),
    context_time: str = typer.Option(
        None, help="Publish time of the context, ISO-8601 UTC (default: just before now)."
    ),
    log: bool = typer.Option(False, "--log", help="Also write the prediction to the ledger."),
    explain: bool = typer.Option(True, help="Let the LLM write the explanation."),
) -> None:
    """Answer one forecasting question: spec, forecast, probability and explanation."""
    import json
    from datetime import UTC, datetime

    from foresight.llm.client import LLMError
    from foresight.llm.context import pasted, rss_headlines
    from foresight.pipeline import ask as run_ask

    created = datetime.now(tz=UTC)
    text = context or (context_file.read_text(encoding="utf-8") if context_file else None)
    when = datetime.fromisoformat(context_time).astimezone(UTC) if context_time else None
    items = pasted(text, when, created) if text else []
    try:
        ans = run_ask(question, context=items, created_at=created, explain_with_llm=explain)
    except LLMError as e:
        typer.echo(f"LLM error: {e}", err=True)
        raise typer.Exit(code=2) from None
    typer.echo("Spec: " + json.dumps(ans.spec.model_dump(mode="json", exclude_none=True)))
    if ans.prediction is None:
        typer.echo(f"Refused: {ans.refusal}")
        typer.echo(f"Time: {sum(ans.timings.values()):.1f}s")
        return
    p = ans.prediction
    if not items:  # optional RSS context (off unless RSS_ENABLED=true)
        from foresight.data.catalog import load_catalog

        rss = rss_headlines(load_catalog()[p.spec.series_id], created)
        if rss:
            typer.echo(f"({len(rss)} RSS headlines found; re-run with --context to use them)")
    q = p.forecast.quantiles
    typer.echo(
        f"Forecast: {p.forecast.model_name} v{p.forecast.model_version}, origin "
        f"{p.forecast.origin.date()} (latest value {p.origin_value:g} {p.spec.unit})"
    )
    typer.echo("  quantiles: " + ", ".join(f"q{int(k * 100):02d}={v:.4g}" for k, v in q.items()))
    if p.spec.question_type == "interval":
        lo, hi = p.interval
        typer.echo(
            f"{int(p.spec.interval_level * 100)}% interval: {lo:.4g} to {hi:.4g} {p.spec.unit}"
        )
    else:
        typer.echo(
            f"P(model) = {p.p_model:.3f}  |  LLM adjustment: {p.llm_adjustment}  |  "
            f"P(final) = {p.p_final:.3f}  (climatology {p.p_climatology:.3f}, naive "
            f"{p.p_naive:.3f})"
        )
    typer.echo(f"Explanation: {p.explanation}")
    typer.echo(
        "Time: "
        + ", ".join(f"{k} {v:.1f}s" for k, v in ans.timings.items())
        + f" | total {sum(ans.timings.values()):.1f}s"
    )
    if log:
        from foresight.ledger import db

        con = db.connect()
        db.insert_prediction(con, p)
        typer.echo(f"Logged prediction {p.prediction_id}")


@app.command()
def events(
    run_id: str = typer.Option(None, help="Backtest MLflow run id (default: latest with lgbm)."),
) -> None:
    """Score auto-generated historical event questions (Brier, BSS, reliability plots)."""
    from foresight.eval.event_runner import run_events

    run_events(run_id, echo=typer.echo, print_table=_print_table)


@app.command("parser-eval")
def parser_eval() -> None:
    """Evaluate the LLM parser on eval/parser_questions.jsonl (needs Ollama)."""
    from foresight import tracking
    from foresight.llm.parser_eval import run_parser_eval

    df, summary = run_parser_eval(echo=typer.echo)
    with tracking.start_run("foresight-parser-eval", f"parser-{summary['llm_model']}"):
        mf = tracking.mlflow()
        from foresight.llm.client import LLMClient

        mf.log_params(
            {
                "llm_model": summary["llm_model"],
                "llm_stated_cutoff": LLMClient().stated_cutoff(),
                "n_questions": summary["n"],
            }
        )
        mf.log_metrics({k: v for k, v in summary.items() if isinstance(v, float)})
        tracking.log_table(df, "parser_results")
    for k, v in summary.items():
        typer.echo(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    out = Path("reports") / "parser_eval.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    typer.echo(f"Saved {out}")


@app.command("predict-batch")
def predict_batch(
    llm: bool = typer.Option(True, help="Use the LLM for manual questions."),
    auto: bool = typer.Option(True, help="Include this week's auto-generated questions."),
    refresh: bool = typer.Option(True, help="Run ingest first so forecasts use fresh data."),
) -> None:
    """Log this week's auto questions + questions/manual.yaml to the ledger."""
    from foresight.ledger.batch import run_batch

    if refresh:
        _ingest_quiet()
    counts = run_batch(with_llm=llm, include_auto=auto, echo=typer.echo)
    typer.echo(f"Done: {counts}")


def _ingest_quiet() -> None:
    from foresight.data.catalog import load_catalog
    from foresight.data.ingest import ingest_all

    res = ingest_all(load_catalog())
    bad = [r.series_id for r in res if not r.ok]
    typer.echo(
        f"Ingest: {len(res) - len(bad)}/{len(res)} ok" + (f" (failed: {bad})" if bad else "")
    )


@app.command()
def resolve(
    refresh: bool = typer.Option(True, help="Run ingest first to fetch the latest outcomes."),
) -> None:
    """Fetch real outcomes for due predictions and score them."""
    from foresight.ledger import db
    from foresight.ledger.resolve import resolve_all

    if refresh:
        _ingest_quiet()
    counts = resolve_all(db.connect())
    typer.echo(f"Resolution: {counts}")


@app.command()
def report() -> None:
    """Build the live track-record page (reports/track_record.html)."""
    from foresight.ledger.report import build_report

    out, sb = build_report()
    for k, v in sb.items():
        typer.echo(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    typer.echo(f"Saved {out}")


@app.command()
def daily(llm: bool = typer.Option(True, help="Use the LLM for manual questions.")) -> None:
    """Scheduled job: ingest -> resolve -> predict-batch -> report."""
    _ingest_quiet()
    resolve(refresh=False)
    predict_batch(llm=llm, auto=True, refresh=False)
    report()


if __name__ == "__main__":
    app()
