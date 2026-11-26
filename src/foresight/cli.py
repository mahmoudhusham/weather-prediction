"""`foresight` command-line interface. Each command is filled in during its build phase."""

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


@app.command()
def train() -> None:
    """Train the global LightGBM quantile model per domain."""
    _not_implemented("train", 3)


@app.command()
def backtest(
    models: str = typer.Option("naive,snaive,climatology", help="Comma-separated model names."),
    domain: str = typer.Option(None, "--domain", "-d", help="Only this domain."),
    test_start: str = typer.Option("2024-01-01", help="First forecast origin of the test period."),
    origin_step: int = typer.Option(3, help="Days between forecast origins (daily series)."),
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
    )


@app.command()
def ask(
    question: str = typer.Argument(..., help="A forecasting question in plain English."),
) -> None:
    """Answer one forecasting question with a calibrated probability."""
    _not_implemented("ask", 5)


@app.command("predict-batch")
def predict_batch() -> None:
    """Generate this week's questions and log predictions to the ledger."""
    _not_implemented("predict-batch", 6)


@app.command()
def resolve() -> None:
    """Fetch real outcomes for due predictions and score them."""
    _not_implemented("resolve", 6)


@app.command()
def report() -> None:
    """Build the live track-record report."""
    _not_implemented("report", 6)


if __name__ == "__main__":
    app()
