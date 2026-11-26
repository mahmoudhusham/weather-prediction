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


@app.command()
def ingest() -> None:
    """Download or update every series in the catalog into Parquet."""
    _not_implemented("ingest", 1)


@app.command()
def train() -> None:
    """Train the global LightGBM quantile model per domain."""
    _not_implemented("train", 3)


@app.command()
def backtest() -> None:
    """Run rolling-origin backtests for baselines and models."""
    _not_implemented("backtest", 2)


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
