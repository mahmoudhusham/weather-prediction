"""`foresight backtest` orchestration: tasks -> models -> metrics -> MLflow + reports/."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from foresight.data.catalog import load_catalog
from foresight.eval.backtest import build_test_tasks, load_series_data, run_models
from foresight.eval.metrics import row_metrics, summarize
from foresight.models.common import HORIZONS

EXPERIMENT = "foresight-backtest"
SHOW = ["MASE", "CRPS_s", "cover80", "width80_s", "n"]


def fmt(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if c in ("MASE", "CRPS_s", "pinball_s", "width80_s"):
            out[c] = out[c].map(lambda v: f"{v:.3f}")
        elif c == "cover80":
            out[c] = out[c].map(lambda v: f"{v:.1%}")
    return out


def to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def run_backtest(
    models: list[str],
    domain: str | None,
    test_start: date,
    origin_step: int,
    echo=print,
    print_table=None,
) -> tuple[str, pd.DataFrame]:
    from foresight import tracking

    catalog = load_catalog()
    data = load_series_data(catalog, domain)
    if not data:
        raise SystemExit("No ingested series found. Run `foresight ingest` first.")
    tasks = build_test_tasks(data, test_start, step_override=origin_step)
    echo(f"{len(data)} series, {len(tasks)} forecast tasks from {test_start}.")

    run_name = f"backtest-{'-'.join(models)}" + (f"-{domain}" if domain else "")
    with tracking.start_run(EXPERIMENT, run_name) as run:
        mf = tracking.mlflow()
        mf.log_params(
            {
                "models": ",".join(models),
                "domain": domain or "all",
                "test_start": str(test_start),
                "origin_step_days": origin_step,
                "horizons_daily": ",".join(map(str, HORIZONS["D"])),
                "horizons_monthly": ",".join(map(str, HORIZONS["M"])),
                "n_series": len(data),
                "n_tasks": len(tasks),
                "data_last_dates": ";".join(
                    f"{sid}={sd.last_unit()}" for sid, sd in sorted(data.items())
                ),
            }
        )
        preds = run_models(models, data, tasks, log=echo)
        preds = row_metrics(preds)
        by_bucket = summarize(preds, ["domain", "model", "bucket"])
        overall = summarize(preds, ["domain", "model"])
        tracking.log_table(preds, "predictions")
        tracking.log_table(by_bucket, "summary_by_bucket")
        tracking.log_table(overall, "summary_overall")
        tracking.log_metrics_table(overall, ["domain", "model"], ["MASE", "CRPS_s", "cover80"])
        tracking.log_metrics_table(
            by_bucket, ["domain", "model", "bucket"], ["MASE", "CRPS_s", "cover80", "width80_s"]
        )
        run_id = run.info.run_id

    if print_table:
        print_table(fmt(overall[["domain", "model", *SHOW]]), "Overall (test period)")
        print_table(fmt(by_bucket[["domain", "model", "bucket", *SHOW]]), "By horizon bucket")
    out = Path("reports") / "backtest.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        f"# Backtest results\n\nMLflow run: `{run_id}`  \nTest origins from {test_start}, "
        f"every {origin_step} days (daily series) / every month (monthly).\n"
        "Errors are scaled by each series' mean absolute 1-step change (MASE scale).\n\n"
        "## Overall\n\n" + to_md(fmt(overall[["domain", "model", *SHOW]])) + "\n\n"
        "## By horizon bucket\n\n"
        + to_md(fmt(by_bucket[["domain", "model", "bucket", *SHOW]]))
        + "\n",
        encoding="utf-8",
    )
    echo(f"MLflow run {run_id}; saved {out}")
    return run_id, preds
