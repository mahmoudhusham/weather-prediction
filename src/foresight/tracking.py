"""MLflow helpers: one place that knows the tracking URI and how artifacts are logged."""

from __future__ import annotations

import os
import platform
import tempfile
from pathlib import Path

import pandas as pd

from foresight import __version__
from foresight.config import get_settings

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def mlflow():
    import mlflow as _mlflow

    _mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    return _mlflow


def start_run(experiment: str, run_name: str):
    mf = mlflow()
    mf.set_experiment(experiment)
    run = mf.start_run(run_name=run_name)
    mf.set_tags(
        {
            "foresight_version": __version__,
            "python": platform.python_version(),
            "git_commit": _git_commit(),
        }
    )
    return run


def log_table(df: pd.DataFrame, name: str, artifact_path: str = "tables") -> None:
    """Log a DataFrame as Parquet (exact) plus CSV (human-readable) artifacts."""
    mf = mlflow()
    with tempfile.TemporaryDirectory() as tmp:
        pq = Path(tmp) / f"{name}.parquet"
        df.to_parquet(pq, index=False)
        mf.log_artifact(str(pq), artifact_path)
        if len(df) <= 5000:
            csv = Path(tmp) / f"{name}.csv"
            df.to_csv(csv, index=False)
            mf.log_artifact(str(csv), artifact_path)


def log_metrics_table(summary: pd.DataFrame, keys: list[str], metrics: list[str]) -> None:
    """Flatten a summary table into MLflow metrics named like 'weather.naive.1-3d.CRPS_s'."""
    mf = mlflow()
    out = {}
    for _, r in summary.iterrows():
        prefix = ".".join(str(r[k]) for k in keys)
        for m in metrics:
            v = r[m]
            if pd.notna(v):
                out[f"{prefix}.{m}"] = float(v)
    for i in range(0, len(out), 500):
        mf.log_metrics(dict(list(out.items())[i : i + 500]))


def _git_commit() -> str:
    try:
        import subprocess

        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, cwd=os.getcwd()
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"
