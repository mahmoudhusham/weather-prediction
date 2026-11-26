"""Forecaster objects, MLflow model registry (one registered model per group, `champion` alias)
and the champion-selection rule (lowest test-period CRPS in the latest backtest)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from foresight.models.baselines import BASELINES, predict_baseline
from foresight.models.common import SeriesData

PREFIX = "foresight-"
DEPLOYABLE = ["lgbm", *BASELINES]  # Chronos-2 is a benchmark only (needs torch at serving time)


def registered_name(group: str) -> str:
    return f"{PREFIX}{group.replace('_', '-')}"


@dataclass
class BaselineForecaster:
    name: str

    def predict(self, sd: SeriesData, origin_u, h) -> np.ndarray:
        return predict_baseline(self.name, sd, np.asarray(origin_u), np.asarray(h))


def _pyfunc_class():
    import mlflow.pyfunc

    class ForecasterModel(mlflow.pyfunc.PythonModel):
        """Wraps a forecaster. Input: DataFrame(series_id, h). Forecasts from each series'
        latest observation using the locally ingested data."""

        def __init__(self, forecaster):
            self.forecaster = forecaster

        def predict(self, context, model_input: pd.DataFrame, params=None):
            from foresight.data import store
            from foresight.data.catalog import load_catalog
            from foresight.models.common import QCOLS

            cat = load_catalog()
            rows = []
            for r in model_input.itertuples(index=False):
                sd = SeriesData.from_frame(cat[r.series_id], store.load_series(r.series_id))
                q = self.forecaster.predict(sd, [sd.last_unit()], [int(r.h)])[0]
                rows.append(dict(zip(QCOLS, q, strict=True)))
            return pd.DataFrame(rows)

    return ForecasterModel


def log_and_register(forecaster, group: str, tags: dict) -> str:
    """Log forecaster as an MLflow pyfunc in the active run and register it. Returns version."""
    from foresight import tracking

    mf = tracking.mlflow()
    info = mf.pyfunc.log_model(
        name="model",
        python_model=_pyfunc_class()(forecaster),
        registered_model_name=registered_name(group),
        pip_requirements=["foresight"],
    )
    version = str(info.registered_model_version)
    client = mf.MlflowClient()
    for k, v in tags.items():
        client.set_model_version_tag(registered_name(group), version, k, str(v))
    return version


def _bundle_dir():
    from foresight.config import get_settings

    return get_settings().foresight_data_dir / "champions"


def set_champion(group: str, version: str, forecaster=None, model_name: str = "") -> None:
    """Point the registry alias at `version` and export the same object as a serving bundle.

    The bundle (pickle + JSON) lets the API run where MLflow artifact paths are not reachable,
    e.g. inside Docker on a Windows host. It is always written together with the alias.
    """
    import json
    import pickle
    from datetime import UTC, datetime

    from foresight import tracking

    tracking.mlflow().MlflowClient().set_registered_model_alias(
        registered_name(group), "champion", version
    )
    if forecaster is not None:
        d = _bundle_dir()
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{group}.pkl").write_bytes(pickle.dumps(forecaster))
        (d / f"{group}.json").write_text(
            json.dumps(
                {
                    "group": group,
                    "registered_model": registered_name(group),
                    "version": version,
                    "model": model_name,
                    "exported_at": datetime.now(tz=UTC).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    load_champion.cache_clear()


@lru_cache(maxsize=16)
def load_champion(group: str):
    """Return (forecaster, version): the exported bundle if present, else the MLflow alias."""
    import json
    import pickle

    d = _bundle_dir()
    if (d / f"{group}.pkl").exists():
        meta = json.loads((d / f"{group}.json").read_text(encoding="utf-8"))
        return pickle.loads((d / f"{group}.pkl").read_bytes()), str(meta["version"])
    from foresight import tracking

    mf = tracking.mlflow()
    client = mf.MlflowClient()
    mv = client.get_model_version_by_alias(registered_name(group), "champion")
    model = mf.pyfunc.load_model(f"models:/{registered_name(group)}@champion")
    return model.unwrap_python_model().forecaster, str(mv.version)


def choose_champion(preds: pd.DataFrame, group: str) -> tuple[str, pd.DataFrame]:
    """Pick the deployable model with the lowest mean scaled CRPS for this group."""
    from foresight.eval.metrics import summarize

    sub = preds[(preds["group"] == group) & preds["model"].isin(DEPLOYABLE)]
    # Compare on rows every candidate has, so no model wins by skipping hard cases.
    key = ["series_id", "origin_u", "h"]
    n_models = sub.groupby(key)["model"].transform("nunique")
    sub = sub[n_models == sub["model"].nunique()]
    table = summarize(sub, ["model"]).sort_values("CRPS_s").reset_index(drop=True)
    return str(table["model"].iloc[0]), table
