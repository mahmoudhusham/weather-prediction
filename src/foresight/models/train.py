"""`foresight train`: fit the production model per group, register it, pick the champion."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from foresight.data.catalog import load_catalog
from foresight.eval.backtest import load_series_data
from foresight.models import lgbm_quantile
from foresight.models.common import from_units, model_group
from foresight.models.registry import (
    BaselineForecaster,
    choose_champion,
    log_and_register,
    set_champion,
)

EXPERIMENT = "foresight-train"


def latest_backtest_predictions(
    require_model: str = "lgbm", group: str | None = None
) -> tuple[str, pd.DataFrame] | None:
    """Most recent finished backtest that includes `require_model` (and covers `group`)."""
    from foresight import tracking

    mf = tracking.mlflow()
    exp = mf.get_experiment_by_name("foresight-backtest")
    if exp is None:
        return None
    runs = mf.search_runs(
        [exp.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
    )
    domain = None if group is None else group.split("_")[0]
    for _, r in runs.iterrows():
        if require_model not in str(r.get("params.models", "")).split(","):
            continue
        if domain and str(r.get("params.domain", "all")) not in ("all", domain):
            continue
        path = mf.artifacts.download_artifacts(
            run_id=r.run_id, artifact_path="tables/predictions.parquet"
        )
        preds = pd.read_parquet(path)
        if group is None or (preds["group"] == group).any():
            return r.run_id, preds
    return None


def train_all(groups: list[str] | None = None, echo=print) -> list[dict]:
    from foresight import tracking

    catalog = load_catalog()
    data = load_series_data(catalog)
    by_group: dict[str, dict] = {}
    for sid, sd in data.items():
        by_group.setdefault(model_group(sd.spec), {})[sid] = sd
    results = []
    for group, gdata in sorted(by_group.items()):
        if groups and group not in groups:
            continue
        bt = latest_backtest_predictions(group=group)
        if bt is None:
            echo(
                f"No backtest with lgbm covers {group}: champion = lgbm by default. "
                "Run `foresight backtest --models naive,snaive,climatology,lgbm` first."
            )
        freq = next(iter(gdata.values())).freq
        data_end = max(sd.last_unit() for sd in gdata.values())
        with tracking.start_run(EXPERIMENT, f"train-{group}") as run:
            mf = tracking.mlflow()
            model = lgbm_quantile.fit_for_block(gdata, group, data_end + 1, log=echo)
            mf.log_params(
                {
                    "group": group,
                    "series": ",".join(sorted(gdata)),
                    "fit_cutoff": str(from_units([model.fit_cutoff_u], freq)[0].date()),
                    "calib_end": str(from_units([model.calib_end_u], freq)[0].date()),
                    "n_train": model.n_train,
                    "n_calib": model.n_calib,
                    **{f"lgbm.{k}": v for k, v in lgbm_quantile.LGBM_PARAMS.items()},
                }
            )
            lgbm_version = log_and_register(
                model, group, {"model": "lgbm", "run_id": run.info.run_id}
            )
            champion, version, table = "lgbm", lgbm_version, None
            if bt is not None and (bt[1]["group"] == group).any():
                champion, table = choose_champion(bt[1], group)
                mf.set_tag("champion_source_backtest", bt[0])
                tracking.log_table(table, f"champion_selection_{group}")
                if champion != "lgbm":
                    version = log_and_register(
                        BaselineForecaster(champion),
                        group,
                        {"model": champion, "run_id": run.info.run_id},
                    )
            champ_obj = model if champion == "lgbm" else BaselineForecaster(champion)
            set_champion(group, version, champ_obj, champion)
            mf.set_tag("champion", champion)
            echo(f"  {group}: champion = {champion} (version {version})")
            if table is not None:
                echo(table[["model", "CRPS_s", "MASE", "cover80", "n"]].to_string(index=False))
            results.append(
                {
                    "group": group,
                    "champion": champion,
                    "version": version,
                    "run_id": run.info.run_id,
                }
            )
    Path("reports").mkdir(exist_ok=True)
    pd.DataFrame(results).to_csv(Path("reports") / "champions.csv", index=False)
    return results
