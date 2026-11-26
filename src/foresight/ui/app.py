"""Foresight GUI (Streamlit). One command, no separate API process needed:

    uv run streamlit run src/foresight/ui/app.py

Pages: Overview, Ask (LLM), Quick forecast (no LLM, instant), Forecast explorer,
Model results, Calibration, Live track record, Data.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from foresight.data import store
from foresight.data.catalog import load_catalog
from foresight.models.common import QCOLS, SeriesData, from_units, model_group

BLUE, GREY, ORANGE, GREEN = "#2563eb", "#9ca3af", "#f59e0b", "#10b981"
st.set_page_config(page_title="Foresight", page_icon="🔭", layout="wide")


# ---------------------------------------------------------------- data helpers


@st.cache_resource
def catalog():
    return load_catalog()


def label(sid: str) -> str:
    s = catalog()[sid]
    return f"{s.aliases[0] if s.aliases else sid}  ·  {sid}"


@st.cache_data(ttl=300)
def series_frame(sid: str) -> pd.DataFrame:
    return store.load_series(sid)


def series_data(sid: str) -> SeriesData | None:
    df = series_frame(sid)
    return None if df.empty else SeriesData.from_frame(catalog()[sid], df)


def champion(sid: str):
    from foresight.models.registry import load_champion

    return load_champion(model_group(catalog()[sid]))


def available_ids() -> list[str]:
    return [s for s in catalog().ids() if not series_frame(s).empty]


@st.cache_data(ttl=600, show_spinner="Reading MLflow runs...")
def latest_tables(experiment: str, tables: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    """For each domain, the tables of the most recent finished run that covers it."""
    from foresight import tracking

    mf = tracking.mlflow()
    exp = mf.get_experiment_by_name(experiment)
    if exp is None:
        return {}
    runs = mf.search_runs(
        [exp.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
    )
    out: dict[str, list[pd.DataFrame]] = {t: [] for t in tables}
    done: set[str] = set()
    for _, r in runs.iterrows():
        if experiment == "foresight-backtest" and "lgbm" not in str(r.get("params.models", "")):
            continue
        frames = {}
        for t in tables:
            try:
                p = mf.artifacts.download_artifacts(
                    run_id=r.run_id, artifact_path=f"tables/{t}.parquet"
                )
                frames[t] = pd.read_parquet(p)
            except Exception:
                frames[t] = None
        first = frames[tables[0]]
        if first is None or "domain" not in first:
            continue
        for dom in sorted(set(first["domain"]) - done):
            for t, f in frames.items():
                if f is not None and "domain" in f:
                    out[t].append(f[f["domain"] == dom].assign(run_id=r.run_id[:8]))
            done.add(dom)
    return {t: pd.concat(v, ignore_index=True) if v else pd.DataFrame() for t, v in out.items()}


def fan_data(sid: str, history: int = 120):
    sd = series_data(sid)
    fc, version = champion(sid)
    last = sd.last_unit()
    hs = np.arange(1, (30 if sd.freq == "D" else 3) + 1)
    q = fc.predict(sd, np.full(len(hs), last), hs)
    fdf = pd.DataFrame(q, columns=QCOLS)
    fdf["ds"] = from_units(last + hs, sd.freq)
    n = history if sd.freq == "D" else 36
    hdf = pd.DataFrame({"ds": from_units(sd.u[-n:], sd.freq), "y": sd.y[-n:]})
    return hdf, fdf, getattr(fc, "name", "model"), version


def fan_chart(
    sid: str, target: date | None = None, threshold: float | None = None, height: int = 320
):
    hdf, fdf, name, version = fan_data(sid)
    unit = catalog()[sid].unit
    x = alt.X("ds:T", title=None)
    layers = [
        alt.Chart(fdf)
        .mark_area(opacity=0.15, color=BLUE)
        .encode(x=x, y=alt.Y("q05:Q", title=unit, scale=alt.Scale(zero=False)), y2="q95:Q"),
        alt.Chart(fdf).mark_area(opacity=0.25, color=BLUE).encode(x=x, y="q10:Q", y2="q90:Q"),
        alt.Chart(fdf).mark_area(opacity=0.35, color=BLUE).encode(x=x, y="q20:Q", y2="q80:Q"),
        alt.Chart(fdf)
        .mark_line(color=BLUE, strokeWidth=2)
        .encode(
            x=x,
            y="q50:Q",
            tooltip=[
                alt.Tooltip("ds:T", title="date"),
                alt.Tooltip("q10:Q", format=".4g", title="10%"),
                alt.Tooltip("q50:Q", format=".4g", title="median"),
                alt.Tooltip("q90:Q", format=".4g", title="90%"),
            ],
        ),
        alt.Chart(hdf)
        .mark_line(color="#111827", strokeWidth=1.4)
        .encode(
            x=x,
            y="y:Q",
            tooltip=[
                alt.Tooltip("ds:T", title="date"),
                alt.Tooltip("y:Q", format=".4g", title="observed"),
            ],
        ),
    ]
    if target is not None:
        layers.append(
            alt.Chart(pd.DataFrame({"ds": [pd.Timestamp(target)]}))
            .mark_rule(color=ORANGE, strokeDash=[5, 4], strokeWidth=2)
            .encode(x=x)
        )
    if threshold is not None:
        layers.append(
            alt.Chart(pd.DataFrame({"y": [threshold]}))
            .mark_rule(color=ORANGE, strokeWidth=1.5)
            .encode(y="y:Q")
        )
    st.altair_chart(alt.layer(*layers).properties(height=height), use_container_width=True)
    st.caption(
        f"Black: observed. Blue: forecast median with 60/80/90% bands from the champion "
        f"model **{name} v{version}**. Orange: target date / threshold."
    )


def probability_bars(p: dict[str, float]):
    df = pd.DataFrame({"model": list(p), "p": list(p.values())})
    colors = alt.Scale(domain=list(p), range=[BLUE, ORANGE, GREEN][: len(p)])
    base = alt.Chart(df).encode(
        y=alt.Y("model:N", sort=list(p), title=None),
        x=alt.X("p:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title=None),
    )
    chart = base.mark_bar(height=28).encode(
        color=alt.Color("model:N", scale=colors, legend=None)
    ) + base.mark_text(align="left", dx=4).encode(text=alt.Text("p:Q", format=".0%"))
    st.altair_chart(chart.properties(height=48 * len(p)), use_container_width=True)


def show_prediction(pred, timings: dict | None = None):
    spec = pred.spec
    c1, c2 = st.columns([2, 3], gap="large")
    with c1:
        if spec.question_type == "interval":
            lo, hi = pred.interval
            st.metric(
                f"{spec.interval_level:.0%} range for {spec.target_date}",
                f"{lo:.4g} - {hi:.4g} {spec.unit}",
            )
        else:
            st.metric(
                "Probability (final)",
                f"{pred.p_final:.0%}",
                help="From the time-series model's quantiles; the LLM can only nudge it "
                "by a fixed amount if pasted context justifies it.",
            )
            probability_bars(
                {
                    "Foresight": pred.p_final,
                    "climatology": pred.p_climatology,
                    "naive": pred.p_naive,
                }
            )
            if pred.llm_adjustment != "none":
                st.info(
                    f"LLM adjustment **{pred.llm_adjustment}**: model {pred.p_model:.0%} → "
                    f"final {pred.p_final:.0%}"
                )
        st.markdown(f"**Explanation.** {pred.explanation}")
        with st.expander("Parsed question (QuestionSpec)"):
            st.json(spec.model_dump(mode="json", exclude_none=True))
        with st.expander("Forecast quantiles"):
            st.dataframe(
                pd.DataFrame(
                    {
                        "quantile": list(pred.forecast.quantiles),
                        "value": list(pred.forecast.quantiles.values()),
                    }
                ),
                hide_index=True,
            )
        if timings:
            st.caption(
                "Time: " + ", ".join(f"{k.removesuffix('_s')} {v:.1f}s" for k, v in timings.items())
            )
    with c2:
        thr = (
            spec.threshold
            if spec.question_type in ("threshold", "range")
            else (pred.origin_value if spec.question_type == "direction" else None)
        )
        fan_chart(spec.series_id, spec.target_date, thr)


def log_prediction(pred):
    from foresight.ledger import db

    con = db.connect()
    db.insert_prediction(con, pred)
    con.close()
    st.success(f"Logged to the append-only ledger (id {pred.prediction_id[:8]}).")


# ---------------------------------------------------------------- pages


def page_overview():
    st.title("🔭 Foresight")
    st.markdown(
        "**Ask a forecasting question in plain English, get a calibrated probability.** "
        "The time-series model does the maths; a local LLM only handles language."
    )
    st.graphviz_chart("""
    digraph { rankdir=LR; nodesep=0.25; ranksep=0.3;
      node [shape=box, style="rounded,filled", fillcolor="#eef2ff",
      color="#c7d2fe", fontname="Helvetica", fontsize=16, margin="0.15,0.1"];
      edge [color="#6b7280"];
      Q [label="Question"]; P [label="LLM parser\\n(Ollama, JSON schema)"];
      S [label="QuestionSpec\\nvalidated in code"]; M [label="Champion model\\n11 quantiles",
      fillcolor="#dbeafe"]; E [label="Event layer\\nquantiles → P", fillcolor="#dbeafe"];
      A [label="Bounded LLM adjuster\\n(needs context)"]; X [label="LLM explainer"];
      L [label="Append-only ledger", fillcolor="#dcfce7"];
      R [label="Resolver\\nreal outcome → Brier",
      fillcolor="#dcfce7"];
      Q->P->S->M->E->A->X->L->R }""")
    st.caption(
        "Blue = numbers (time-series model). White = language (LLM). Green = live track record."
    )
    champs = []
    for f in sorted(Path("data/champions").glob("*.json")):
        m = json.loads(f.read_text(encoding="utf-8"))
        champs.append({"group": m["group"], "champion": m["model"], "version": m["version"]})
    c1, c2, c3 = st.columns(3)
    c1.metric("Series with data", f"{len(available_ids())} / {len(catalog())}")
    c2.markdown("**Champion model per group**")
    if champs:
        c2.dataframe(pd.DataFrame(champs), hide_index=True)
    else:
        c2.caption("none yet - run `foresight train`")
    try:
        from foresight.ledger import db
        from foresight.ledger.resolve import scoreboard

        sb = scoreboard(db.predictions_df(db.connect()))
        c3.metric(
            "Live predictions",
            sb["n_predictions"],
            f"{sb['n_resolved']} resolved",
            delta_color="off",
        )
    except Exception:
        c3.metric("Live predictions", 0)
    st.info("Educational project — not financial, trading or betting advice.")


def page_ask():
    st.title("💬 Ask a question")
    st.caption(
        "Full pipeline with the local LLM (parse → forecast → probability → explain). "
        "On a CPU-only laptop each LLM call takes ~15-50 s; use **Quick forecast** for "
        "an instant answer without the LLM."
    )
    examples = [
        "Will the high temperature in Nicosia be above 20 °C on 10 December?",
        "Will London get any precipitation the day after tomorrow?",
        "Will EUR/USD close above 1.10 on 18 December?",
        "Give me an 80% range for Brent crude on 15 December.",
        "Will it rain in Paris tomorrow?",
    ]
    ex = st.selectbox("Example questions", examples, index=0)
    q = st.text_input("Your question", value=ex)
    ctx = st.text_area(
        "Optional news context (pasted; treated as published just before now)", height=80
    )
    c1, c2 = st.columns(2)
    explain = c1.checkbox("LLM-written explanation (slower)", value=False)
    do_log = c2.checkbox("Log to the live ledger", value=False)
    if st.button("Ask", type="primary"):
        from foresight.llm.client import LLMError
        from foresight.llm.context import pasted
        from foresight.pipeline import ask

        created = datetime.now(tz=UTC)
        items = pasted(ctx, None, created) if ctx.strip() else []
        with st.status("Working...", expanded=True) as status:
            st.write("Parsing the question with the local LLM...")
            try:
                ans = ask(q, context=items, created_at=created, explain_with_llm=explain)
            except LLMError as e:
                status.update(label="LLM unavailable", state="error")
                st.error(str(e))
                return
            status.update(label="Done", state="complete", expanded=False)
        if ans.prediction is None:
            st.warning(f"**Not supported.** {ans.refusal}")
            st.caption("Foresight refuses questions its data catalog cannot settle.")
            return
        show_prediction(ans.prediction, ans.timings)
        if do_log:
            log_prediction(ans.prediction)


def page_quick():
    st.title("⚡ Quick forecast")
    st.caption(
        "Same model and event layer as *Ask*, but you fill in the question with widgets "
        "instead of the LLM — instant, good for live demos."
    )
    from foresight.llm.parser import finalize, last_allowed_date
    from foresight.llm.schemas import ParsedQuestion
    from foresight.pipeline import answer_spec, last_obs_dates

    ids = available_ids()
    sid = st.selectbox(
        "Series",
        ids,
        format_func=label,
        index=ids.index("nicosia_tmax") if "nicosia_tmax" in ids else 0,
    )
    spec = catalog()[sid]
    df = series_frame(sid)
    last_d = df["ds"].max().date()
    latest = float(df["y"].iloc[-1])
    today = datetime.now(tz=UTC).date()
    first_ok = max(today, last_d) + timedelta(days=1)
    st.caption(f"Latest observation: **{latest:g} {spec.unit}** on {last_d}.")
    c1, c2, c3 = st.columns(3)
    target = c1.date_input(
        "Target date",
        value=min(first_ok + timedelta(days=6), last_allowed_date(spec, last_d)),
        min_value=first_ok,
        max_value=last_allowed_date(spec, last_d),
    )
    kind = c2.selectbox(
        "Question",
        ["above", "below", "between", "higher than latest", "lower than latest", "80% range"],
    )
    thr = thr_hi = None
    if kind in ("above", "below", "between"):
        thr = c3.number_input(
            f"Threshold ({spec.unit})", value=float(f"{latest:.4g}"), format="%.4f"
        )
        if kind == "between":
            thr_hi = c3.number_input(
                f"Upper threshold ({spec.unit})",
                value=float(f"{latest * 1.05 + 1:.4g}"),
                format="%.4f",
            )
    qtype, op, level = {
        "above": ("threshold", ">", None),
        "below": ("threshold", "<", None),
        "between": ("range", "between", None),
        "higher than latest": ("direction", ">", None),
        "lower than latest": ("direction", "<", None),
        "80% range": ("interval", None, 0.8),
    }[kind]
    raw = ParsedQuestion(
        supported=True,
        series_id=sid,
        target_date=target,
        question_type=qtype,
        operator=op,
        threshold=thr,
        threshold_high=thr_hi,
        unit=spec.unit,
        interval_level=level,
    )
    name = spec.aliases[0] if spec.aliases else sid
    text = {
        "threshold": f"Will {name} be {'above' if op == '>' else 'below'} {thr:g} "
        f"{spec.unit} on {target}?"
        if thr is not None
        else "",
        "range": f"Will {name} be between {thr:g} and {thr_hi:g} {spec.unit} on {target}?"
        if thr_hi is not None
        else "",
        "direction": f"Will {name} on {target} be {kind.split()[0]} than {latest:g}?",
        "interval": f"80% range for {name} on {target}",
    }[qtype]
    st.markdown(f"> {text}")
    do_log = st.checkbox("Log to the live ledger", value=False)
    if st.button("Forecast", type="primary"):
        cat = catalog()
        qspec = finalize(raw, cat, today, last_obs_dates(cat), text)
        if not qspec.supported:
            st.warning(qspec.reason_if_unsupported)
            return
        pred = answer_spec(
            text,
            qspec,
            cat,
            datetime.now(tz=UTC),
            [],
            None,
            "none",
            source="ask",
            explain_with_llm=False,
        )
        show_prediction(pred)
        if do_log:
            log_prediction(pred)


def page_explorer():
    st.title("📈 Forecast explorer")
    ids = available_ids()
    domains = sorted({catalog()[s].domain for s in ids})
    dom = st.radio("Domain", domains, horizontal=True)
    choices = [s for s in ids if catalog()[s].domain == dom]
    sid = st.selectbox("Series", choices, format_func=label)
    spec = catalog()[sid]
    st.caption(
        f"{spec.description} · unit {spec.unit} · timezone {spec.timezone} · source {spec.source}"
    )
    fan_chart(sid, height=380)
    _hdf, fdf, _name, _version = fan_data(sid)
    show = fdf[["ds", "q05", "q10", "q50", "q90", "q95"]].copy()
    show["ds"] = show["ds"].dt.date
    with st.expander("Forecast table (next 30 days)"):
        st.dataframe(show.round(4), hide_index=True, use_container_width=True)


def page_results():
    st.title("🏁 Model results (backtest)")
    st.caption(
        "Walk-forward backtest, forecast origins from 2024-01-01, horizons 1-30 days. "
        "Errors are divided by each series' average 1-day change so units mix. "
        "**Lower CRPS is better.** All numbers come from logged MLflow runs."
    )
    t = latest_tables(
        "foresight-backtest", ("summary_overall", "summary_by_bucket", "summary_common_subset")
    )
    if not t or t["summary_overall"].empty:
        st.warning("No backtest runs yet. Run `uv run foresight backtest`.")
        return
    overall = t["summary_overall"]
    for dom in sorted(overall["domain"].unique()):
        d = overall[(overall["domain"] == dom) & (overall["model"] != "chronos2")]
        d = d.sort_values("CRPS_s")
        st.subheader(dom.capitalize() + f"  ·  run {d['run_id'].iloc[0]}")
        c1, c2 = st.columns([3, 2])
        with c1:
            bars = (
                alt.Chart(d)
                .mark_bar()
                .encode(
                    x=alt.X("CRPS_s:Q", title="scaled CRPS (lower is better)"),
                    y=alt.Y("model:N", sort="x", title=None, axis=alt.Axis(labelLimit=200)),
                    color=alt.condition(
                        alt.datum.model == d["model"].iloc[0], alt.value(BLUE), alt.value(GREY)
                    ),
                    tooltip=[
                        "model",
                        alt.Tooltip("CRPS_s:Q", format=".3f"),
                        alt.Tooltip("MASE:Q", format=".3f"),
                        alt.Tooltip("cover80:Q", format=".1%"),
                        "n",
                    ],
                )
            )
            st.altair_chart(bars.properties(height=48 * len(d)), use_container_width=True)
        with c2:
            st.dataframe(
                d[["model", "CRPS_s", "MASE", "cover80", "n"]].style.format(
                    {"CRPS_s": "{:.3f}", "MASE": "{:.3f}", "cover80": "{:.1%}"}
                ),
                hide_index=True,
                use_container_width=True,
            )
        b = t["summary_by_bucket"]
        b = b[(b["domain"] == dom) & (b["model"] != "climatology" if dom == "markets" else True)]
        order = ["1-3d", "4-7d", "8-14d", "15-30d", "1m", "2m", "3m"]
        lines = (
            alt.Chart(b)
            .mark_line(point=True)
            .encode(
                x=alt.X("bucket:N", sort=order, title="horizon"),
                y=alt.Y("CRPS_s:Q", title="scaled CRPS"),
                color=alt.Color("model:N"),
                tooltip=["model", "bucket", alt.Tooltip("CRPS_s:Q", format=".3f")],
            )
        )
        st.altair_chart(lines.properties(height=240), use_container_width=True)
        c = t["summary_common_subset"]
        if not c.empty and (c["domain"] == dom).any():
            with st.expander("Fair comparison with Chronos-2 (same rows only)"):
                cc = c[c["domain"] == dom].sort_values("CRPS_s")
                st.dataframe(
                    cc[["model", "CRPS_s", "MASE", "cover80", "n"]].style.format(
                        {"CRPS_s": "{:.3f}", "MASE": "{:.3f}", "cover80": "{:.1%}"}
                    ),
                    hide_index=True,
                    use_container_width=True,
                )
    st.info(
        "Weather: the trained LightGBM beats naive and climatology. Markets: nothing beats "
        "naive, so naive is the markets champion — reported honestly."
    )


def page_calibration():
    st.title("🎯 Calibration (event level)")
    st.caption(
        "Thousands of historical questions (above the 25/50/75th percentile of the last "
        "year, higher than today) resolved against real data. BSS = 1 - Brier/Brier"
        "(climatology): above 0 means better than climatology."
    )
    t = latest_tables("foresight-events", ("events_overall", "events_by_kind"))
    if t and not t["events_overall"].empty:
        o = t["events_overall"]
        st.dataframe(
            o[["domain", "model", "brier", "log_loss", "BSS", "n", "run_id"]].style.format(
                {"brier": "{:.4f}", "log_loss": "{:.4f}", "BSS": "{:+.3f}"}
            ),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.warning("No event runs yet. Run `uv run foresight events`.")
    figs = sorted(Path("reports/figures").glob("reliability_*.png"))
    if figs:
        st.subheader("Reliability diagrams")
        st.caption(
            "A calibrated model follows the dashed diagonal: when it says 70%, the event "
            "happens about 70% of the time."
        )
        cols = st.columns(len(figs))
        for col, f in zip(cols, figs, strict=True):
            col.image(str(f), caption=f.stem.replace("_", " "))


def page_live():
    st.title("📒 Live track record")
    st.caption(
        "Every prediction is written to an append-only ledger before its outcome is "
        "known, then scored when the real value arrives."
    )
    from foresight.ledger import db
    from foresight.ledger.resolve import resolve_all, scoreboard

    c1, c2, c3 = st.columns(3)
    if c1.button("Resolve due predictions"):
        with st.spinner("Checking outcomes..."):
            st.success(f"{resolve_all(db.connect())}")
    if c2.button("Log this week's auto batch"):
        from foresight.ledger.batch import run_batch

        with st.spinner("Forecasting this week's questions..."):
            st.success(f"{run_batch(with_llm=False, echo=lambda *_: None)}")
    if c3.button("Fetch latest data (ingest)"):
        from foresight.data.ingest import ingest_all

        with st.spinner("Downloading..."):
            res = ingest_all(catalog())
        st.cache_data.clear()
        st.success(f"{sum(r.ok for r in res)}/{len(res)} series updated")
    df = db.predictions_df(db.connect())
    sb = scoreboard(df)
    m = st.columns(5)
    m[0].metric("Predictions", sb["n_predictions"])
    m[1].metric("Resolved", sb["n_resolved"])
    m[2].metric("Pending", sb["n_pending"])
    if "brier_final" in sb:
        m[3].metric(
            "Brier · Foresight",
            f"{sb['brier_final']:.3f}",
            f"{sb['brier_final'] - sb['brier_climatology']:+.3f} vs climatology",
            delta_color="inverse",
        )
        m[4].metric("Brier · naive", f"{sb['brier_naive']:.3f}")
    if df.empty:
        st.info("No predictions yet. Click *Log this week's auto batch*.")
        return
    res = df[(df["status"] == "resolved") & (df["question_type"] != "interval")]
    if len(res) >= 5:
        res = res.sort_values("target_date")
        run = pd.DataFrame(
            {
                "n": range(1, len(res) + 1),
                "Foresight": res["brier_final"].expanding().mean().to_numpy(),
                "climatology": res["brier_climatology"].expanding().mean().to_numpy(),
                "naive": res["brier_naive"].expanding().mean().to_numpy(),
            }
        )
        long = run.melt("n", var_name="model", value_name="brier")
        st.altair_chart(
            alt.Chart(long)
            .mark_line()
            .encode(
                x=alt.X("n:Q", title="resolved questions"),
                y=alt.Y("brier:Q", title="running Brier (lower is better)"),
                color="model:N",
            )
            .properties(height=260),
            use_container_width=True,
        )
    else:
        st.caption("The running-Brier chart appears once 5+ probability questions resolve.")
    show = df[
        [
            "created_at",
            "source",
            "question_text",
            "target_date",
            "p_final",
            "p_climatology",
            "status",
            "outcome_value",
            "outcome",
        ]
    ].copy()
    show["created_at"] = show["created_at"].str[:16].str.replace("T", " ")
    show["status"] = show["status"].fillna("pending")
    st.dataframe(
        show.iloc[::-1],
        hide_index=True,
        use_container_width=True,
        column_config={
            "p_final": st.column_config.ProgressColumn(
                "P(final)", min_value=0, max_value=1, format="%.2f"
            ),
            "p_climatology": st.column_config.NumberColumn("P(clim)", format="%.2f"),
        },
    )


def page_data():
    st.title("🗄️ Data")
    from foresight.data.quality import quality_report

    rep = quality_report(catalog())
    st.caption(
        "Open-Meteo (weather), yfinance (markets), FRED/ALFRED (macro, needs a free "
        "key). Stored as Parquet, one file per series."
    )
    st.dataframe(rep, hide_index=True, use_container_width=True)
    sid = st.selectbox("Plot a series", available_ids(), format_func=label)
    d = series_frame(sid)
    st.altair_chart(
        alt.Chart(d)
        .mark_line(color=BLUE, strokeWidth=1)
        .encode(
            x=alt.X("ds:T", title=None),
            y=alt.Y("y:Q", title=catalog()[sid].unit, scale=alt.Scale(zero=False)),
        )
        .properties(height=280)
        .interactive(),
        use_container_width=True,
    )


pages = [
    st.Page(page_overview, title="Overview", icon="🔭", default=True),
    st.Page(page_ask, title="Ask (LLM)", icon="💬", url_path="ask"),
    st.Page(page_quick, title="Quick forecast", icon="⚡", url_path="quick"),
    st.Page(page_explorer, title="Forecast explorer", icon="📈", url_path="explorer"),
    st.Page(page_results, title="Model results", icon="🏁", url_path="results"),
    st.Page(page_calibration, title="Calibration", icon="🎯", url_path="calibration"),
    st.Page(page_live, title="Live track record", icon="📒", url_path="live"),
    st.Page(page_data, title="Data", icon="🗄️", url_path="data"),
]
st.navigation(pages).run()
