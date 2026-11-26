"""Streamlit UI: ask box, fan chart, probability gauge, explanation, live scoreboard.

Run:  uv run streamlit run src/foresight/ui/app.py   (API at FORESIGHT_API_URL)
"""

from __future__ import annotations

import os

import altair as alt
import httpx
import pandas as pd
import streamlit as st

API = os.environ.get("FORESIGHT_API_URL", "http://localhost:8000")
BLUE, GREY = "#2563eb", "#9ca3af"

st.set_page_config(page_title="Foresight", layout="wide")
st.title("Foresight")
st.caption(
    "A time-series model does the maths, a local LLM handles the language. "
    "Educational project: not financial or betting advice."
)


def api(method: str, path: str, **kw):
    try:
        r = httpx.request(method, f"{API}{path}", timeout=120, **kw)
    except httpx.HTTPError as e:
        st.error(f"Cannot reach the API at {API}: {e}")
        st.stop()
    if r.status_code >= 400:
        st.error(f"API error {r.status_code}: {r.text[:500]}")
        st.stop()
    return r.json()


def fan_chart(series_id: str, target: str | None = None):
    d = api("GET", f"/forecast/{series_id}")
    hist = pd.DataFrame(d["history"])
    fc = pd.DataFrame(d["forecast"])
    hist["ds"], fc["ds"] = pd.to_datetime(hist["ds"]), pd.to_datetime(fc["ds"])
    base = alt.Chart(fc).encode(x=alt.X("ds:T", title=None))
    layers = [
        base.mark_area(opacity=0.15, color=BLUE).encode(
            y=alt.Y("q05:Q", title=d["unit"]), y2="q95:Q"
        ),
        base.mark_area(opacity=0.25, color=BLUE).encode(y="q10:Q", y2="q90:Q"),
        base.mark_line(color=BLUE).encode(y="q50:Q", tooltip=["ds:T", "q10:Q", "q50:Q", "q90:Q"]),
        alt.Chart(hist)
        .mark_line(color="#1f2937")
        .encode(x="ds:T", y=alt.Y("y:Q", scale=alt.Scale(zero=False)), tooltip=["ds:T", "y:Q"]),
    ]
    if target:
        rule = pd.DataFrame({"ds": [pd.Timestamp(target)]})
        layers.append(alt.Chart(rule).mark_rule(color=GREY, strokeDash=[4, 4]).encode(x="ds:T"))
    st.altair_chart(alt.layer(*layers).properties(height=280), use_container_width=True)
    st.caption(f"{d['description']}. Bands: 80% and 90%. Model: {d['model']} v{d['version']}.")


def gauge(p: float, label: str):
    df = pd.DataFrame({"part": ["p", "rest"], "v": [p, 1 - p]})
    chart = (
        alt.Chart(df)
        .mark_bar(height=26)
        .encode(
            x=alt.X("sum(v):Q", stack="zero", axis=None, scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "part:N",
                scale=alt.Scale(domain=["p", "rest"], range=[BLUE, "#e5e7eb"]),
                legend=None,
            ),
            order=alt.Order("part:N"),
        )
        .properties(height=40)
    )
    st.metric(label, f"{p:.0%}")
    st.altair_chart(chart, use_container_width=True)


tab_ask, tab_board = st.tabs(["Ask", "Live scoreboard"])

with tab_ask:
    q = st.text_input(
        "Your question", "Will the high temperature in Nicosia be above 20 °C on 10 December?"
    )
    ctx = st.text_area("Optional context (news you paste; published before now)", height=80)
    log = st.checkbox("Log this prediction to the ledger", value=True)
    if st.button("Ask", type="primary"):
        with st.spinner("Parsing, forecasting, explaining..."):
            res = api("POST", "/ask", json={"question": q, "context": ctx or None, "log": log})
        st.json(res["spec"], expanded=False)
        if res["prediction"] is None:
            st.warning(f"Not supported: {res['refusal']}")
        else:
            p = res["prediction"]
            spec = p["spec"]
            c1, c2 = st.columns([1, 2])
            with c1:
                if spec["question_type"] == "interval":
                    lo, hi = p["interval"]
                    st.metric(
                        f"{spec['interval_level']:.0%} range", f"{lo:.4g} - {hi:.4g} {spec['unit']}"
                    )
                else:
                    gauge(p["p_final"], "Probability (final)")
                    st.caption(
                        f"model {p['p_model']:.0%} · LLM adjustment "
                        f"'{p['llm_adjustment']}' · climatology "
                        f"{p['p_climatology']:.0%} · naive {p['p_naive']:.0%}"
                    )
                st.write(p["explanation"])
                st.caption(
                    f"Timings: {', '.join(f'{k} {v:.1f}s' for k, v in res['timings'].items())}"
                    + (" · logged" if res["logged"] else "")
                )
            with c2:
                fan_chart(spec["series_id"], spec["target_date"])

with tab_board:
    sb = api("GET", "/scoreboard")
    cols = st.columns(4)
    cols[0].metric("Predictions", sb["n_predictions"])
    cols[1].metric("Resolved", sb["n_resolved"])
    cols[2].metric("Pending", sb["n_pending"])
    if sb.get("brier_final") is not None:
        cols[3].metric(
            "Brier (Foresight vs climatology)",
            f"{sb['brier_final']:.3f}",
            f"{sb['brier_final'] - sb['brier_climatology']:+.3f}",
            delta_color="inverse",
        )
    rows = pd.DataFrame(api("GET", "/predictions"))
    if rows.empty:
        st.info("No predictions logged yet. Run `foresight predict-batch`.")
    else:
        res = rows[(rows["status"] == "resolved") & (rows["question_type"] != "interval")]
        if len(res) >= 5:
            res = res.assign(bin=(res["p_final"] * 5).clip(upper=4.999).astype(int))
            rel = (
                res.groupby("bin")
                .agg(p=("p_final", "mean"), o=("outcome", "mean"), n=("outcome", "size"))
                .reset_index()
            )
            diag = pd.DataFrame({"p": [0, 1], "o": [0, 1]})
            st.altair_chart(
                alt.layer(
                    alt.Chart(diag).mark_line(color=GREY, strokeDash=[4, 4]).encode(x="p", y="o"),
                    alt.Chart(rel)
                    .mark_line(point=True, color=BLUE)
                    .encode(
                        x=alt.X(
                            "p:Q", title="forecast probability", scale=alt.Scale(domain=[0, 1])
                        ),
                        y=alt.Y("o:Q", title="observed frequency", scale=alt.Scale(domain=[0, 1])),
                        tooltip=["p", "o", "n"],
                    ),
                ).properties(height=300, title="Live reliability"),
                use_container_width=True,
            )
        else:
            st.caption("The reliability plot appears once 5+ probability questions resolve.")
        show = ["created_at", "question_text", "target_date", "p_final", "status", "outcome"]
        st.dataframe(rows[show].iloc[::-1], use_container_width=True, hide_index=True)
