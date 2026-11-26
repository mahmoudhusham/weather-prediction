"""Foresight GUI: one question box, one answer.

uv run streamlit run src/foresight/ui/app.py
"""

from __future__ import annotations

from datetime import UTC, datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from foresight.data import store
from foresight.data.catalog import load_catalog
from foresight.models.common import QCOLS, SeriesData, from_units, model_group

BLUE, ORANGE = "#2563eb", "#f59e0b"
st.set_page_config(page_title="Foresight", page_icon="🔭", layout="centered")


def chart(series_id: str, target, threshold):
    from foresight.models.registry import load_champion

    spec = load_catalog()[series_id]
    sd = SeriesData.from_frame(spec, store.load_series(series_id))
    fc, _ = load_champion(model_group(spec))
    last = sd.last_unit()
    hs = np.arange(1, (30 if sd.freq == "D" else 3) + 1)
    q = pd.DataFrame(fc.predict(sd, np.full(len(hs), last), hs), columns=QCOLS)
    q["ds"] = from_units(last + hs, sd.freq)
    n = 90 if sd.freq == "D" else 36
    hist = pd.DataFrame({"ds": from_units(sd.u[-n:], sd.freq), "y": sd.y[-n:]})
    x = alt.X("ds:T", title=None)
    layers = [
        alt.Chart(q)
        .mark_area(opacity=0.25, color=BLUE)
        .encode(x=x, y=alt.Y("q10:Q", title=spec.unit, scale=alt.Scale(zero=False)), y2="q90:Q"),
        alt.Chart(q).mark_line(color=BLUE).encode(x=x, y="q50:Q"),
        alt.Chart(hist).mark_line(color="#111827").encode(x=x, y="y:Q"),
        alt.Chart(pd.DataFrame({"ds": [pd.Timestamp(target)]}))
        .mark_rule(color=ORANGE, strokeDash=[4, 4])
        .encode(x=x),
    ]
    if threshold is not None:
        layers.append(
            alt.Chart(pd.DataFrame({"y": [threshold]})).mark_rule(color=ORANGE).encode(y="y:Q")
        )
    st.altair_chart(alt.layer(*layers).properties(height=260), use_container_width=True)


st.title("🔭 Foresight")
st.markdown(
    "Ask a yes/no or range question about a **future date (up to 30 days ahead)** and get a "
    "**probability**. A local AI model reads your question; a forecasting model trained on "
    "historical data produces the number.\n\n"
    "**You can ask about:**\n"
    "- **Weather** - daily high/low temperature and rain in Nicosia, Riyadh, Dubai, Abu Dhabi, "
    "Istanbul, London, New York, Tokyo\n"
    "- **Markets** - EUR/USD, GBP/USD, USD/JPY, USD/TRY, S&P 500, gold, Brent oil, bitcoin\n\n"
    "**Examples:** *Will it rain in London tomorrow?* · *Will EUR/USD be above 1.10 on 18 "
    "December?* · *Give me an 80% range for Brent on 15 December.*"
)
st.caption(
    "Chart: black = past values, blue = forecast with its likely range, orange = your date "
    "and threshold. Educational project, not financial advice."
)
question = st.text_input(
    "Ask a forecasting question",
    "Will the high temperature in Nicosia be above 20 °C on 10 December?",
)

if st.button("Ask", type="primary"):
    from foresight.llm.client import LLMError
    from foresight.pipeline import ask

    with st.spinner("Thinking... (the local LLM takes ~30 s on this laptop)"):
        try:
            ans = ask(question, created_at=datetime.now(tz=UTC), explain_with_llm=False)
        except LLMError as e:
            st.error(str(e))
            st.stop()
    if ans.prediction is None:
        st.warning(f"Can't answer that: {ans.refusal}")
    else:
        p = ans.prediction
        s = p.spec
        if s.question_type == "interval":
            lo, hi = p.interval
            st.metric(f"{s.interval_level:.0%} range", f"{lo:.4g} to {hi:.4g} {s.unit}")
        else:
            st.metric("Probability", f"{p.p_final:.0%}")
        st.write(p.explanation)
        thr = s.threshold if s.question_type in ("threshold", "range") else None
        chart(s.series_id, s.target_date, thr)

st.divider()
try:
    from foresight.ledger import db
    from foresight.ledger.resolve import scoreboard

    sb = scoreboard(db.predictions_df(db.connect()))
    line = (
        f"Live track record: {sb['n_predictions']} predictions logged, {sb['n_resolved']} resolved"
    )
    if "brier_final" in sb:
        line += f" · Brier {sb['brier_final']:.3f} (climatology {sb['brier_climatology']:.3f})"
    st.caption(line)
except Exception:
    pass
