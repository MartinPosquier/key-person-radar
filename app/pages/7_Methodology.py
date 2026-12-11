"""Methodology: plain explanation, placebo tests, limits, sources and the final documentation
(docs/final/01-03 with their numbers, task M14; dossier §12.2, §12.4)."""

from __future__ import annotations

import streamlit as st
from common import cached_meta, page_header, v_reading
from final_docs import FILES, load_doc, load_numbers, placebo_reading, placebo_rows
from ui import card, esc, footer_html, html_block

st.set_page_config(page_title="Methodology · Key-Person Risk Radar", layout="wide",
                   initial_sidebar_state="collapsed")
page_header("Methodology", "How the scores are built, and what they cannot tell you.")
meta = cached_meta()
calib = meta.get("v_calibration", {})
rho = meta.get("v_benchmark", {}).get("spearman_v_volatility")

steps = [
    ("1 · Attention shock", "z > 3", "Wikipedia attention spike, outside earnings days"),
    ("2 · Event study", "3 sessions", "abnormal return net of the market model"),
    ("3 · Model", "reaction size", "predicted from the shock and its context"),
    ("4 · V and benchmark", "vs volatility", "compared with a volatility-only benchmark "
                                             "fitted on train years"),
]
cols = st.columns([4, 1, 4, 1, 4, 1, 4])
for k, (label, value, sub) in enumerate(steps):
    with cols[2 * k]:
        html_block(card(label, value, sub))
    if k < len(steps) - 1:
        with cols[2 * k + 1]:
            html_block('<div class="kpr-arrow">→</div>')

limits = [
    "Association, not causation: a stock moving on the day a leader is in the news does not "
    "prove the leader caused the move; company news can drive both.",
    "V follows the stock's volatility"
    + (f" (Spearman {rho:.2f})" if rho is not None else "")
    + (f" and its scale rests on {calib['departures']} abrupt departures."
       if calib.get("departures") is not None else "."),
    "Press tone (GDELT) covers 2022 on only: shocks of 2022–2023 get a sign and a tone, shown "
    "as description, but the models learn on 2015–2021, without tone, so the reaction to bad "
    "and good news (S⁻ / S⁺) is not estimable in this version.",
    "Chronological split: models learn on 2015–2021, are chosen on 2022–2023, and the test "
    "years 2024–2025 stay closed.",
    "Every V is an estimate with a wide interval (5th–95th bootstrap percentiles); scores "
    "based on fewer than 8 shocks are marked low confidence.",
    "Only persons with an English Wikipedia page and regular press coverage can be measured.",
]
html_block('<div class="kpr-warn" style="margin-top:18px"><h4>What we cannot conclude</h4><ul>'
           + "".join(f"<li>{esc(x)}</li>" for x in limits) + "</ul></div>")

st.markdown(
    """
### In five lines

1. An **abnormal return** is what a stock did beyond what the market as a whole did that
   day: if the market rose 1% and the stock fell 2%, the abnormal return is about -3%.
2. We detect days when the public suddenly pays attention to a person (Wikipedia views and
   press coverage far above their usual level). The tone of that coverage is not measured
   yet: that is future work.
3. We **remove earnings days**, because results move the stock for reasons that have
   nothing to do with the person.
4. A model learns how large the stock's abnormal return over three trading days is after
   these shocks, depending on their context.
5. From that model we derive S⁻ and S⁺ (reaction to a standard bad or good piece of news,
   on a fixed 0–10 scale, once tone data exists) and V, a stock-level estimate of the move
   on an extreme attention shock, shown next to what volatility alone would give.
"""
)

st.subheader("What the headline rests on: placebo tests")
ml_numbers = load_numbers("ml")
rows = placebo_rows(ml_numbers)
if rows:
    st.markdown(
        "The headline compares, per company, the mean absolute standardised abnormal return "
        "over J0 to J+2 after real attention shocks with the same measure on placebo days. "
        "Three placebos, all on training and validation years only: random dates for the same "
        "company, the real shock dates applied to a **wrong company**, and attention spikes of "
        "**celebrities** unrelated to the company. Every figure is read from the quant "
        "session's final table, not typed.")
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(placebo_reading(rows))
else:
    st.info("Placebo results: to be completed.")

st.subheader("How to read V")
st.markdown(v_reading(meta))
st.markdown(
    "The **volatility benchmark** predicts the size of the reaction from the stock's volatility "
    "before the shock and nothing else, fitted on the training years only and put on the same "
    "scale as V. The **gap** is V minus this benchmark; its interval uses the same bootstrap "
    "resamples on both sides. When it contains zero, V says nothing more than volatility. "
    "Abnormal returns standardised by volatility were also tried: they did not remove the link, "
    "so they are not published."
)

st.subheader("Pipeline")
st.graphviz_chart(
    """
digraph {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style=rounded, color="#7A1F2B", fontcolor="#1A1718", fontname="Helvetica"];
  edge [color="#6F6869"];
  wiki [label="Wikipedia views"]; news [label="Press (GDELT)"];
  prices [label="Prices, indices, VIX"]; earn [label="Earnings dates"];
  panel [label="Daily panel"]; events [label="Attention shocks\\n+ abnormal returns"];
  tone [label="Tone (FinBERT)"]; model [label="ML models"];
  scores [label="S⁻, S⁺, V"]; app [label="This app"];
  wiki -> panel; news -> panel; prices -> panel; earn -> panel;
  panel -> events; tone -> model; events -> model; model -> scores; scores -> app;
}
"""
)

st.subheader("Full documentation")
st.caption("How we sorted, split and interpreted the data. Every figure is filled from the "
           "pipeline's own numbers; anything not written yet says \"to be completed\".")
for tab, (name, area, _label) in zip(st.tabs([f[2] for f in FILES]), FILES, strict=True):
    with tab:
        text, missing = load_doc(name, area)
        if text is None:
            st.info("This part is to be completed.")
            continue
        if missing:
            st.caption(f"{missing} figures of this part are still to be completed.")
        st.markdown(text)

st.subheader("Sources")
st.markdown(
    """
- Wikipedia pageviews (Wikimedia REST API), English and local language.
- GDELT news coverage and tone.
- Daily prices and indices (Yahoo Finance), VIX.
- Earnings dates from SEC EDGAR filings (US) and company calendars (Europe).
- Mandates (who held which role, when) from Wikidata, checked by hand.
"""
)

if meta:
    st.caption(f"Data origin: {meta.get('source', 'unknown')} · exported "
               f"{meta.get('exported_at', 'unknown')}.")
st.caption("Research project by ESILV students. Not investment advice.")
html_block(footer_html())
