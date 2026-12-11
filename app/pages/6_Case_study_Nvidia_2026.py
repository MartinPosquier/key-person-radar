"""Case study, Nvidia 2026: Jensen Huang's November crisis, day by day (dossier §11.6, §12.2).

Reads app/data/case_study.json, written by the export (kpr.scores.case_study) from the
hand-sourced events of config/case_nvidia_events.csv (quant, Q12) and data's 2026 prices.
"""

from __future__ import annotations

import streamlit as st
from case_view import (
    ILLUSTRATION,
    events_table,
    highlights,
    is_timeline_case,
    timeline_figure,
)
from common import cached_case_study, page_header
from ui import card_grid, esc, html_block

st.set_page_config(page_title="Case study · Key-Person Risk Radar", layout="wide",
                   initial_sidebar_state="collapsed")
page_header("Case study: Nvidia 2026",
            "Jensen Huang's November 2026 crisis, day by day, outside the study period.")

case = cached_case_study()
if not is_timeline_case(case):
    st.info("This case study is being written. It will be published with the final results.")
    st.stop()

st.warning(ILLUSTRATION, icon="⚠️")
st.subheader(case["title"])
st.markdown(
    "Each marker is a dated event: the **crisis** around Huang himself, a **control** (the "
    "earnings call hosted without him) and **competing news** that is not a Huang statement. "
    "The number above it is Nvidia's abnormal return on the reaction day, net of the market. "
    "Below, the share price over the same days. Hover a marker for the details.")
html_block(card_grid(highlights(case)))
st.plotly_chart(timeline_figure(case), width="stretch")

ref = esc(case["reference"])
lo, hi = case.get("estimation_window", [-250, -30])
st.caption(
    f"Abnormal return: Nvidia's return minus what the market model expects from {ref} "
    f"(equal-weight S&P 500, where Nvidia weighs about 0.2 % rather than about 10 %), fitted "
    f"on sessions {lo} to {hi} before each date. The reaction day is the same day before "
    "16:00 New York time, else the next session. An open marker (≈) means the date is "
    "approximate. Shaded: the days Huang was away as CEO.")

st.subheader("The events")
st.dataframe(
    events_table(case), hide_index=True, width="stretch",
    column_config={
        "Abnormal return (%)": st.column_config.NumberColumn(format="%+.1f"),
        "Raw return (%)": st.column_config.NumberColumn(format="%+.1f"),
        "Source": st.column_config.LinkColumn(display_text="link", width="small"),
    })
by_day: dict[str, list[str]] = {}
for e in case["events"]:
    if e["same_day_as"]:
        by_day.setdefault(e["session"], []).append(f"“{e['event']}”")
for day, names in by_day.items():
    st.caption(f"{' and '.join(names)} share the reaction day {day}: their effects cannot be "
               "separated, so the same abnormal return is shown for each.")

st.subheader("What the model said")
st.markdown(esc(case["verdict"]))

st.subheader("How to read this page")
st.markdown(f"**{esc(ILLUSTRATION)}** The large moves of these weeks are consistent with "
            "the idea that a key person matters to the share price, but one stock cannot "
            "tell a key-person effect from the news that came with it (a probe, earnings, a "
            "delayed filing). The project's evidence is the comparison over all leaders, "
            "reported on the Home page; this page only shows what such an event looks like.")
