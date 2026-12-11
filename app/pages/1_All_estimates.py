"""All estimates, in alphabetical order: V, its volatility benchmark and the gap (§12.2).

No ranking of persons (user choice of 2026-12-02).
"""

from __future__ import annotations

import streamlit as st
from common import (
    cached_meta,
    fmt_gap,
    fmt_score,
    fmt_v,
    gap_reading,
    load_all,
    page_header,
    v_reading,
)
from ui import fullscreen_toggle

st.set_page_config(page_title="All estimates · Key-Person Risk Radar", layout="wide",
                   initial_sidebar_state="collapsed")
page_header("All estimates", "Every company and tracked leader, in alphabetical order.")
st.info(v_reading(cached_meta()))

data = load_all()
scores = data["scores_named"]

f_year, f_region, f_sector, f_role = st.columns([1, 2, 2, 2])
year = f_year.selectbox("Year", sorted(scores["year"].unique(), reverse=True))
regions = f_region.multiselect("Region", sorted(scores["region"].dropna().unique()))
sectors = f_sector.multiselect("Sector", sorted(scores["sector"].dropna().unique()))
roles = f_role.multiselect("Role", sorted(scores["role"].dropna().unique()))

view = scores[scores["year"] == year]
for column, chosen in (("region", regions), ("sector", sectors), ("role", roles)):
    if chosen:
        view = view[view[column].isin(chosen)]
view = view.sort_values(["company_name", "person_name"]).reset_index(drop=True)

if view.empty:
    st.info("No company matches these filters.")
    st.stop()

has_s = scores["s_minus"].notna().any()
rows = list(view.itertuples())
table = view[["company_name", "person_name", "role", "region", "sector"]].assign(
    v=[fmt_v(r.v_pct, r.v_lo, r.v_hi) for r in rows],
    benchmark=[fmt_v(r.bench_pct, r.bench_lo, r.bench_hi) for r in rows],
    gap=[fmt_gap(r.gap_pct, r.gap_lo, r.gap_hi) for r in rows],
    reading=[gap_reading(r.gap_lo, r.gap_hi) for r in rows],
)
if has_s:
    table = table.assign(s_minus=[fmt_score(r.s_minus) for r in rows],
                         s_plus=[fmt_score(r.s_plus) for r in rows])
full = fullscreen_toggle("est_full")
with st.container(key="est_full_area"):
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        **({"height": 1200} if full else {}),
        column_config={
            "company_name": "Company", "person_name": "Tracked leader",
            "v": "V, stock-level", "benchmark": "Volatility alone",
            "gap": "Gap", "reading": "Reading of the gap", "s_minus": "S⁻", "s_plus": "S⁺",
        },
    )
if has_s:
    st.caption("S⁻ and S⁺ are on a fixed 0–10 scale (same meaning every year).")
else:
    st.caption("S⁻ and S⁺ are not estimable: the press tone (GDELT) starts in 2022, after the "
               "years the models learn from (2015–2021).")
