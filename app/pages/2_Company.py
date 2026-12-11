"""Company profile: stock-level V, its volatility benchmark, yearly history (§12.2, §3.7)."""

from __future__ import annotations

import plotly.express as px
import streamlit as st
from common import (
    cached_meta,
    company_dependence,
    fmt_gap,
    fmt_score,
    fmt_v,
    gap_reading,
    load_all,
    page_header,
    v_reading,
)
from ui import avatar, card_grid, esc, html_block, image_uri

st.set_page_config(page_title="Company · Key-Person Risk Radar", layout="wide",
                   initial_sidebar_state="collapsed")
data = load_all()
scores = data["scores_named"]

companies = (
    scores[["company_id", "company_name"]].drop_duplicates().sort_values("company_name")
)
names = dict(zip(companies["company_id"], companies["company_name"], strict=True))
from_link = st.query_params.get("company")  # link of the home carousel, Companies view
if from_link in names:
    st.session_state["company_pick"] = from_link
    del st.query_params["company"]
head = st.container()
pick_col, _ = st.columns([1, 2])
leaders_of = (scores.drop_duplicates(["company_id", "person_id"])
              .groupby("company_id")["person_name"].apply(lambda s: ", ".join(sorted(s))))
company_id = pick_col.selectbox(
    "Company", list(names), key="company_pick",
    format_func=lambda c: f"{names[c]} ({leaders_of.get(c, '')})",
    help="Type a company or one of its leaders.")
logo_uri = image_uri("logos", company_id)
with head:
    page_header(names[company_id], "How the stock reacts to attention on its leaders.",
                aside=(f'<div class="kpr-co-logo"><img src="{logo_uri}" '
                       f'alt="{esc(names[company_id])}"></div>') if logo_uri else None)
st.info(v_reading(cached_meta()))

rows = scores[scores["company_id"] == company_id].sort_values(["year", "person_name"])
dep = company_dependence(rows).sort_values("year")
last = dep.iloc[-1]

latest = rows[rows["year"] == rows["year"].max()]
ref = latest.loc[latest["v_pct"].idxmax()]  # one row for V, benchmark and gap


def big_pct(value) -> str:
    return "n/a" if value != value else f"{value:.1f}%"


def interval_txt(lo, hi, fmt="{:.1f}–{:.1f}%") -> str:
    return "interval n/a" if lo != lo or hi != hi else "90% interval " + fmt.format(lo, hi)


html_block(card_grid([
    (f"V, stock-level estimate ({last.year})", big_pct(ref.v_pct),
     f"Estimate · {interval_txt(ref.v_lo, ref.v_hi)} · largest over the tracked leaders"),
    ("Volatility alone", big_pct(ref.bench_pct),
     f"Estimate · {interval_txt(ref.bench_lo, ref.bench_hi)}"),
    ("Gap V − volatility alone",
     "n/a" if ref.gap_pct != ref.gap_pct else f"{ref.gap_pct:+.1f} pts",
     f"{interval_txt(ref.gap_lo, ref.gap_hi, '{:+.1f} to {:+.1f} pts')} · "
     f"{gap_reading(ref.gap_lo, ref.gap_hi)}"),
]))

st.subheader("By tracked leader, latest year")
leaders = []
for r in latest.itertuples():
    badge = (' <span class="kpr-pill amber">low confidence</span>' if r.low_confidence else "")
    leaders.append(
        '<div class="kpr-card kpr-leader">'
        f"{avatar(r.person_name, 64, centered=False, person_id=r.person_id)}<div>"
        f'<div class="name">{esc(r.person_name)}</div>'
        f'<div class="role">{esc(r.role)}{", founder" if r.founder else ""}</div>'
        f'<div class="line">V (stock-level) {esc(fmt_v(r.v_pct, r.v_lo, r.v_hi))}</div>'
        f'<div class="line kpr-muted">Gap to volatility alone '
        f"{esc(fmt_gap(r.gap_pct, r.gap_lo, r.gap_hi))} · S⁻ {esc(fmt_score(r.s_minus))}, "
        f"S⁺ {esc(fmt_score(r.s_plus))}{badge}</div></div></div>"
    )
html_block(f'<div class="kpr-leaders">{"".join(leaders)}</div>')

st.subheader("Yearly scores")
metric = st.radio("Indicator", ["s_minus", "s_plus", "v_pct"], horizontal=True,
                  format_func={"s_minus": "S⁻", "s_plus": "S⁺", "v_pct": "V %"}.get)
fig = px.line(rows, x="year", y=metric, color="person_name", markers=True,
              labels={"year": "Year", metric: metric.replace("_", " "),
                      "person_name": "Person"})
for r in rows[rows["succession_flag"]].itertuples():
    fig.add_vline(x=r.year, line_dash="dash", line_color="grey")
    fig.add_annotation(x=r.year, y=1, yref="paper", text=f"succession: {r.person_name}",
                       showarrow=False, yanchor="bottom")
fig.update_xaxes(dtick=1)
st.plotly_chart(fig, width="stretch", theme=None)
st.caption("Dashed lines mark a succession: the new person's score restarts from the "
           "average of their peer group, with no inheritance and no yearly cap (dossier §3.4).")
