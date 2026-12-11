"""Person profile (Figma mockup): V, its volatility benchmark and the gap, S⁻ / S⁺, and the
list of shocks (dossier §12.2)."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from common import (
    cached_headlines,
    cached_meta,
    company_label,
    confidence_badge,
    fmt_gap,
    fmt_score,
    gap_reading,
    gdelt_from,
    headlines_for,
    load_all,
    news_labels,
    page_header,
    plain_reading,
    v_reading,
)
from shock import render_shock_sheet, shock_label
from ui import card, esc, html_block, pill, portrait


def fmt_pct(value) -> str:
    return "n/a" if value != value else f"{value:.1f}%"

st.set_page_config(page_title="Person · Key-Person Risk Radar", layout="wide",
                   initial_sidebar_state="collapsed")
data = load_all()
scores = data["scores_named"]
events = data["events"]

persons = scores[["person_id", "person_name"]].drop_duplicates().sort_values("person_name")
names = dict(zip(persons["person_id"], persons["person_name"], strict=True))
from_link = st.query_params.get("person")  # link of the home carousel
if from_link in names:
    st.session_state["person_id"] = from_link
    st.session_state.pop("person_pick", None)
    del st.query_params["person"]
chosen = st.session_state.get("person_id")  # set by the search, the grid or the link
default_id = chosen if chosen in names else ("jensen_huang" if "jensen_huang" in names
                                             else next(iter(names)))
head = st.container()
pick_person, pick_year, _ = st.columns([2, 1, 3])
latest_co = scores.sort_values("year").drop_duplicates("person_id", keep="last")
works_at = dict(zip(latest_co["person_id"], latest_co["company_name"], strict=True))
person_id = pick_person.selectbox(
    "Person", list(names), index=list(names).index(default_id), key="person_pick",
    format_func=lambda p: f"{names[p]} ({works_at.get(p, '')})",
    help="Type a name or a company.")
st.session_state["person_id"] = person_id

rows = scores[scores["person_id"] == person_id].sort_values("year")
year = pick_year.selectbox("Year", rows["year"].tolist()[::-1], key="person_year")
r = rows[rows["year"] == year].iloc[0]
meta = cached_meta()
calib = meta.get("v_calibration", {})

# n_events counts the signed shocks (with a measured tone) behind S- / S+; show the total too.
window = (year - 2, year)
mine_window = events[(events["person_id"] == person_id) & ~events["excluded"]
                     & events["j0"].dt.year.between(*window)]
n_total, n_signed = len(mine_window), int(r.n_events)
badge = (pill(f"Low confidence: {n_signed} signed shocks", "amber")
         if confidence_badge(n_signed) else "")


def interval(lo, hi, unit="%") -> str:
    if lo != lo or hi != hi:
        return "interval n/a"
    return f"90% interval {lo:.1f}–{hi:.1f}{unit}"


calib_txt = (f"Calibrated on {calib['departures']} departures"
             if calib.get("departures") is not None else "")
vol_txt = ("" if "vol_ann" not in r.index or r.vol_ann != r.vol_ann
           else f" · annual volatility {100 * r.vol_ann:.0f}%")
gap_txt = gap_reading(r.gap_lo, r.gap_hi).replace(
    "not distinguishable from volatility alone", "not distinguishable from zero")
cards = [
    ("V · stock-level estimate", fmt_pct(r.v_pct),
     f"{interval(r.v_lo, r.v_hi)} · {calib_txt}", "teal"),
    ("Benchmark · volatility only", fmt_pct(r.bench_pct),
     f"{interval(r.bench_lo, r.bench_hi)}{vol_txt}", "amber"),
    ("Gap V − benchmark", fmt_gap(r.gap_pct, float("nan"), float("nan")),
     f"interval {r.gap_lo:+.1f} to {r.gap_hi:+.1f} pts · {gap_txt}"
     if r.gap_lo == r.gap_lo else gap_txt, ""),
]

with head:
    page_header(names[person_id])
    photo_col, info_col = st.columns([1, 2.4], gap="large")
    with photo_col:
        html_block(f'<div class="kpr-hero-portrait">{portrait(r.person_name, person_id)}</div>')
    with info_col:
        html_block(
            f'<div class="kpr-hero-meta">{esc(r.role)} of '
            f'{esc(company_label(r.company_name, r.company_id))} · {esc(r.sector)} · '
            f'{esc(r.region)} · {year} · {n_total} shocks in {window[0]}–{window[1]}'
            f'{"<br>" + badge if badge else ""}</div>'
            '<div class="kpr-hero-cards">'
            + "".join(card(label, value, sub, kind) for label, value, sub, kind in cards)
            + "</div>"
        )
        mine_all = events[(events["person_id"] == person_id) & ~events["excluded"]]
        reading = plain_reading(r.person_name, r.company_name, mine_all, data["daily"],
                                r.company_id)
        html_block('<div class="kpr-card" style="margin-top:14px;height:auto">'
                   f'<div class="tag">In plain words</div><p>{esc(reading)}</p></div>')

with st.expander("How to read the numbers on this page"):
    st.markdown(
        "- **Abnormal return**: how much the stock moved beyond what the whole market's move "
        "predicts for it. 0% means the stock did exactly what the market did.\n"
        "- **Attention spike (shock)**: a day when this person's Wikipedia page gets far more "
        "views than usual (more than 3 standard deviations above the previous 60 days).\n"
        "- **V**: how much the stock would move on an extreme spike, in % of market value. It "
        "is an estimate for the stock, not the worth of the person.\n"
        "- **Benchmark**: the same estimate built from the stock's volatility alone. When V is "
        "close to it, the person adds nothing measurable beyond volatility.\n"
        "- **S⁻ / S⁺**: sensitivity to bad and good news (0–10). They need the tone of the "
        "press in the years the models learn from (2015–2021); GDELT tone starts in 2022.")
st.info(v_reading(meta))

ivals = [("V", r.v_pct, r.v_lo, r.v_hi, "#7A1F2B"),
         ("Benchmark", r.bench_pct, r.bench_lo, r.bench_hi, "#5E6B78")]
fig = go.Figure()
for label, mid, lo, hi, color in ivals:
    if mid != mid:
        continue
    fig.add_trace(go.Scatter(
        x=[mid], y=[label], mode="markers", marker={"size": 14, "color": color},
        error_x={"type": "data", "symmetric": False, "color": color, "thickness": 6,
                 "array": [max(hi - mid, 0)] if hi == hi else [0],
                 "arrayminus": [max(mid - lo, 0)] if lo == lo else [0]},
        name=label, hovertemplate=f"{label} %{{x:.1f}}%<extra></extra>"))
fig.update_layout(height=200, showlegend=False, xaxis_title="% of market value (estimate)",
                  margin={"l": 10, "r": 10, "t": 10, "b": 40})
st.plotly_chart(fig, width="stretch", theme=None)

if r.s_minus != r.s_minus and r.s_plus != r.s_plus:
    st.caption("Sensitivity to bad and good news (S⁻ / S⁺) is not estimable: the press tone "
               "(GDELT) starts in 2022, after the years the models learn from (2015–2021).")
else:
    s_cards = []
    for label, value, lo, hi in (("S⁻ · bad news", r.s_minus, r.s_minus_lo, r.s_minus_hi),
                                 ("S⁺ · good news", r.s_plus, r.s_plus_lo, r.s_plus_hi)):
        if value != value:
            s_cards.append((label, "n/a", "Not estimable: no press tone before 2022."))
        else:
            s_cards.append((label, fmt_score(value), f"interval {lo:.1f}–{hi:.1f}"))
    for col, (label, value, sub) in zip(st.columns(2), s_cards, strict=True):
        with col:
            html_block(card(label, value, sub))

mine = events[(events["person_id"] == person_id) & ~events["excluded"]].sort_values("j0")
if mine.empty:
    st.info("No usable shock for this person.")
    st.stop()

if mine["tone_rel"].notna().any():
    st.subheader("Abnormal return against tone")
fig = px.scatter(
    mine, x="tone_rel", y="car_0_2", color="sign",
    color_discrete_map={"negative": "#B42318", "neutral": "#9A9394", "positive": "#2F6B4F"},
    hover_data={"j0": "|%Y-%m-%d", "z_wiki": ":.1f"},
    labels={"tone_rel": "Tone relative to this person's usual press",
            "car_0_2": "Abnormal return J0 to J+2"},
)
fig.update_yaxes(tickformat=".1%")
if mine["tone_rel"].notna().any():
    st.plotly_chart(fig, width="stretch", theme=None)

st.subheader("Timeline of shocks")
news = cached_headlines()


def first_headline(day) -> str:
    """The day's headline, or the outlet of its first GDELT link (no title, MR3)."""
    rows = headlines_for(news, person_id, day, limit=1)
    if not len(rows):
        return "no headline available for this day"
    row = rows.iloc[0]
    return row["title"] or f"article on {row['source']} (link in the shock sheet below)"


timeline = mine.assign(headline=[first_headline(d) for d in mine["j0"]])
fig = px.scatter(timeline, x="j0", y="car_0_2", color="sign",
                 size=timeline["z_wiki"].clip(lower=1),
                 color_discrete_map={"negative": "#B42318", "neutral": "#9A9394",
                                     "positive": "#2F6B4F"},
                 hover_data={"j0": "|%d %b %Y", "z_wiki": ":.1f", "car_0_2": ":.1%",
                             "headline": True, "sign": False},
                 labels={"j0": "Date", "car_0_2": "Abnormal return J0 to J+2",
                         "z_wiki": "Attention z", "headline": "Headline"})
fig.add_hline(y=0, line_color="grey")
fig.update_yaxes(tickformat=".1%")
st.plotly_chart(fig, width="stretch", theme=None)
st.caption("Hover a point for the date, the size of the attention spike and the day's "
           "headline when one is available.")

st.subheader("What happened around a shock")
by_attention = mine.sort_values("z_wiki", ascending=False).reset_index(drop=True)
labels = {i: shock_label(ev, r.company_name) for i, ev in by_attention.iterrows()}
pick = st.selectbox("Shock", list(labels), format_func=labels.get,
                    help="Sorted by attention, the largest spike first.")
render_shock_sheet(by_attention.loc[pick], data["daily"], r.person_name, r.company_name)

st.subheader("All shocks")
table = mine[["j0", "tone_rel", "z_wiki", "car_0_2", "car_pred", "split"]].copy()
table.insert(1, "news", news_labels(mine, gdelt_from(meta)))
table[["car_0_2", "car_pred"]] = table[["car_0_2", "car_pred"]] * 100
if table["tone_rel"].isna().all():
    table = table.drop(columns=["tone_rel"])
st.dataframe(
    table.sort_values("j0", ascending=False),
    hide_index=True,
    width="stretch",
    column_config={
        "j0": st.column_config.DateColumn("Date (J0)"),
        "news": "News",
        "tone_rel": st.column_config.NumberColumn("Tone", format="%+.2f"),
        "z_wiki": st.column_config.NumberColumn(
            "Attention z", format="%.1f",
            help="Standard deviations above the usual Wikipedia views"),
        "car_0_2": st.column_config.NumberColumn(
            "Abnormal return (%)", format="%+.1f",
            help="J0 to J+2, net of the market"),
        "car_pred": st.column_config.NumberColumn("Model prediction (%)", format="%+.1f"),
        "split": "Sample",
    },
)
st.caption(f"Abnormal return of {r.company_name}'s stock around each event, net of the "
           "market. It describes what the stock did, not what the person caused.")
