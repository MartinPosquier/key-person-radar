"""Shock explorer: every shock, filterable, and the mean CAR curve J-10 to J+10 (§12.2)."""

from __future__ import annotations

import plotly.express as px
import streamlit as st
from common import (
    cached_meta,
    company_label,
    gdelt_from,
    load_all,
    mean_car_curve,
    news_labels,
    page_header,
)
from shock import render_shock_sheet
from ui import fullscreen_toggle

st.set_page_config(page_title="Shock explorer · Key-Person Risk Radar", layout="wide",
                   initial_sidebar_state="collapsed")
page_header("Shock explorer", "Every attention shock we detected, and how stocks moved.")

data = load_all()
ent = data["entities"]
names = ent.drop_duplicates("person_id").set_index("person_id")["person_name"]
companies = ent.drop_duplicates("company_id").set_index("company_id")["company_name"]
events = data["events"][~data["events"]["excluded"]].copy()
events["person_name"] = events["person_id"].map(names).fillna(events["person_id"])
events["company"] = [company_label(companies.get(c, c), c) for c in events["company_id"]]

start = gdelt_from(cached_meta())
events["news"] = news_labels(events, start)
kinds = [k for k in ("Bad news", "Good news", "Neutral news", "No tone", "no GDELT data")
         if (events["news"] == k).any()]
f_sign, f_person, f_firm = st.columns(3) if len(kinds) > 1 else (None, *st.columns(2))
picked_kinds = (f_sign.multiselect(
    "Type of news", kinds, default=kinds,
    help=(f"Sign from the GDELT tone, from {start:%Y} on" if start is not None else None))
    if len(kinds) > 1 else kinds)
comp_name = events["company_id"].map(lambda c: companies.get(c, c))
events["person_pick"] = events["person_name"] + " (" + comp_name + ")"
leaders_of = events.groupby("company_id")["person_name"].apply(
    lambda s: ", ".join(sorted(set(s))))
events["company_pick"] = comp_name + " (" + events["company_id"].map(leaders_of) + ")"
persons = f_person.multiselect("Person", sorted(events["person_pick"].unique()),
                               help="Type a name or a company.")
firms = f_firm.multiselect("Company", sorted(events["company_pick"].unique()),
                           help="Type a company or one of its leaders.")
view = events[events["news"].isin(picked_kinds)]
if persons:
    view = view[view["person_pick"].isin(persons)]
if firms:
    view = view[view["company_pick"].isin(firms)]

st.subheader("Mean cumulative abnormal return around the shock")
curve = mean_car_curve(view, data["daily"])
if curve.empty:
    st.info("Not enough daily data around the selected shocks.")
else:
    fig = px.line(
        curve, x="k", y="car", color="sign", markers=True, hover_data={"n": True},
        color_discrete_map={"negative": "#B42318", "neutral": "#9A9394",
                            "positive": "#2F6B4F"},
        labels={"k": "Trading days relative to the shock (J0)",
                "car": "Mean cumulative abnormal return", "n": "shocks"},
    )
    fig.add_vline(x=0, line_dash="dash", line_color="grey")
    fig.update_traces(hovertemplate="%{fullData.name}: %{y:+.2%} "
                                    "(%{customdata[0]} shocks)<extra></extra>")
    fig.update_layout(hovermode="x unified", legend_title_text="News")
    fig.update_yaxes(tickformat=".1%")
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption("Curves by type of news are descriptive (signs come mostly from the GDELT tone "
               "of 2022–2023): they are not an estimated effect of good or bad news.")
    st.caption("Cumulated from J-10. A drift before J0 would signal that the news leaked or "
               "was anticipated; the reaction window used by the model is J0 to J+2.")

st.subheader(f"{len(view):,} shocks")
st.caption("Click a row to see what happened around that shock, and what the news said "
           "(sign, GDELT tone and article links; GDELT starts in 2022)." if start is not None
           else "Click a row to see what happened around that shock.")
table = view.sort_values("j0", ascending=False).reset_index(drop=True)
shown = table[["j0", "person_name", "company", "news", "tone_rel", "z_wiki", "car_0_2"]].copy()
shown["car_0_2"] = shown["car_0_2"] * 100
if shown["tone_rel"].isna().all():
    shown = shown.drop(columns=["tone_rel"])
full = fullscreen_toggle("shock_full")
with st.container(key="shock_full_area"):
    picked = st.dataframe(
        shown,
        hide_index=True,
        width="stretch",
        **({"height": 1200} if full else {}),
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "j0": st.column_config.DateColumn("Date (J0)"),
            "person_name": "Person",
            "company": "Company",
            "news": st.column_config.TextColumn(
                "News", help="Good or bad news from the GDELT tone; \"no GDELT data\" before "
                "GDELT's coverage starts"),
            "tone_rel": st.column_config.NumberColumn(
                "Tone", format="%+.2f",
                help="GDELT tone that day minus the person's 90-day mean"),
            "z_wiki": st.column_config.NumberColumn(
                "Attention z", format="%.1f",
                help="Standard deviations above the usual Wikipedia views"),
            "car_0_2": st.column_config.NumberColumn(
                "Abnormal return J0–J+2 (%)", format="%+.1f", help="Net of the market"),
        },
    )
rows = picked.selection.rows if picked is not None else []
if rows:
    ev = table.iloc[rows[0]]
    render_shock_sheet(ev, data["daily"], ev["person_name"],
                       companies.get(ev["company_id"], ev["company_id"]))
