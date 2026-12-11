"""Shock sheet: what happened around one attention shock (professor's feedback of 2026-12-08).

The professor's two remarks: "on the stock chart we see the date, but not what was said" and
"we see the impact when the CEO spoke, but not the context". One sheet answers both, from the
app's precomputed files only: the price and the attention from J-10 to J+10, the abnormal
return with what came before, the part of the move the market explains, the size of the move
against the stock's usual moves, and the day's headlines when the export provides them.

Owner: ml session. Presentation only; numbers come from common.py.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
from common import (
    NO_GDELT,
    cached_headlines,
    cached_meta,
    fmt_pct,
    gdelt_from,
    headlines_for,
    news_context,
    shock_context,
    shock_day,
    shock_window,
)
from ui import card, esc, html_block


def shock_label(event, company_name: str) -> str:
    """Line used in shock pickers: date, company and the abnormal return."""
    return (f"{event['j0']:%d %b %Y} · {company_name} · "
            f"{fmt_pct(event['car_0_2'])} abnormal return")


def _times(x: float) -> str:
    return "n/a" if x != x else f"{x:.1f}×"


def render_shock_sheet(event, daily, person_name: str, company_name: str) -> None:
    """The context of one shock: cards, the J-10..J+10 chart and the headlines of the day."""
    ctx = shock_context(event, daily)
    st.markdown(f"#### {person_name} · {company_name} · {event['j0']:%A %d %B %Y}")

    ratio_sub = ("compared with the stock's usual 3-day abnormal move of "
                 f"{fmt_pct(ctx['usual'], signed=False)}" if ctx["usual"] == ctx["usual"]
                 else "not enough history to compare")
    cards = [
        ("Abnormal return, 3 days", fmt_pct(ctx["car"]),
         "J0 to J+2, after removing the market's move"),
        ("Size against usual moves", _times(ctx["ratio"]), ratio_sub),
        ("Before the spike", fmt_pct(ctx["before"]),
         "abnormal return J-5 to J-1: did the move start earlier?"),
        ("Attention that day", _times(ctx["views_x"]),
         "Wikipedia views against their usual level"),
    ]
    for col, item in zip(st.columns(4), cards, strict=True):
        with col:
            html_block(card(*item))
    if ctx["raw"] == ctx["raw"]:
        st.caption(
            f"The stock itself moved {fmt_pct(ctx['raw'])} over J0–J+2; "
            f"{fmt_pct(ctx['market'])} of that is what the market's move that week predicts "
            f"for this stock, and {fmt_pct(ctx['car'])} is left unexplained (the abnormal "
            "return). Earnings releases within one session are already excluded from the sample."
        )

    win = shock_window(event, daily)
    if win.empty:
        st.info("No daily data around this shock.")
    else:
        fig = go.Figure()
        fig.add_bar(x=win["k"], y=win["views"], name="Wikipedia views", yaxis="y2",
                    marker={"color": "rgba(94,107,120,0.25)"},
                    hovertemplate="J%{x:+d}: %{y:,.0f} views<extra></extra>")
        fig.add_scatter(x=win["k"], y=win["price"], name="Stock price (J-1 = 100)",
                        mode="lines+markers", line={"color": "#7A1F2B", "width": 2.5},
                        hovertemplate="J%{x:+d}: %{y:.1f}<extra></extra>")
        fig.add_vline(x=0, line_dash="dash", line_color="#6F6869")
        fig.add_vrect(x0=-0.5, x1=2.5, fillcolor="rgba(122,31,43,0.06)", line_width=0)
        fig.update_layout(
            height=400, margin={"l": 10, "r": 10, "t": 40, "b": 70},
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font={"color": "#1A1718"},
            legend={"orientation": "h", "y": 1.12},
            xaxis={"title": "Trading days relative to the spike (J0)", "dtick": 2},
            yaxis={"title": "Stock price, J-1 = 100"},
            yaxis2={"title": "Wikipedia views", "overlaying": "y", "side": "right",
                    "showgrid": False},
        )
        st.plotly_chart(fig, width="stretch", theme=None)
        st.caption("Shaded: the 3-day reaction window J0 to J+2. Dashed line: the spike (J0).")

    render_news(event, gdelt_from(cached_meta()))


def _short_url(url: str, width: int = 70) -> str:
    text = url.split("://", 1)[-1]
    return text if len(text) <= width else text[: width - 1] + "…"


def _titles_html(titles) -> str:
    items = [f"<li>{esc(row.title)} <span class='kpr-muted'>· {esc(row.source)}, "
             f"{row.date:%d %b %Y}</span></li>" for row in titles.itertuples()]
    return f"<ul>{''.join(items)}</ul>"


def render_news(event, start) -> None:
    """Sign, tone, the day's headlines and GDELT article links (spike day and the day before)."""
    news = news_context(event, start)
    st.markdown("**What the news said**")
    if news["label"] == NO_GDELT:
        st.caption(f"No GDELT data for this day: GDELT coverage starts on "
                   f"{start:%d %B %Y}." if start is not None else
                   "No GDELT data in this export: tone and article links are not available.")
    else:
        tone = "n/a" if news["tone"] != news["tone"] else f"{news['tone']:+.2f}"
        neg = ("n/a" if news["neg_share"] != news["neg_share"]
               else fmt_pct(news["neg_share"], signed=False, digits=0))
        n = "n/a" if news["n_articles"] != news["n_articles"] else f"{news['n_articles']:,.0f}"
        kind = {"Bad news": "amber", "Good news": "teal"}.get(news["label"], "")
        cards = [
            ("News", news["label"], news["source"] if news["label"] == "No tone"
             else f"sign from the {news['source']}", kind),
            ("Tone against usual", tone, "GDELT tone minus its 90-day mean"),
            ("Negative articles", neg, "share of the day's articles with a negative tone"),
            ("Articles that day", n, "GDELT articles naming the person"),
        ]
        for col, item in zip(st.columns(4), cards, strict=True):
            with col:
                html_block(card(*item))
        if not news["covered"]:
            st.caption(f"No GDELT data for this day (GDELT starts on {start:%d %B %Y}): the "
                       "sign comes from the day's headlines." if start is not None else
                       "No GDELT data in this export: the sign comes from the day's headlines.")

    rows = headlines_for(cached_headlines(), event["person_id"], shock_day(event), limit=40)
    is_link = rows["url"].astype(str).str.match(r"https?://", case=False)
    titles = rows[~is_link & (rows["title"].astype(str).str.strip() != "")].head(6)
    if len(titles):
        st.markdown("**Headlines on the day of the spike and the day before**")
        html_block(_titles_html(titles))
        st.caption("A sample of the titles naming the person, picked without looking at their "
                   "tone: FNSPID (up to 2023) and GDELT's article pages (from 2022).")
    elif not news["covered"]:
        st.caption("No headline about this person is available for this day.")
    if news["covered"]:
        render_links(event, rows[is_link])


def render_links(event, links) -> None:
    """GDELT article links (domain + URL + tone), or why there are none."""
    link_years = cached_meta().get("gdelt_articles", {}).get("years", [])
    if links.empty and not link_years:
        st.caption("Links to the GDELT articles are not in this version of the app yet.")
        return
    if links.empty and shock_day(event).year not in link_years:
        st.caption(f"The GDELT article links of {shock_day(event):%Y} were not kept by the "
                   "collection.")
        return
    if links.empty:
        st.caption("No GDELT article link was sampled for this person on the day of the spike "
                   "or the day before.")
        return
    items = []
    for row in links.head(10).itertuples():
        tone_txt = "" if row.tone != row.tone else f" · tone {row.tone:+.1f}"
        text = row.title or _short_url(row.url)
        items.append(f'<li><b>{esc(row.source)}</b> · <a href="{esc(row.url)}" '
                     f'target="_blank" rel="noopener noreferrer">{esc(text)}</a>'
                     f"<span class='kpr-muted'> · {row.date:%d %b %Y}{tone_txt}</span></li>")
    st.markdown("**GDELT article links**")
    html_block(f"<ul>{''.join(items)}</ul>")
    st.caption("A sample of the GDELT articles naming the person on the day of the spike and the "
               "day before (picked without looking at the tone). The tone is GDELT's own score "
               "of each article (below 0: negative wording).")
