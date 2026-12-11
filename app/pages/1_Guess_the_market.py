"""Guess the market: five real attention shocks, bet on the stock against the market.

Logic in app/quiz.py. Only kept shocks of the train and validation years (test years are
hidden by common.load_all). The answer is the abnormal return J0 to J+2, net of the market.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
from common import (
    cached_headlines,
    fmt_pct,
    headlines_for,
    load_all,
    page_header,
    shock_context,
    shock_window,
)
from quiz import (
    CHOICES,
    answer,
    finished,
    new_quiz,
    next_round,
    quiz_pool,
    score,
    truth,
    verdict,
)
from ui import card_grid, esc, html_block, portrait

st.set_page_config(page_title="Guess the market · Key-Person Risk Radar", layout="wide",
                   initial_sidebar_state="collapsed")
data = load_all()
pool = quiz_pool(data["events"], data["entities"])

page_header("Guess the market",
            "A leader's Wikipedia page just exploded. Did the stock then beat the market or "
            "lag it over the next three sessions? Five real shocks, one bet each.")

if pool.empty:
    st.info("No usable shock in the data yet.")
    st.stop()


def start() -> None:
    st.session_state["quiz"] = new_quiz(pool)


def bet(choice: str) -> None:
    answer(st.session_state["quiz"], pool, choice)


def go_next() -> None:
    next_round(st.session_state["quiz"])


quiz = st.session_state.get("quiz")
if quiz is not None and any(i not in pool.index for i in quiz["rounds"]):
    quiz = st.session_state["quiz"] = None  # data changed since the game started

if quiz is None:
    _, mid, _ = st.columns([1, 2, 1])
    with mid:
        html_block('<div class="kpr-card" style="height:auto;text-align:center">'
                   '<div class="tag">How it works</div>'
                   "<p>You see one real attention shock: who, when, how far the page views "
                   "jumped, and the headline of the day when we have it. You bet on the stock. "
                   "Then the chart and the real abnormal return are revealed.</p></div>")
        st.button("Start a game", key="quiz_start", type="primary", on_click=start,
                  width="stretch")
    st.stop()

if finished(quiz):
    points, n = score(quiz, pool), len(quiz["rounds"])
    history = st.session_state.setdefault("quiz_history", [])
    if quiz.get("saved") is None:  # count each finished game once
        history.append(points)
        quiz["saved"] = True
    previous = history[-2] if len(history) > 1 else None
    if previous is None:
        trend = "Your first game. Play again to beat it."
    elif points > previous:
        trend = f"Better than your last game ({previous} / {n})."
    elif points < previous:
        trend = f"Your last game was better ({previous} / {n})."
    else:
        trend = f"Same as your last game ({previous} / {n})."
    html_block(card_grid([
        ("Your score", f"{points} / {n}", verdict(points, n)),
        ("Compared with last time", f"{points - previous:+d}" if previous is not None else "–",
         trend),
        ("Best of this session", f"{max(history)} / {n}",
         f"{len(history)} game{'s' if len(history) > 1 else ''} played"),
    ]))
    _, mid, _ = st.columns([1, 1, 1])
    mid.button("Play again", key="quiz_again", type="primary", on_click=start, width="stretch")
    st.stop()

# ---- one round ----------------------------------------------------------------------------------

step = quiz["step"]
ev = pool.loc[quiz["rounds"][step]]
answered = len(quiz["answers"]) > step
ctx = shock_context(ev, data["daily"])
news = headlines_for(cached_headlines(), ev["person_id"], ev["j0"], limit=1)

dots = " ".join("<span class='on'>●</span>" if i == step else "●"
                for i in range(len(quiz["rounds"])))
html_block(f'<div class="kpr-dots">{dots}<br>Round {step + 1} of {len(quiz["rounds"])}</div>')

photo_col, info_col = st.columns([1, 2.4], gap="large")
with photo_col:
    html_block(f'<div class="kpr-hero-portrait">'
               f'{portrait(ev["person_name"], ev["person_id"])}</div>')
with info_col:
    views_x = ctx.get("views_x", float("nan"))
    jump = (f"{views_x:.0f}× their usual level" if views_x == views_x and views_x > 1
            else f"{ev['z_wiki']:.1f} standard deviations above normal")
    headline = (f"“{esc(news['title'].iloc[0])}” · {esc(news['source'].iloc[0])}"
                if len(news) else "No headline is available for this day.")
    html_block(
        f'<h2 style="border:none;margin-top:0 !important;padding-top:0 !important">'
        f'{esc(ev["person_name"])}</h2>'
        f'<div class="kpr-hero-meta">{esc(ev["company_name"])} · '
        f'{ev["j0"]:%d %B %Y}</div>'
        f'<div class="kpr-card" style="height:auto"><div class="label">Wikipedia views that day'
        f'</div><div class="value">{esc(jump)}</div><div class="sub">{headline}</div></div>'
    )
    if not answered:
        html_block('<p style="margin-top:18px">Over the next three sessions, the stock…</p>')
        up, down = st.columns(2)
        up.button(CHOICES["up"], key="bet_up", on_click=bet, args=("up",), width="stretch",
                  type="primary")
        down.button(CHOICES["down"], key="bet_down", on_click=bet, args=("down",),
                    width="stretch", type="primary")

if answered:
    right = quiz["answers"][step] == truth(ev["car_0_2"])
    html_block(
        f'<div class="kpr-result {"ok" if right else "no"}">'
        f'<div class="mark">{"✓" if right else "✗"}</div><p><b>'
        f'{"Right" if right else "Not this time"}.</b> The abnormal return from J0 to J+2 was '
        f'{esc(fmt_pct(ev["car_0_2"]))}, so the stock '
        f'{"beat" if ev["car_0_2"] > 0 else "lagged"} the market.</p></div>')
    win = shock_window(ev, data["daily"])
    if not win.empty:
        fig = go.Figure()
        fig.add_bar(x=win["k"], y=win["views"], name="Wikipedia views", yaxis="y2",
                    marker={"color": "rgba(94,107,120,0.25)"},
                    hovertemplate="J%{x:+d}: %{y:,.0f} views<extra></extra>")
        fig.add_scatter(x=win["k"], y=win["price"], name="Stock price (J-1 = 100)",
                        mode="lines+markers", line={"color": "#7A1F2B", "width": 2.5},
                        hovertemplate="J%{x:+d}: %{y:.1f}<extra></extra>")
        fig.add_vrect(x0=-0.5, x1=2.5, fillcolor="rgba(122,31,43,0.06)", line_width=0)
        fig.update_layout(height=430, margin={"l": 10, "r": 10, "t": 40, "b": 70},
                          legend={"orientation": "h", "y": 1.12},
                          xaxis={"title": "Trading days relative to the spike (J0)", "dtick": 2},
                          yaxis={"title": "Stock price, J-1 = 100"},
                          yaxis2={"title": "Wikipedia views", "overlaying": "y",
                                  "side": "right", "showgrid": False})
        st.plotly_chart(fig, width="stretch", theme=None)
        st.caption("Shaded: J0 to J+2, the window of the bet. The abnormal return is the "
                   "stock's move net of what the market's move predicts.")
    _, mid, _ = st.columns([1, 1, 1])
    last = step + 1 == len(quiz["rounds"])
    mid.button("See my score" if last else "Next shock", key="quiz_next", type="primary",
               on_click=go_next, width="stretch")
