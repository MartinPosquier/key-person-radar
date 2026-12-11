"""Leader grid: every tracked leader as a tile, and yes / no questions that dim the tiles
ruled out. The mystery-leader game was replaced by "Guess the market" (redesign of
2026-12-10); its logic stays in app/grid.py.

Questions never use V (user request of 2026-12-08); tiles are in surname order, not a ranking.
Logic in app/grid.py.
"""

from __future__ import annotations

import streamlit as st
from common import DISCLAIMER, cached_meta, load_all
from grid import (
    LIGHT_CSS,
    QUESTIONS,
    leader_table,
    remain_text,
    remaining,
    tile_html,
    tile_state,
)
from ui import apply_theme, brand_html, esc, html_block, pill

st.set_page_config(page_title="Leader grid · Key-Person Risk Radar", layout="wide",
                   initial_sidebar_state="collapsed")
data = load_all()
leaders = leader_table(data["scores_named"], data["events"])
n_total = len(leaders)
YES_NO = {"Yes": True, "No": False}


def reset_answers() -> None:
    for q in QUESTIONS:
        st.session_state[f"q_{q.key}"] = None


answers = {q.key: YES_NO.get(st.session_state.get(f"q_{q.key}")) for q in QUESTIONS}
left = remaining(leaders, answers, [])
n_left = int(left.sum())
narrowed = n_left < n_total or any(v is not None for v in answers.values())

# ---- header -------------------------------------------------------------------------------------

apply_theme()
html_block(LIGHT_CSS)  # after the main theme: extra rules for this page only
html_block(brand_html())
html_block(pill(DISCLAIMER, "amber"))
st.title("Leader grid")
st.caption(f"All {n_total} tracked leaders. Answer yes / no questions to narrow the grid "
           "down, then click a portrait to open the leader's page. Want a game? Try "
           "Guess the market in the menu.")
if cached_meta().get("demo"):
    st.info("Demo mode: synthetic persons and companies.", icon="🧪")

# ---- questions ----------------------------------------------------------------------------------

with st.container(key="grid_questions"):
    with st.container(horizontal=True, vertical_alignment="center"):
        html_block('<div class="kpr-qtitle">Questions</div>')
        st.space("stretch")
        html_block(f'<div class="kpr-remain">{esc(remain_text(n_left, n_total))}</div>')
        st.button("Reset", key="grid_reset", on_click=reset_answers, disabled=not narrowed)
    with st.container(horizontal=True, gap="small"):
        for q in QUESTIONS:
            value = answers[q.key]
            state = "on" if value is not None else "off"
            with st.container(horizontal=True, vertical_alignment="center", gap="small",
                              width="content", key=f"qchip_{q.key}_{state}"):
                st.markdown(q.text)
                st.segmented_control(q.text, list(YES_NO), key=f"q_{q.key}",
                                     label_visibility="collapsed")

# ---- grid ---------------------------------------------------------------------------------------

with st.container(key="leader_grid"):
    for i, (r, is_left) in enumerate(zip(leaders.itertuples(), left, strict=True)):
        with st.container(key=f"tile_{r.person_id}"):
            # stagger the falls a little, row by row, so they read as a wave
            html_block(tile_html(r, tile_state(bool(is_left), narrowed),
                                 delay=(i % 11) * 0.03 + (i // 11) * 0.05))
            if st.button(f"Open {r.person_name}", key=f"open_{r.person_id}"):
                st.session_state["person_id"] = r.person_id
                st.switch_page("pages/3_Person.py")

st.caption("Order is alphabetical by surname, not a ranking. Dimmed tiles are ruled out by the "
           "answers above. Questions use role, sector, region, attention shocks and stock "
           "volatility only, never V. Click a tile to open the person page.")
