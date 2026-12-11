"""Owner: ml session. Leader grid page: questions, filtering, game (app/grid.py) and the page."""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

APP_DIR = Path(__file__).resolve().parents[2] / "app"
sys.path.insert(0, str(APP_DIR))

import common  # noqa: E402
import grid  # noqa: E402
import names  # noqa: E402

PAGE = str(APP_DIR / "pages" / "1_Leader_grid.py")


@pytest.fixture(scope="module")
def leaders() -> pd.DataFrame:
    frames = common.hide_test_rows({n: common.load_frame(n) for n in common.APP_FILES},
                                   common.load_meta())
    scores = common.scores_with_names(frames["scores"], frames["entities"], frames["benchmark"])
    return grid.leader_table(scores, frames["events"])


def test_one_tile_per_leader_in_surname_order(leaders):
    assert len(leaders) == leaders["person_id"].nunique() == 64  # with Armstrong, Pouyanne
    keys = leaders["person_name"].map(names.surname_key).tolist()
    assert keys == sorted(keys)
    assert leaders["person_name"].iloc[0] == "Brian Armstrong"  # Armstrong < Arnault
    assert not leaders["person_name"].str.contains(r"\(").any()  # suffixes cleaned


def test_questions_never_use_v(leaders):
    assert len(grid.QUESTIONS) == 15
    for col in leaders.columns:
        assert not re.match(r"^(v_|bench|gap|pi_|s_minus|s_plus)", col), col
    for q in grid.QUESTIONS:
        assert not re.search(r"\bV\b|value|score", q.text), q.text


def test_answers_follow_the_definitions(leaders):
    by_id = leaders.set_index("person_id")
    assert by_id.loc["marc_benioff", "q_software"] and by_id.loc["marc_benioff", "q_founder"]
    assert by_id.loc["bernard_arnault", "q_europe"] and not by_id.loc["jensen_huang", "q_europe"]
    assert by_id.loc["jensen_huang", "q_tech"] and not by_id.loc["jamie_dimon", "q_tech"]
    assert not by_id.loc["larry_page", "q_ceo_or_chair"]  # role "other"
    assert by_id.loc["larry_ellison", "q_ceo_or_chair"]  # chair
    assert (leaders["q_shocks"] == (leaders["n_shocks"] >= grid.MIN_SHOCKS)).all()
    median = leaders["vol_ann"].median()
    assert (leaders["q_volatile"] == (leaders["vol_ann"] > median)).all()
    assert by_id.loc["jamie_dimon", "q_finance"] and by_id.loc["jensen_huang", "q_chips"]
    assert by_id.loc["larry_page", "q_shared"] and by_id.loc["bernard_arnault", "q_consumer"]
    assert by_id.loc["elon_musk", "q_cars"] and not by_id.loc["bernard_arnault", "q_us"]
    assert leaders["q_volatile"].sum() == 32  # half of 64, no tie at the median


def test_remaining_combines_answers_and_ruled_out(leaders):
    left = grid.remaining(leaders, {"founder": True, "software": True, "europe": None})
    assert set(leaders.loc[left, "person_name"]) == {
        "Marc Benioff", "Larry Ellison", "Alex Karp", "Tobias Lütke", "Michael J. Saylor",
        "Peter Thiel"}
    left = grid.remaining(leaders, {"founder": True, "software": True}, ["peter_thiel"])
    assert int(left.sum()) == 5
    assert grid.remaining(leaders, {}).all()
    assert grid.remain_text(5, 62) == "5 of 62 remain"


def test_game_keeps_the_mystery_leader_and_counts_questions(leaders):
    game = grid.new_game(leaders, random.Random(3))
    assert game["mystery"] in set(leaders["person_id"]) and grid.questions_asked(game) == 0
    for q in grid.QUESTIONS:
        grid.ask(game, leaders, q.key)
    assert grid.questions_asked(game) == len(grid.QUESTIONS)
    left = grid.remaining(leaders, game["asked"])
    assert game["mystery"] in set(leaders.loc[left, "person_id"])
    other = next(p for p in leaders["person_id"] if p != game["mystery"])
    n_q = len(grid.QUESTIONS)
    assert not grid.guess(game, other) and grid.questions_asked(game) == n_q + 1
    assert not grid.guess(game, other) and grid.questions_asked(game) == n_q + 1  # counted once
    assert other not in set(leaders.loc[grid.remaining(leaders, {}, game["wrong"]), "person_id"])
    assert grid.guess(game, game["mystery"]) and game["won"]
    with pytest.raises(KeyError):
        grid.ask(game, leaders, "v_pct")


def test_new_game_draws_every_leader_eventually(leaders):
    rng = random.Random(0)
    drawn = {grid.new_game(leaders, rng)["mystery"] for _ in range(2000)}
    assert drawn == set(leaders["person_id"])


def test_tile_markup_and_states():
    row = pd.Series({"person_name": "<b>Ann Lee</b>", "company_name": "A&B"})
    markup = grid.tile_html(row, "dim")
    assert "&lt;b&gt;" in markup and "A&amp;B" in markup and 'kpr-tile dim' in markup
    assert "<img" not in markup  # no photos
    assert grid.tile_state(True, narrowed=False) == "neutral"
    assert grid.tile_state(True, narrowed=True) == "hit"
    assert grid.tile_state(False, narrowed=True) == "dim"
    assert grid.tile_state(False, narrowed=True, found=True) == "found"


def _texts(at) -> list[str]:
    return [m.value for m in at.markdown]


def test_page_filters_with_the_question_answers(leaders):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(PAGE, default_timeout=60).run()
    assert not at.exception
    n = len(leaders)
    both = int((leaders["q_founder"] & leaders["q_software"]).sum())
    assert 0 < both < n
    assert any(f"{n} of {n} remain" in t for t in _texts(at))
    assert sum(t.startswith("<div class=\"kpr-tile ") for t in _texts(at)) == n
    at.session_state["q_founder"] = "Yes"
    at.session_state["q_software"] = "Yes"
    at.run()
    assert any(f"{both} of {n} remain" in t for t in _texts(at))
    assert sum(t.startswith("<div class=\"kpr-tile dim") for t in _texts(at)) == n - both
    at.button(key="grid_reset").click().run()
    assert any(f"{n} of {n} remain" in t for t in _texts(at))
