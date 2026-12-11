"""Owner: ml session. Guess-the-market game (app/quiz.py)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))

import quiz  # noqa: E402


def _pool():
    events = pd.DataFrame({
        "person_id": ["a", "a", "b", "c", "d", "e", "f", "g"],
        "company_id": ["A", "A", "B", "C", "D", "E", "F", "G"],
        "j0": pd.to_datetime(["2020-01-06"] * 8),
        "car_0_2": [0.02, -0.01, 0.03, -0.02, 0.01, float("nan"), -0.04, 0.0],
        "excluded": [False, False, False, False, False, False, True, False],
    })
    entities = pd.DataFrame({"person_id": list("abcde"), "person_name": list("ABCDE"),
                             "company_id": list("ABCDE"), "company_name": list("ABCDE")})
    return quiz.quiz_pool(events, entities)


def test_pool_keeps_only_usable_shocks():
    pool = _pool()
    assert len(pool) == 5  # no NaN, no excluded, no zero move
    assert set(pool["person_name"]) == {"A", "B", "C", "D"}


def test_quiz_draws_one_shock_per_person_first():
    pool = _pool()
    game = quiz.new_quiz(pool, rounds=4, rng=random.Random(1))
    assert len(game["rounds"]) == 4
    assert pool.loc[game["rounds"], "person_id"].nunique() == 4


def test_answers_score_and_end():
    pool = _pool()
    game = quiz.new_quiz(pool, rounds=3, rng=random.Random(2))
    for _ in range(3):
        right = quiz.truth(pool.loc[game["rounds"][game["step"]], "car_0_2"])
        assert quiz.answer(game, pool, right)
        assert quiz.answer(game, pool, "down" if right == "up" else "up")  # second click ignored
        quiz.next_round(game)
    assert quiz.finished(game) and quiz.score(game, pool) == 3
    with pytest.raises(ValueError):
        quiz.answer(game, pool, "maybe")


def test_next_round_needs_an_answer_and_base_rate():
    pool = _pool()
    game = quiz.new_quiz(pool, rounds=2, rng=random.Random(3))
    quiz.next_round(game)
    assert game["step"] == 0
    assert quiz.base_rate(pool) == pytest.approx(3 / 5)
