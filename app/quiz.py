"""Guess the market: a short game built on real attention shocks.

Each round shows one shock (leader, date, how far the Wikipedia views jumped, the day's
headline when the export has one) and asks whether the stock then beat or lagged the market
over J0 to J+2. The answer is the shock's abnormal return car_0_2. The point the game makes is
the one of the project: attention alone tells little about the direction of the move.

Owner: ml session. Pure logic here (tested in tests/ml/test_quiz.py); the page draws it.
Test years are already hidden by common.load_all.
"""

from __future__ import annotations

import random

import pandas as pd

ROUNDS = 5
CHOICES = {"up": "Beat the market", "down": "Lagged the market"}


def quiz_pool(events: pd.DataFrame, entities: pd.DataFrame) -> pd.DataFrame:
    """Kept shocks with a measured abnormal return, with the names of person and company."""
    rows = events[~events["excluded"].astype(bool) & events["car_0_2"].notna()
                  & (events["car_0_2"] != 0)].copy()
    persons = entities.drop_duplicates("person_id").set_index("person_id")["person_name"]
    companies = entities.drop_duplicates("company_id").set_index("company_id")["company_name"]
    rows["person_name"] = rows["person_id"].map(persons).fillna(rows["person_id"])
    rows["company_name"] = rows["company_id"].map(companies).fillna(rows["company_id"])
    return rows.reset_index(drop=True)


def new_quiz(pool: pd.DataFrame, rounds: int = ROUNDS, rng: random.Random | None = None) -> dict:
    """Draw `rounds` shocks, one per person as long as there are enough persons."""
    rng = rng or random.Random()
    by_person = list(pool.groupby("person_id").groups.items())
    rng.shuffle(by_person)
    picks = [rng.choice(list(idx)) for _, idx in by_person[:rounds]]
    while len(picks) < min(rounds, len(pool)):  # fewer persons than rounds
        extra = rng.choice(list(pool.index))
        if extra not in picks:
            picks.append(extra)
    return {"rounds": [int(i) for i in picks], "answers": [], "step": 0}


def truth(car: float) -> str:
    return "up" if car > 0 else "down"


def answer(quiz: dict, pool: pd.DataFrame, choice: str) -> bool:
    """Record the answer to the current round; True when it matches the abnormal return."""
    if choice not in CHOICES:
        raise ValueError(f"unknown choice {choice!r}")
    if finished(quiz):
        return False
    if len(quiz["answers"]) == quiz["step"]:  # a second click on the same round is ignored
        quiz["answers"].append(choice)
    expected = truth(pool.loc[quiz["rounds"][quiz["step"]], "car_0_2"])
    return quiz["answers"][quiz["step"]] == expected


def next_round(quiz: dict) -> None:
    if len(quiz["answers"]) > quiz["step"]:
        quiz["step"] += 1


def finished(quiz: dict) -> bool:
    return quiz["step"] >= len(quiz["rounds"])


def score(quiz: dict, pool: pd.DataFrame) -> int:
    return sum(a == truth(pool.loc[i, "car_0_2"])
               for i, a in zip(quiz["rounds"], quiz["answers"], strict=False))


def base_rate(pool: pd.DataFrame) -> float:
    """Share of shocks after which the stock beat the market (what 'always up' would score)."""
    return float((pool["car_0_2"] > 0).mean()) if len(pool) else float("nan")


def verdict(points: int, rounds: int) -> str:
    if points == rounds:
        return "A perfect run. With five rounds, luck is still a large part of it."
    if points >= rounds * 0.6:
        return "Better than a coin toss, this time."
    return "About what a coin toss gives: attention alone says little about the direction."
