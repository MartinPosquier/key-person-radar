"""Leader grid: one tile per tracked leader, yes / no questions, and a mystery-leader game.

Owner: ml session. The questions use role, sector, region, attention shocks and stock volatility
only, never V or anything derived from it (user request of 2026-12-08). Tiles are in alphabetical
order of surname, never sorted by a score. Choices behind each question:
decisions/ml/2026-12-08-leader-grid-questions.md.

The whole app is now light (redesign of 2026-12-09); LIGHT_CSS keeps the extra rules of this
page and reuses the palette of ui.COLORS, for this page only (Streamlit drops a page's style
blocks when another page opens).
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd
from names import clean_name, sort_by_surname
from ui import esc, face_html

# Sectors counted as "tech" (sector labels of config/universe.yaml).
TECH_SECTORS = frozenset({"Software", "Semiconductors", "Interactive Media",
                          "Technology Hardware", "Internet Retail"})
MIN_SHOCKS = 10
MANY_SHOCKS = 25
FINANCE_SECTORS = frozenset({"Banks", "Capital Markets", "Diversified Financials",
                             "Financial Services", "Insurance"})
CONSUMER_SECTORS = frozenset({"Beverages", "Food Products", "Household Products",
                              "Luxury Goods", "Personal Products", "Restaurants",
                              "Specialty Retail", "Hotels & Leisure"})
MEDIA_SECTORS = frozenset({"Entertainment", "Interactive Media"})


@dataclass(frozen=True)
class Question:
    key: str
    text: str
    answer: Callable[[pd.Series], bool]


QUESTIONS: tuple[Question, ...] = (
    Question("founder", "Founder of the company?", lambda r: bool(r["founder"])),
    Question("software", "Software company?", lambda r: r["sector"] == "Software"),
    Question("ceo_or_chair", "CEO or chair?", lambda r: r["role"] in ("CEO", "chair")),
    Question("europe", "European company?", lambda r: r["region"] == "EU"),
    Question("tech", "Tech sector?", lambda r: r["sector"] in TECH_SECTORS),
    Question("shocks", f"At least {MIN_SHOCKS} attention shocks?",
             lambda r: r["n_shocks"] >= MIN_SHOCKS),
    Question("volatile", "Stock more volatile than the median?",
             lambda r: bool(r["above_median_vol"])),
    Question("us", "US company?", lambda r: r["region"] == "US"),
    Question("finance", "Bank or finance company?", lambda r: r["sector"] in FINANCE_SECTORS),
    Question("consumer", "Consumer brand (food, drinks, luxury, retail)?",
             lambda r: r["sector"] in CONSUMER_SECTORS),
    Question("media", "Entertainment or social media?", lambda r: r["sector"] in MEDIA_SECTORS),
    Question("chips", "Chipmaker?", lambda r: r["sector"] == "Semiconductors"),
    Question("cars", "Carmaker?", lambda r: r["sector"] == "Automobiles"),
    Question("shared", "Company with several tracked leaders?",
             lambda r: r["n_leaders_company"] > 1),
    Question("many_shocks", f"At least {MANY_SHOCKS} attention shocks?",
             lambda r: r["n_shocks"] >= MANY_SHOCKS),
)
QUESTION_KEYS = tuple(q.key for q in QUESTIONS)


def answer_col(key: str) -> str:
    """Column of leader_table holding the answer to question `key`."""
    return f"q_{key}"


# Columns a tile and its questions may read. Nothing about V: checked by the tests.
LEADER_COLUMNS = ("person_id", "person_name", "company_id", "company_name", "role", "founder",
                  "region", "sector", "n_shocks", "vol_ann", "above_median_vol",
                  "n_leaders_company")


def leader_table(scores_named: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """One row per leader (latest year with a score), with the answer to every question.

    `n_shocks` counts the kept attention shocks the app can show (test years already hidden by
    the loader). `vol_ann` is the stock's annual volatility in that latest year; "more volatile
    than the median" compares it with the median over all leaders of the grid.
    """
    latest = scores_named.loc[scores_named.groupby("person_id")["year"].idxmax()]
    kept = events[~events["excluded"].astype(bool)]
    counts = kept.groupby("person_id").size()
    out = pd.DataFrame({
        "person_id": latest["person_id"].to_numpy(),
        "person_name": latest["person_name"].map(clean_name).to_numpy(),
        "company_id": latest["company_id"].to_numpy(),
        "company_name": latest["company_name"].to_numpy(),
        "role": latest["role"].to_numpy(),
        "founder": latest["founder"].fillna(False).astype(bool).to_numpy(),
        "region": latest["region"].to_numpy(),
        "sector": latest["sector"].to_numpy(),
        "vol_ann": (latest["vol_ann"] if "vol_ann" in latest else pd.Series(
            float("nan"), index=latest.index)).to_numpy(dtype=float),
    })
    out["n_shocks"] = out["person_id"].map(counts).fillna(0).astype(int)
    median = out["vol_ann"].median()
    out["above_median_vol"] = out["vol_ann"] > median  # missing volatility answers "No"
    out["n_leaders_company"] = out.groupby("company_id")["person_id"].transform("count")
    for q in QUESTIONS:
        out[answer_col(q.key)] = out.apply(q.answer, axis=1).astype(bool)
    cols = [*LEADER_COLUMNS, *map(answer_col, QUESTION_KEYS)]
    return sort_by_surname(out[cols]).reset_index(drop=True)


def remaining(leaders: pd.DataFrame, answers: dict[str, bool],
              ruled_out: tuple[str, ...] | list[str] = ()) -> pd.Series:
    """True for every leader consistent with all the answers given and not ruled out."""
    keep = pd.Series(True, index=leaders.index)
    for key, value in answers.items():
        if value is not None:
            keep &= leaders[answer_col(key)] == bool(value)
    if len(ruled_out):
        keep &= ~leaders["person_id"].isin(list(ruled_out))
    return keep


def remain_text(n_left: int, n_total: int) -> str:
    return f"{n_left} of {n_total} remain"


# ---- game -------------------------------------------------------------------------------------


def new_game(leaders: pd.DataFrame, rng: random.Random | None = None) -> dict:
    """A mystery leader drawn at random, no question asked yet."""
    rng = rng or random.Random()
    return {"mystery": rng.choice(leaders["person_id"].tolist()), "asked": {}, "wrong": [],
            "won": False}


def ask(game: dict, leaders: pd.DataFrame, key: str) -> bool:
    """Answer question `key` about the mystery leader and record it."""
    if key not in QUESTION_KEYS:
        raise KeyError(f"unknown question {key!r}")
    row = leaders.set_index("person_id").loc[game["mystery"]]
    game["asked"][key] = bool(row[answer_col(key)])
    return game["asked"][key]


def guess(game: dict, person_id: str) -> bool:
    """True if `person_id` is the mystery leader; a wrong guess rules that leader out."""
    if person_id == game["mystery"]:
        game["won"] = True
        return True
    if person_id not in game["wrong"]:
        game["wrong"].append(person_id)
    return False


def questions_asked(game: dict) -> int:
    """Questions asked so far; each wrong guess counts as one."""
    return len(game["asked"]) + len(game["wrong"])


# ---- markup -----------------------------------------------------------------------------------


def tile_html(row, state: str, delay: float = 0.0) -> str:
    """A leader tile: initials, name, company. state: "neutral", "hit" (still possible),
    "dim" (ruled out) or "found" (the mystery leader, once guessed). Photo when the team has
    added one in app/assets/people/, generative portrait otherwise. A ruled-out tile falls
    backwards like a "Guess who?" card; `delay` (seconds) staggers the fall across the grid."""
    face = face_html(row.person_name, getattr(row, "person_id", None))
    style = f' style="transition-delay:{delay:.2f}s"' if delay else ""
    return (f'<div class="kpr-tile {state}"{style}><div class="ini">{face}'
            f'</div><div class="nm">{esc(row.person_name)}</div>'
            f'<div class="co">{esc(row.company_name)}</div></div>')


def tile_state(is_left: bool, narrowed: bool, found: bool = False) -> str:
    if found:
        return "found"
    if not is_left:
        return "dim"
    return "hit" if narrowed else "neutral"


def stat_html(value: int, label: str, teal: bool = False) -> str:
    return (f'<div class="kpr-stat{" teal" if teal else ""}"><div class="v">{value}</div>'
            f'<div class="l">{esc(label)}</div></div>')


LIGHT = {"bg": "#F5EFEE", "surface": "#FFFFFF", "surface2": "#FFFFFF", "border": "#E8E2E1",
         "text": "#1A1718", "muted": "#6F6869", "teal": "#7A1F2B", "teal_soft": "#F4E6E4",
         "chip": "#F3EFEE", "faint": "#A69FA0", "amber": "#8A5A12", "amber_soft": "#F6EEDF"}

LIGHT_CSS = """
<style>
:root {{ --bg:{bg}; --surface:{surface}; --surface2:{surface2}; --border:{border};
  --text:{text}; --muted:{muted}; --teal:{teal}; --teal-dark:{teal_soft}; --amber:{amber}; }}
[data-testid="stHeader"] *, [data-testid="stToolbar"] * {{ color:{text}; }}
[data-testid="stSidebar"] {{ background:{surface}; border-right:1px solid {border}; }}
[data-testid="stSidebar"] span, [data-testid="stSidebar"] a {{ color:{muted}; }}
[data-testid="stSidebarNav"] a[aria-current="page"] {{ background:{teal_soft}; }}
[data-testid="stSidebarNav"] a[aria-current="page"] span {{ color:{teal}; font-weight:600; }}
[data-testid="stSidebarNav"] a:hover {{ background:{chip}; }}
.kpr-pill.amber {{ color:{amber}; background:{amber_soft}; border-color:{amber_soft}; }}
.kpr-eyebrow {{ color:{teal}; font-size:11px; font-weight:600; letter-spacing:.06em; }}
.kpr-remain {{ color:{teal}; font-weight:600; font-size:14px; }}
.kpr-qtitle {{ color:{text}; font-weight:600; font-size:14px; }}
.kpr-stat .v {{ font-size:28px; font-weight:700; color:{text}; line-height:1.1; }}
.kpr-stat.teal .v {{ color:{teal}; }}
.kpr-stat .l {{ font-size:12px; color:{muted}; }}
.kpr-answer {{ display:inline-block; padding:4px 10px; border-radius:999px; font-size:12px;
  font-weight:600; background:{teal}; color:#fff; }}
.kpr-answer.no {{ background:{text}; }}
.st-key-grid_game, .st-key-grid_questions {{ background:{surface}; border:1px solid {border};
  border-radius:16px; padding:16px 20px; }}
[class*="st-key-qchip_"] {{ background:#fff; border:1px solid {border}; border-radius:999px;
  padding:4px 6px 4px 14px; }}
[class*="st-key-qchip_"][class*="_on"] {{ background:{teal_soft}; border-color:{teal}; }}
[class*="st-key-qchip_"] p {{ font-size:13px; font-weight:500; color:{text}; margin:0; }}
[data-testid="stButtonGroup"] button {{ background:{chip}; color:{muted}; border:none;
  border-radius:999px !important; min-height:0; padding:4px 10px; }}
[data-testid="stButtonGroup"] button p {{ font-size:12px; color:{muted}; }}
[data-testid="stButtonGroup"] button[aria-checked="true"] {{ background:{teal} !important;
  opacity:1 !important; }}
[data-testid="stButtonGroup"] button[aria-checked="true"] p {{ color:#fff;
  font-weight:600; }}
.stButton button, [data-testid="stPopover"] button {{ background:#fff; color:{text};
  border:1px solid {border}; border-radius:999px; }}
.stButton button p, [data-testid="stPopover"] button p {{ color:{text}; font-size:13px; }}
.stButton button[kind="primary"], [data-testid="stPopover"] button[kind="primary"] {{
  background:{teal}; border-color:{teal}; }}
.stButton button[kind="primary"] p, [data-testid="stPopover"] button[kind="primary"] p {{
  color:#fff; font-weight:600; }}
.stButton button:hover, .stButton button:hover p {{ border-color:{teal}; color:{teal}; }}
.stButton button[kind="primary"]:hover p {{ color:#fff; }}
[class*="st-key-ask_"] button {{ padding:2px 10px; min-height:0; background:{chip};
  border:none; }}
[class*="st-key-ask_"] button p {{ font-size:12px; color:{muted}; }}
[data-testid="stPopoverBody"], [data-baseweb="popover"] > div,
[data-baseweb="menu"], [role="listbox"] {{ background:#fff !important; color:{text}; }}
[data-testid="stPopoverBody"] *, [role="listbox"] li {{ color:{text}; }}
[data-baseweb="select"] > div, [data-testid="stSelectbox"] div:has(> input) {{
  background:#fff !important; border:1px solid {border}; }}
[data-testid="stSelectbox"] input {{ color:{text} !important; }}
[role="listbox"] [role="option"] {{ background:#fff; color:{text}; }}
[role="listbox"] [role="option"]:hover, [role="listbox"] [aria-selected="true"] {{
  background:{teal_soft}; }}
[data-baseweb="select"] span, [data-baseweb="select"] div, [data-baseweb="select"] input {{
  color:{text}; }}
[data-testid="stAlert"], [data-testid="stAlertContainer"] {{ background:{surface} !important;
  border:1px solid {border}; }}
[data-testid="stAlert"] p, [data-testid="stAlertContainer"] p {{ color:{text} !important; }}
.st-key-leader_grid {{ display:grid !important; gap:10px;
  grid-template-columns:repeat(auto-fill, minmax(122px, 1fr)); }}
[class*="st-key-tile_"] {{ position:relative; gap:0; }}
[class*="st-key-tile_"] [class*="st-key-open_"] {{ position:absolute; inset:0; z-index:2; }}
[class*="st-key-tile_"] [class*="st-key-open_"] div,
[class*="st-key-tile_"] [class*="st-key-open_"] button {{ width:100%; height:100%; }}
[class*="st-key-tile_"] [class*="st-key-open_"] button {{ opacity:0; cursor:pointer; }}
[class*="st-key-tile_"] [data-testid="stMarkdownContainer"],
[class*="st-key-qchip_"] [data-testid="stMarkdownContainer"],
.st-key-grid_game [data-testid="stMarkdownContainer"],
.st-key-grid_questions [data-testid="stMarkdownContainer"] {{ margin-bottom:0; }}
[data-testid="stButtonGroup"] label {{ display:none; }}
[class*="st-key-tile_"]:hover .kpr-tile:not(.dim) {{
  box-shadow:0 10px 22px rgba(26,23,24,.10);
  transform:translateY(-3px); transition-delay:0s !important; }}
[class*="st-key-tile_"] {{ perspective:800px; }}
.kpr-tile {{ height:140px; box-sizing:border-box; border-radius:4px; padding:14px 8px 10px;
  display:flex; flex-direction:column; align-items:center; gap:6px; text-align:center;
  background:#fff; border:1px solid {border}; transform-origin:50% 100%;
  backface-visibility:hidden; will-change:transform;
  transition:transform .75s cubic-bezier(.5,0,.25,1.25), opacity .6s ease,
  background .4s ease, box-shadow .22s ease; }}
.kpr-tile .ini {{ width:48px; height:48px; flex:none; border-radius:999px; display:flex;
  align-items:center; justify-content:center; font-family:var(--serif); font-weight:500;
  font-size:17px;
  background:{teal_soft}; color:{teal}; }}
.kpr-tile .ini {{ overflow:hidden; }}
.kpr-tile .ini {{ position:relative; }}
.kpr-tile .ini img {{ object-position:50% 30%; }}
.kpr-tile .ini img, .kpr-tile .ini svg {{ width:100%; height:100%; object-fit:cover;
  border-radius:999px; }}
.kpr-tile.dim .ini img, .kpr-tile.dim .ini svg {{ filter:grayscale(1); opacity:.6; }}
.kpr-tile .nm {{ font-family:var(--serif); font-weight:500; font-size:13px; color:{text};
  line-height:1.25; }}
.kpr-tile .co {{ font-size:11px; color:{muted}; line-height:1.25; }}
.kpr-tile.hit {{ border:2px solid {teal}; box-shadow:0 6px 16px rgba(122,31,43,.15); }}
.kpr-tile.found {{ border:2px solid {teal}; background:{teal_soft}; }}
.kpr-tile.dim {{ opacity:.4; background:{chip}; transform:rotateX(-72deg);
  box-shadow:none; }}
.kpr-tile.dim .ini {{ background:{border}; color:{faint}; }}
.kpr-tile.dim .nm, .kpr-tile.dim .co {{ color:{faint}; }}
</style>
""".format(**LIGHT)
