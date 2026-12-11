"""Shared helpers for the Streamlit pages: data loading, honest-display rules, formatting.

The app never computes anything heavy (dossier §12): it reads precomputed files from
`app/data/`. Those files are written by `python -m kpr.scores.export_app` (real results,
task M13) or by `python scripts/ml_make_app_demo.py` (synthetic demo built from the test
fixtures, task M1).

Owner: ml session.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from names import clean_name

# KPR_APP_DATA points the app to another export folder (tests, previews).
DATA_DIR = Path(os.environ.get("KPR_APP_DATA") or Path(__file__).resolve().parent / "data")

# Honest-display rules, dossier §12.4 and §10.6.
LOW_CONFIDENCE_MIN_EVENTS = 8
DISCLAIMER = "Research project. Not investment advice."
SCORE_CAP = 10.0

# Files the app reads, with the columns each page relies on. Extra columns are allowed.
APP_FILES: dict[str, tuple[str, ...]] = {
    # One row per (person, company, year): the `scores` table of kpr.schemas.
    "scores": (
        "person_id", "company_id", "year", "s_minus_raw", "s_plus_raw", "s_minus", "s_plus",
        "s_minus_lo", "s_minus_hi", "s_plus_lo", "s_plus_hi", "asymmetry", "v_pct", "v_usd",
        "v_lo", "v_hi", "pi_share", "n_events", "method_agreement", "succession_flag",
    ),
    # One row per shock: the `events` table, plus `car_pred` (model prediction, may be NaN).
    "events": (
        "event_id", "person_id", "company_id", "j0", "z_wiki", "tone_rel", "sign",
        "car_0_2", "car_pred", "excluded", "split",
    ),
    # Daily series restricted to tracked persons: attention and abnormal return.
    "daily": ("person_id", "date", "company_id", "views", "close_adj", "ar"),
    # Display names and filters (from config/persons.yaml and config/universe.yaml).
    "entities": (
        "person_id", "person_name", "company_id", "company_name", "role", "founder",
        "region", "sector", "group",
    ),
    # V next to what volatility alone would give, and the gap (user choice of 2026-12-02).
    "benchmark": (
        "person_id", "company_id", "year", "bench_pct", "bench_lo", "bench_hi", "gap_pct",
        "gap_lo", "gap_hi",
    ),
}


class AppDataError(RuntimeError):
    """Raised when a file of app/data/ is missing or lacks a required column."""


# ---- loading ------------------------------------------------------------------------------


def load_frame(name: str, data_dir: Path | None = None) -> pd.DataFrame:
    """Read app/data/<name>.parquet and check it has the columns the pages need."""
    if name not in APP_FILES:
        raise KeyError(f"unknown app file {name!r}; known: {sorted(APP_FILES)}")
    path = Path(data_dir or DATA_DIR) / f"{name}.parquet"
    if not path.exists():
        raise AppDataError(
            f"{path} is missing. Run `python scripts/ml_make_app_demo.py` (demo data) "
            "or `python -m kpr.scores.export_app` (real results)."
        )
    df = pd.read_parquet(path)
    missing = [c for c in APP_FILES[name] if c not in df.columns]
    if missing:
        raise AppDataError(f"{path.name} lacks columns {missing}")
    return df


def load_meta(data_dir: Path | None = None) -> dict:
    """Read app/data/meta.json (data origin, export date). Empty dict if absent."""
    path = Path(data_dir or DATA_DIR) / "meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_case_study(data_dir: Path | None = None) -> dict | None:
    """Read app/data/case_study.json (Nvidia 2026 case, task Q12), or None if absent."""
    path = Path(data_dir or DATA_DIR) / "case_study.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def scores_with_names(scores: pd.DataFrame, entities: pd.DataFrame,
                      benchmark: pd.DataFrame | None = None) -> pd.DataFrame:
    """Join display names, filter columns and the volatility benchmark onto the scores."""
    ent = entities.drop_duplicates(["person_id", "company_id"])
    out = scores.merge(ent, on=["person_id", "company_id"], how="left")
    out["person_name"] = out["person_name"].fillna(out["person_id"])
    out["company_name"] = out["company_name"].fillna(out["company_id"])
    out["low_confidence"] = out["n_events"] < LOW_CONFIDENCE_MIN_EVENTS
    if benchmark is not None:
        key = ["person_id", "company_id", "year"]
        cols = [*APP_FILES["benchmark"], *(["vol_ann"] if "vol_ann" in benchmark else [])]
        out = out.merge(benchmark[cols], on=key, how="left")
    return out


def clean_entity_names(entities: pd.DataFrame) -> pd.DataFrame:
    """Person names without Wikipedia disambiguation suffixes ("(businessman)")."""
    out = entities.copy()
    out["person_name"] = out["person_name"].map(clean_name)
    return out


def latest_year(scores: pd.DataFrame) -> pd.DataFrame:
    """Keep, for each (person, company), the row of its most recent year."""
    idx = scores.groupby(["person_id", "company_id"])["year"].idxmax()
    return scores.loc[idx].reset_index(drop=True)


def company_dependence(scores: pd.DataFrame) -> pd.DataFrame:
    """Company summary of dossier §3.7, per (company, year): max and sum of V.

    V is presented as a stock-level estimate (user choice of 2026-12-02); the app does
    not display the sum over persons.
    """
    grouped = scores.groupby(["company_id", "year"])
    out = grouped["v_pct"].agg(dependence_index="max", upper_bound="sum").reset_index()
    out["n_persons"] = grouped["person_id"].nunique().values
    return out


def mean_car_curve(
    events: pd.DataFrame, daily: pd.DataFrame, window: int = 10
) -> pd.DataFrame:
    """Mean cumulative abnormal return from J-window to J+window, by shock sign.

    Uses the daily abnormal returns of app/data/daily.parquet. The cumulation starts at
    J-window, so the curve shows both anticipation and reaction (dossier §7.6).
    """
    rows = []
    for company_id, ev in events.groupby("company_id"):
        series = (
            daily[daily["company_id"] == company_id]
            .drop_duplicates("date")
            .set_index("date")["ar"]
            .sort_index()
        )
        dates = series.index
        for _, e in ev.iterrows():
            pos = dates.searchsorted(e["j0"])
            if pos >= len(dates) or pos - window < 0 or pos + window >= len(dates):
                continue
            ar = series.iloc[pos - window : pos + window + 1].to_numpy()
            for k, car in zip(range(-window, window + 1), ar.cumsum(), strict=True):
                rows.append({"event_id": e["event_id"], "sign": e["sign"], "k": k, "car": car})
    if not rows:
        return pd.DataFrame(columns=["sign", "k", "car", "n"])
    curves = pd.DataFrame(rows)
    return (
        curves.groupby(["sign", "k"])
        .agg(car=("car", "mean"), n=("event_id", "nunique"))
        .reset_index()
    )


# ---- labels and shock context (professor's feedback of 2026-12-08) -----------------------

LOGO_DIR = Path(__file__).resolve().parent / "assets" / "logos"
HEADLINE_COLUMNS = ("person_id", "date", "title", "source")  # + optional "url"


def company_label(company_name: str, company_id: str) -> str:
    """"Nvidia (NVDA)": the company always comes with its ticker-like id."""
    return f"{company_name} ({company_id})"


def person_label(person_name: str, company_name: str, company_id: str) -> str:
    """"Jensen Huang — Nvidia (NVDA)": a leader is never shown without the company."""
    return f"{person_name} — {company_label(company_name, company_id)}"


def logo_path(company_id: str, logo_dir: Path | None = None) -> Path | None:
    """app/assets/logos/<company_id>.png when the team has added it, else None."""
    path = Path(logo_dir or LOGO_DIR) / f"{company_id}.png"
    return path if path.exists() else None


def _series(daily: pd.DataFrame, person_id: str, company_id: str) -> pd.DataFrame:
    rows = daily[(daily["person_id"] == person_id) & (daily["company_id"] == company_id)]
    return rows.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def shock_window(event, daily: pd.DataFrame, window: int = 10) -> pd.DataFrame:
    """Daily rows from J-window to J+window around one shock, with k = day relative to J0.

    The price is indexed to 100 on J-1 (the last close before the shock), so the reader sees
    the move in percent. Empty frame when the series does not cover J0.
    """
    series = _series(daily, event["person_id"], event["company_id"])
    pos = int(series["date"].searchsorted(pd.Timestamp(event["j0"])))
    if series.empty or pos >= len(series):
        return pd.DataFrame(columns=["k", "date", "views", "price", "ar"])
    lo, hi = max(pos - window, 0), min(pos + window, len(series) - 1)
    out = series.iloc[lo : hi + 1].copy()
    out["k"] = range(lo - pos, hi - pos + 1)
    base = series["close_adj"].iloc[pos - 1] if pos >= 1 else series["close_adj"].iloc[pos]
    out["price"] = 100 * out["close_adj"] / base
    return out[["k", "date", "views", "price", "ar"]].reset_index(drop=True)


def shock_context(event, daily: pd.DataFrame, ref_days: int = 60, gap: int = 10) -> dict:
    """The context the professor asked for, from app/data/daily.parquet alone.

    - car: abnormal return J0..J+2 (the event's car_0_2, net of the market);
    - before: abnormal return J-5..J-1 (did the move start before the attention?);
    - raw: the stock's own log return over J0..J+2, and market = raw - car, the part the
      market model expected from the market and the stock's beta;
    - usual: typical size of a 3-session abnormal move, std of daily abnormal returns on the
      ref_days sessions ending gap sessions before J0, times sqrt(3); ratio = |car| / usual;
    - views_x: views on J0 over their median on the same reference sessions.
    Values are NaN when the series is too short.
    """
    nan = float("nan")
    out = {"car": float(event.get("car_0_2", nan)), "before": nan, "raw": nan, "market": nan,
           "usual": nan, "ratio": nan, "views_x": nan}
    series = _series(daily, event["person_id"], event["company_id"])
    pos = int(series["date"].searchsorted(pd.Timestamp(event["j0"]))) if len(series) else 0
    if series.empty or pos >= len(series):
        return out
    ar, close, views = series["ar"], series["close_adj"], series["views"]
    if pos >= 5:
        out["before"] = float(ar.iloc[pos - 5 : pos].sum())
    if pos >= 1 and pos + 2 < len(series):
        out["raw"] = float(np.log(close.iloc[pos + 2] / close.iloc[pos - 1]))
        if out["car"] == out["car"]:
            out["market"] = out["raw"] - out["car"]
    ref = slice(max(pos - gap - ref_days, 0), max(pos - gap, 0))
    if ref.stop - ref.start >= 20:
        usual = float(ar.iloc[ref].std() * np.sqrt(3))
        out["usual"] = usual
        if usual > 0 and out["car"] == out["car"]:
            out["ratio"] = abs(out["car"]) / usual
        base = views.iloc[ref].median()
        if base and base == base and views.iloc[pos] == views.iloc[pos]:
            out["views_x"] = float(views.iloc[pos] / base)
    return out


def typical_three_day_move(daily: pd.DataFrame, company_id: str) -> float:
    """Mean absolute abnormal return over 3 sessions on all days of one company's stock."""
    series = (daily[daily["company_id"] == company_id].drop_duplicates("date")
              .sort_values("date")["ar"])
    if len(series) < 30:
        return float("nan")
    return float(series.rolling(3).sum().abs().mean())


def plain_reading(person_name: str, company_name: str, events: pd.DataFrame,
                  daily: pd.DataFrame, company_id: str) -> str:
    """One sentence in plain English for the top of a person's page (no jargon, no ranking)."""
    kept = events.dropna(subset=["car_0_2"])
    if kept.empty:
        return (f"We found no usable attention spike on {person_name} yet, so we cannot say "
                f"how {company_name}'s stock reacts to news about them.")
    shock = float(kept["car_0_2"].abs().mean())
    usual = typical_three_day_move(daily, company_id)
    text = (f"When public attention on {person_name} spikes ({len(kept)} times in our data), "
            f"{company_name}'s stock moves on average {100 * shock:.1f}% over the next three "
            f"trading days, after removing the market's own move")
    if usual == usual and usual > 0:
        text += f", against {100 * usual:.1f}% on an ordinary three-day stretch"
    return text + ". This is an association: it does not prove that the person caused the move."


def load_headlines(data_dir: Path | None = None) -> pd.DataFrame | None:
    """Optional app/data/headlines.parquet (person_id, date, title, source[, url]), or None.

    Written by the export once a news source with titles is available; the app shows the
    shock without headlines until then.
    """
    path = Path(data_dir or DATA_DIR) / "headlines.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    if any(c not in df.columns for c in HEADLINE_COLUMNS):
        return None
    df["date"] = pd.to_datetime(df["date"])
    if "url" not in df.columns:
        df["url"] = ""
    return df


def headlines_for(headlines: pd.DataFrame | None, person_id: str, j0, days: int = 1,
                  limit: int = 3) -> pd.DataFrame:
    """Up to `limit` headlines on the person from J0 - days to J0 (UTC days), newest first."""
    if headlines is None or headlines.empty:
        return pd.DataFrame(columns=[*HEADLINE_COLUMNS, "url"])
    day = pd.Timestamp(j0).normalize()
    rows = headlines[(headlines["person_id"] == person_id)
                     & headlines["date"].dt.normalize().between(day - pd.Timedelta(days=days),
                                                                day)]
    return rows.sort_values("date", ascending=False).head(limit)


# ---- GDELT context of a shock (user request of 2026-12-11, MR3) ---------------------------

ARTICLE_COLUMNS = ("person_id", "date", "url", "domain", "tone")
NEWS_LABELS = {"negative": "Bad news", "positive": "Good news", "neutral": "Neutral news"}
NO_GDELT = "no GDELT data"


def load_articles(data_dir: Path | None = None) -> pd.DataFrame | None:
    """Optional app/data/articles.parquet (GDELT links: domain + URL + tone), or None."""
    path = Path(data_dir or DATA_DIR) / "articles.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    if any(c not in df.columns for c in ARTICLE_COLUMNS):
        return None
    df["date"] = pd.to_datetime(df["date"])
    return df


def gdelt_from(meta: dict) -> pd.Timestamp | None:
    """First day GDELT covers (meta.json `gdelt_from`), or None when the export has none."""
    return pd.Timestamp(meta["gdelt_from"]) if meta.get("gdelt_from") else None


def shock_day(event) -> pd.Timestamp:
    """UTC day of the attention spike (date_utc), else the trading session J0."""
    day = event.get("date_utc")
    day = pd.Timestamp(event["j0"] if day is None or pd.isna(day) else day)
    return (day.tz_convert(None) if day.tzinfo else day).normalize()


def has_gdelt(event, start: pd.Timestamp | None) -> bool:
    return start is not None and shock_day(event) >= start


def news_context(event, start: pd.Timestamp | None) -> dict:
    """Sign, tone and its source for one shock, with the display rule for missing data.

    - from `start` (GDELT coverage) on: the sign and tone_rel of the events table; a shock
      without tone_rel there lacked articles or tone history that day;
    - before: "no GDELT data", unless quant's FinBERT fallback signed the shock from the day's
      headlines (tone_rel empty, sign not neutral), which is then named as the source.
    """
    tone = event.get("tone_rel")
    toned = tone is not None and not pd.isna(tone)
    covered = has_gdelt(event, start)
    sign = event["sign"]
    if toned:
        label, source = NEWS_LABELS.get(sign, sign), "GDELT tone"
    elif sign in ("negative", "positive"):
        label, source = NEWS_LABELS[sign], "headline tone (FinBERT)"
    elif covered:
        label, source = "No tone", "too few GDELT articles or tone history that day"
    else:
        label = NO_GDELT
        source = f"GDELT covers {start:%Y} on" if start is not None else "no GDELT in this export"
    def known(col: str) -> float:
        x = event.get(col)
        return float(x) if covered and x is not None and not pd.isna(x) else float("nan")

    return {"covered": covered, "label": label, "source": source,
            "tone": float(tone) if toned else float("nan"),
            "neg_share": known("tone_neg_share"), "n_articles": known("n_articles")}


def news_labels(events: pd.DataFrame, start: pd.Timestamp | None) -> pd.Series:
    """news_context(...)["label"] for every row of `events`."""
    return pd.Series([news_context(e, start)["label"] for _, e in events.iterrows()],
                     index=events.index, dtype=object)


def articles_for(articles: pd.DataFrame | None, person_id: str, day, days: int = 1,
                 limit: int = 10) -> pd.DataFrame:
    """GDELT links on the person from `day` - days to `day`, the shock day first."""
    if articles is None or articles.empty:
        return pd.DataFrame(columns=list(ARTICLE_COLUMNS))
    day = pd.Timestamp(day).normalize()
    rows = articles[(articles["person_id"] == person_id)
                    & articles["date"].dt.normalize().between(day - pd.Timedelta(days=days),
                                                              day)]
    rows = rows[rows["url"].astype(str).str.match(r"https?://", case=False)]
    return rows.sort_values(["date", "domain"], ascending=[False, True]).head(limit)


def fmt_pct(value: float, signed: bool = True, digits: int = 1) -> str:
    """A return stored as a fraction, shown in percent (0.0123 -> "+1.2%")."""
    if value is None or pd.isna(value):
        return "n/a"
    return f"{100 * value:{'+' if signed else ''}.{digits}f}%"


# ---- formatting (honest display, dossier §12.4) -------------------------------------------


def fmt_score(value: float) -> str:
    """0-10 score with one decimal; values at the cap are flagged (dossier §3.3)."""
    if pd.isna(value):
        return "n/a"
    return f"{value:.1f}" + (" (capped)" if value >= SCORE_CAP else "")


def fmt_v(v_pct: float, v_lo: float, v_hi: float) -> str:
    """V always comes with its 5th-95th percentile interval and the word 'estimate'."""
    if pd.isna(v_pct):
        return "n/a"
    interval = "" if pd.isna(v_lo) or pd.isna(v_hi) else f" [{v_lo:.1f}–{v_hi:.1f}%]"
    return f"{v_pct:.1f}%{interval} (estimate)"


def fmt_gap(gap: float, lo: float, hi: float) -> str:
    """Gap between V and its volatility-only benchmark, in points, with its interval."""
    if pd.isna(gap):
        return "n/a"
    interval = "" if pd.isna(lo) or pd.isna(hi) else f" [{lo:+.1f} to {hi:+.1f}]"
    return f"{gap:+.1f} pts{interval}"


def gap_reading(lo: float, hi: float) -> str:
    """What the interval of the gap allows to say."""
    if pd.isna(lo) or pd.isna(hi):
        return "no benchmark available"
    if lo <= 0 <= hi:
        return "not distinguishable from volatility alone"
    return "above volatility alone" if lo > 0 else "below volatility alone"


def v_reading(meta: dict) -> str:
    """How to read V: the sentence shown wherever V appears (user choice of 2026-12-02)."""
    stats, calib = meta.get("v_benchmark", {}), meta.get("v_calibration", {})
    text = ("V is a stock-level estimate: how much the stock would move on an extreme attention "
            "shock. It is not the value of a person, and it does not rank people.")
    if stats:
        text += (f" V mostly follows the stock's volatility (Spearman "
                 f"{stats['spearman_v_volatility']:.3f} over {stats['person_years']} rows).")
    if calib.get("departures") is not None:
        text += (f" Its scale is calibrated on {calib['departures']} abrupt departures only "
                 f"(factor {calib['lambda']:.1f}).")
    return text


def association_text(assoc: dict | None) -> str:
    """Home "What we found": the quant session's headline comparison, read from meta.json.

    Written by export_app from processed/validation/scar_robustness.csv (random dates, window
    [0,2]; decisions/quant/2026-12-08-scar-robustness.md). Always says "association".
    """
    lead = ("Once each stock's own volatility is removed, attention shocks on a company's leader "
            "come with more abnormal price movement than random dates")
    tail = ("This is an association, not causation: company news can drive both the attention "
            "and the price.")
    if not assoc:
        return f"{lead}. {tail}"
    days = assoc.get("window", "[0,2]").strip("[]").split(",")
    span = f"J{days[0]}–J+{days[1]}" if len(days) == 2 else "the event"
    return (f"{lead}: mean absolute standardised abnormal return over {span}, "
            f"{assoc['real']:.2f} vs {assoc['placebo_mean']:.2f} per company, a gap of "
            f"{assoc['gap']:.2f} (95% company-bootstrap interval {assoc['gap_lo']:.2f} to "
            f"{assoc['gap_hi']:.2f}; {assoc['companies']} companies, two-sided paired test "
            f"p = {assoc['p_two_sided']:.3f}, nominal), training and validation years only. "
            f"{tail}")


def fmt_usd(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    for unit, size in (("tn", 1e12), ("bn", 1e9), ("m", 1e6)):
        if abs(value) >= size:
            return f"${value / size:.1f}{unit}"
    return f"${value:,.0f}"


def confidence_badge(n_events: int) -> str:
    """Badge text for scores built on fewer than 8 shocks, else an empty string."""
    return "low confidence" if n_events < LOW_CONFIDENCE_MIN_EVENTS else ""


# ---- Streamlit page chrome ----------------------------------------------------------------


def page_header(title: str, subtitle: str | None = None, aside: str | None = None) -> None:
    """Theme, the mandatory disclaimer (amber pill), title, and a banner on demo data.
    `aside`: optional HTML shown to the right of the title (a company logo)."""
    import streamlit as st
    from ui import apply_theme, brand_html, html_block, pill

    apply_theme()
    html_block(brand_html())
    html_block(pill(DISCLAIMER, "amber"))
    if aside:
        left, right = st.columns([5, 1], vertical_alignment="center")
        with left:
            st.title(title)
            if subtitle:
                st.caption(subtitle)
        with right:
            html_block(aside)
    else:
        st.title(title)
        if subtitle:
            st.caption(subtitle)
    meta = cached_meta()
    if meta.get("demo"):
        st.info(
            "Demo mode: the figures below come from synthetic data (fake persons and "
            "companies) used to build the app. Real estimates will replace them.",
            icon="🧪",
        )


def show_load_error(err: Exception) -> None:
    import streamlit as st

    st.error(f"App data could not be loaded: {err}")
    st.stop()


def _cache(func):
    import streamlit as st

    return st.cache_data(show_spinner=False)(func)


@_cache
def cached_frame(name: str) -> pd.DataFrame:
    return load_frame(name)


@_cache
def cached_meta() -> dict:
    return load_meta()


@_cache
def cached_case_study() -> dict | None:
    return load_case_study()


@_cache
def cached_headlines() -> pd.DataFrame | None:
    return load_headlines()


@_cache
def cached_articles() -> pd.DataFrame | None:
    return load_articles()


def hide_test_rows(frames: dict[str, pd.DataFrame], meta: dict) -> dict[str, pd.DataFrame]:
    """No event of the test split, and nothing dated from meta["hidden_from"] on.

    The export already drops them; this is the second lock, so that an older or hand-made
    app/data folder cannot show the test years (closed until the final evaluation, M12).
    """
    out = dict(frames)
    start = pd.Timestamp(meta["hidden_from"]) if meta.get("hidden_from") else None
    ev = out["events"]
    keep = ev["split"] != "test"
    if start is not None:
        keep &= pd.to_datetime(ev["j0"]) < start
        out["daily"] = out["daily"][out["daily"]["date"] < start]
    out["events"] = ev[keep]
    return out


def load_all() -> dict[str, pd.DataFrame]:
    """All app files, cached; stops the page with a readable error if one is missing."""
    try:
        frames = {name: cached_frame(name) for name in APP_FILES}
    except AppDataError as err:
        show_load_error(err)
    frames = hide_test_rows(frames, cached_meta())
    frames["entities"] = clean_entity_names(frames["entities"])
    frames["scores_named"] = scores_with_names(
        frames["scores"], frames["entities"], frames["benchmark"])
    return frames
