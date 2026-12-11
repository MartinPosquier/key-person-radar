"""Tone coverage of the events: signs, news-confirmed sample, where S- / S+ are estimable.

Owner: quant session. Task QR3 in PARALLEL_SESSIONS.md §12. Dossier §6.4, §7.2, §7.3, §10.

GDELT tone (``tone_rel`` of the panel) covers 2022-2025 only. A neutral shock can mean two
things, and this module keeps them apart:

- ``neutral_tone``: tone_rel is measured and lies within ±1 standard deviation (§7.3);
- ``neutral_no_tone``: no tone_rel on the shock day (no GDELT coverage, fewer than 3
  articles, or a FinBERT fallback that stays neutral).

Tables (kept events only):

- ``coverage_table``: per split or per year, kept events, events with tone_rel, signs by
  source, and events meeting the news-confirmed rule of §7.2 (z_news > 2 and at least 3
  articles, ``robustness.news_confirmed`` of quant.yaml) on their first day.
- ``estimability``: for each score year Y, the signed events (tone_rel measured, as in the
  ml session's ``kpr.scores.sensitivity.window_profiles``) of the window [Y-2, Y], against
  the ml minimum ``scores.min_signed_events`` of config/params/ml.yaml.

The test period stays closed until the user's written M12 go (§9.5): test rows show row
counts only (kept, with tone), never signs, CARs or estimability.

``python -m kpr.validation.tone_coverage`` prints both tables and writes
`processed/validation/tone_coverage.csv` and `tone_estimability.csv` (real data only;
``--out-dir`` otherwise; ``--events`` to read another events file, e.g. a robustness run).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from kpr.build import events as E
from kpr.utils.logging import get_logger

log = get_logger(__name__)

OPEN_SPLITS = ("train", "validation")
CLOSED_SPLITS = ("test",)
SOURCE_ORDER = ("negative", "neutral_tone", "positive", "finbert_negative", "finbert_positive",
                "neutral_no_tone")
COUNT_COLUMNS = ["kept", "with_tone", "share_tone", *SOURCE_ORDER, "news_confirmed"]


def sign_detail(events: pd.DataFrame) -> pd.Series:
    """Sign split by its source, from the frozen columns sign and tone_rel.

    With tone_rel: negative / neutral_tone / positive. Without: finbert_negative /
    finbert_positive (QR2 fallback), else neutral_no_tone.
    """
    has_tone = events["tone_rel"].notna().to_numpy()
    sign = events["sign"].astype(str).to_numpy()
    out = np.where(has_tone, np.where(sign == "neutral", "neutral_tone", sign),
                   np.where(sign == "neutral", "neutral_no_tone", "finbert_" + sign))
    return pd.Series(out, index=events.index, name="sign_detail")


def news_confirmed(events: pd.DataFrame, params: Mapping | None = None) -> pd.Series:
    """True when the event's first day meets the news rule of §7.2 (robustness variant).

    The robustness run ``robustness.news_confirmed`` re-detects shocks with the rule on every
    peak day, so its clusters can differ slightly; this flag only counts, on the main sample,
    how many events the rule would keep.
    """
    rule = (params or E.load_params())["robustness"]["news_confirmed"]
    ok = events["z_news"].astype(float) > rule["z_news_min"]
    ok &= events["n_articles"].astype(float) >= rule["min_articles"]
    return ok.fillna(False).rename("news_confirmed")


def _kept(events: pd.DataFrame) -> pd.DataFrame:
    return events[~events["excluded"].astype(bool)].copy()


def coverage_table(events: pd.DataFrame, by: str = "split",
                   params: Mapping | None = None) -> pd.DataFrame:
    """Kept events per `by` ("split" or "year" of J0) with tone and sign counts.

    Rows of the closed test period keep only `kept` and `with_tone`.
    """
    ev = _kept(events)
    ev["sign_detail"] = sign_detail(ev)
    ev["news_confirmed"] = news_confirmed(ev, params)
    ev["year"] = pd.to_datetime(ev["j0"]).dt.year
    rows = {}
    for key, g in ev.groupby(by, sort=True):
        row = {"kept": len(g), "with_tone": int(g["tone_rel"].notna().sum())}
        row["share_tone"] = row["with_tone"] / row["kept"] if row["kept"] else np.nan
        counts = g["sign_detail"].value_counts()
        row.update({s: int(counts.get(s, 0)) for s in SOURCE_ORDER})
        row["news_confirmed"] = int(g["news_confirmed"].sum())
        if g["split"].isin(CLOSED_SPLITS).any():
            row.update({c: np.nan for c in COUNT_COLUMNS if c not in ("kept", "with_tone")})
        rows[key] = row
    table = pd.DataFrame.from_dict(rows, orient="index", columns=COUNT_COLUMNS)
    if by == "split":
        order = [s for s in (*OPEN_SPLITS, "reserved", *CLOSED_SPLITS) if s in table.index]
        table = table.reindex(order + [s for s in table.index if s not in order])
    table.index.name = by
    return table


def min_signed_events(path: Path | None = None) -> int:
    """The ml minimum of signed events per score window (config/params/ml.yaml)."""
    path = path or E.REPO_ROOT / "config" / "params" / "ml.yaml"
    with open(path, encoding="utf-8") as f:
        return int(yaml.safe_load(f)["scores"]["min_signed_events"])


def estimability(events: pd.DataFrame, params: Mapping | None = None, *,
                 min_signed: int | None = None, window: int = 3) -> pd.DataFrame:
    """Per score year Y: signed events (tone_rel measured) of the window [Y-2, Y].

    Only years whose window lies in the open period (train + validation) are listed: a
    window that reaches the test years waits for the M12 go. ``train_only`` marks windows
    entirely inside the training years, on which the models are fitted.
    """
    params = params or E.load_params()
    min_signed = min_signed_events() if min_signed is None else min_signed
    train_end = pd.Timestamp(params["splits"]["train"][1]).year
    open_end = pd.Timestamp(params["splits"]["validation"][1]).year
    ev = _kept(events)
    ev = ev[ev["split"].isin(OPEN_SPLITS)]
    years = pd.to_datetime(ev["j0"]).dt.year
    if years.empty:
        return pd.DataFrame(columns=["window", "kept", "signed", "negative", "positive",
                                     "estimable", "train_only"])
    rows = []
    for year in range(int(years.min()), open_end + 1):
        sel = ev[years.between(year - window + 1, year)]
        tone = sel["tone_rel"].notna()
        signs = sel.loc[tone, "sign"]
        rows.append({"year": year, "window": f"{year - window + 1}-{year}", "kept": len(sel),
                     "signed": int(tone.sum()), "negative": int((signs == "negative").sum()),
                     "positive": int((signs == "positive").sum()),
                     "estimable": int(tone.sum()) >= max(min_signed, 1),
                     "train_only": year <= train_end})
    return pd.DataFrame(rows).set_index("year")


def verdict(table: pd.DataFrame, min_signed: int) -> str:
    """One sentence on where S- / S+ (and H2, which rests on them) can be estimated."""
    train = table[table["train_only"]]
    ok = table.index[table["estimable"]].tolist()
    best = int(train["signed"].max()) if len(train) else 0
    parts = [f"training windows: at most {best} signed events per window (minimum "
             f"{min_signed}), "
             + ("S-/S+ estimable in some" if train["estimable"].any() else
                "S-/S+ and H2 not estimable on the training period")]
    parts.append("estimable score years (open period): "
                 + (", ".join(map(str, ok)) if ok else "none"))
    return "; ".join(parts)


def main(argv: list[str] | None = None) -> int:
    from kpr.utils.io import data_dir, read_table, use_fixtures

    parser = argparse.ArgumentParser(prog="python -m kpr.validation.tone_coverage",
                                     description="Tone coverage and sign counts (QR3).")
    parser.add_argument("--events", type=Path, help="events parquet (default: events table)")
    parser.add_argument("--out-dir", type=Path, help="default: processed/validation/")
    args = parser.parse_args(argv)

    params = E.load_params()
    events = pd.read_parquet(args.events) if args.events else read_table("events")
    by_split = coverage_table(events, "split", params)
    by_year = coverage_table(events, "year", params)
    est = estimability(events, params)
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 200):
        print("Kept events by split (test: row counts only)\n", by_split.to_string(), sep="")
        print("\nKept events by year of J0\n", by_year.to_string(), sep="")
        print(f"\nS-/S+ estimability (min {min_signed_events()} signed events per window)\n",
              est.to_string(), sep="")
    print("\n" + verdict(est, min_signed_events()))

    out_dir = args.out_dir
    if out_dir is None and not use_fixtures():
        out_dir = data_dir() / "processed" / "validation"
    if out_dir is None:
        log.info("fixtures: nothing written (pass --out-dir)")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat({"split": by_split, "year": by_year}, names=["by", "key"]).to_csv(
        out_dir / "tone_coverage.csv")
    est.to_csv(out_dir / "tone_estimability.csv")
    log.info("wrote %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
