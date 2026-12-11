"""Export result files for the Streamlit app into app/data/.

Owner: ml session. Task M13 in PARALLEL_SESSIONS.md §7. Dossier §12.3, §12.4, §10.7.

The app never computes anything (§12.3): this command copies the precomputed results it
needs into app/data/, in the format checked by app/common.py:
  scores.parquet    the `scores` table
  events.parquet    the `events` table plus `car_pred`, the best model's prediction
  daily.parquet     views, adjusted close and market-adjusted return of tracked persons
  benchmark.parquet V, its volatility-only benchmark and the gap (kpr.scores.benchmark)
  entities.parquet  display names, role, founder, region, sector, group
  meta.json         origin, export date, and the sanity checks of §10.7
  case_study.json   the Nvidia 2026 case (Q12 events + 2026 prices), when its data exists
  headlines.parquet what the press said on the shown shocks' day and the day before: titles
                    of data's frozen `headlines` table (FNSPID and GKG; source = domain or
                    "FNSPID", no URL), and the GDELT article links of `gdelt_articles` once
                    its contract is merged (url, source = domain, tone, empty title)
  meta.json also records `gdelt_from`, the first day GDELT covers (tone or links)

Run: python -m kpr.scores.export_app [--out DIR]
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from kpr.scores.benchmark import COLUMNS as BENCH_COLUMNS
from kpr.scores.benchmark import KEY, summary
from kpr.utils.logging import get_logger

log = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[3]
APP_DATA = REPO_ROOT / "app" / "data"
LOW_CONFIDENCE = 8  # dossier §10.7, §12.4


def _yaml_list(name: str, key: str) -> list[dict]:
    raw = yaml.safe_load((REPO_ROOT / "config" / name).read_text(encoding="utf-8")) or {}
    return raw.get(key) or []


def build_entities(scores: pd.DataFrame, mandates: pd.DataFrame, persons: list[dict],
                   companies: list[dict]) -> pd.DataFrame:
    """One row per tracked (person, company): names from the configs, role from mandates."""
    pairs = scores[["person_id", "company_id"]].drop_duplicates()
    names = {}
    for p in persons:  # the English Wikipedia title is the display name
        title = (p.get("wiki_pages") or {}).get("en")
        names[p["person_id"]] = p.get("name") or (title.replace("_", " ") if title else None)
    comp = {c["company_id"]: c for c in companies}
    last = mandates.sort_values("start").drop_duplicates(["person_id", "company_id"], keep="last")
    out = pairs.merge(last[["person_id", "company_id", "role", "founder"]], how="left")
    out["person_name"] = out["person_id"].map(names).fillna(
        out["person_id"].str.replace("_", " ").str.title())
    for col, key, default in (("company_name", "name", None), ("region", "region", "unknown"),
                              ("sector", "sector", "unknown"), ("group", "group", "unknown")):
        out[col] = out["company_id"].map(lambda c, k=key: comp.get(c, {}).get(k))
        out[col] = out[col].fillna(out["company_id"] if default is None else default)
    out["role"] = out["role"].fillna("other")
    out["founder"] = out["founder"].fillna(False).astype(bool)
    return out[["person_id", "person_name", "company_id", "company_name", "role", "founder",
                "region", "sector", "group"]]


def build_daily(panel: pd.DataFrame, prices: pd.DataFrame, market: pd.DataFrame,
                companies: list[dict], persons: pd.Series) -> pd.DataFrame:
    """Daily series of tracked persons; ar = stock return - its index return (beta = 1)."""
    index_of = {c["company_id"]: c.get("market_index") for c in companies}
    px = prices[["company_id", "date", "close_adj", "ret"]].copy()
    px["index_id"] = px["company_id"].map(index_of).astype(object)  # NaN if no index
    mk = market[["index_id", "date", "ret"]].rename(columns={"ret": "ret_mkt"})
    px = px.merge(mk, on=["index_id", "date"], how="left")
    px["ar"] = px["ret"] - px["ret_mkt"]
    daily = panel.loc[panel["person_id"].isin(persons), ["person_id", "date", "company_id",
                                                         "views"]]
    daily = daily.merge(px[["company_id", "date", "close_adj", "ar"]], how="left")
    return daily.sort_values(["person_id", "date"]).reset_index(drop=True)


def test_start() -> pd.Timestamp:
    """First day of the test split (config/params/quant.yaml `splits.test`)."""
    quant = yaml.safe_load((REPO_ROOT / "config" / "params" / "quant.yaml")
                           .read_text(encoding="utf-8"))
    return pd.Timestamp(quant["splits"]["test"][0])


def hide_test_years(frames: dict[str, pd.DataFrame], start: pd.Timestamp) -> dict:
    """Drop every event of the test split and everything dated from `start` on.

    The test years stay closed until the final evaluation (M12): the app must not show any
    event or abnormal return from them, whatever the event's split (reserved ones included).
    """
    out = dict(frames)
    ev = out["events"]
    keep = (ev["split"] != "test") & (pd.to_datetime(ev["j0"]) < start)
    out["events"] = ev[keep].reset_index(drop=True)
    out["daily"] = out["daily"][out["daily"]["date"] < start].reset_index(drop=True)
    log.info("test years hidden from %s: %d events and %d daily rows dropped",
             start.date(), int((~keep).sum()), len(frames["daily"]) - len(out["daily"]))
    return out


def build_benchmark(scores: pd.DataFrame, bench: pd.DataFrame | None) -> pd.DataFrame:
    """Benchmark rows of the exported scores; empty columns when it was not computed.

    Refuses a benchmark computed next to another V than the one in `scores` (the guard against
    mixing value.parquet and scores.parquet from different runs).
    """
    if bench is None:
        out = scores[[*KEY, "v_pct", "v_lo", "v_hi"]].copy()
        for c in BENCH_COLUMNS:
            if c not in out:
                out[c] = np.nan
        return out[BENCH_COLUMNS]
    check = scores[[*KEY, "v_pct"]].merge(bench[[*KEY, "v_pct"]], on=KEY, how="left",
                                          suffixes=("", "_bench"))
    if not np.allclose(check["v_pct"], check["v_pct_bench"], equal_nan=True):
        raise ValueError("value_benchmark.parquet was not computed with the V of `scores`: "
                         "re-run kpr.scores.value and kpr.scores.smoothing on the same events")
    return check[KEY].merge(bench, on=KEY, how="left")[BENCH_COLUMNS]


def build_events(events: pd.DataFrame, car_pred: pd.Series | None) -> pd.DataFrame:
    out = events.copy()
    if "car_pred" not in out or car_pred is not None:  # a snapshot keeps its own predictions
        out["car_pred"] = out["event_id"].map(car_pred) if car_pred is not None else np.nan
    # Predicted vs actual on the test split would be an evaluation: that is M12's, run once.
    out.loc[out["split"] == "test", "car_pred"] = np.nan
    return out


def app_case_study(store: Path) -> dict | None:
    """The Nvidia 2026 case for the app (kpr.scores.case_study), or None without its data.

    Needs data's interim/case_nvidia/ prices and market files; quant's
    processed/validation/case_nvidia.json is optional (it only adds the model verdict).
    """
    from kpr.scores.case_study import build_case_study
    from kpr.validation.case_nvidia import load_case_events

    case_dir = store / "interim" / "case_nvidia"
    files = {n: case_dir / f"{n}_2025_2026.parquet" for n in ("prices", "market")}
    if not all(f.exists() for f in files.values()):
        log.info("no case data under %s: case study left out", case_dir)
        return None
    quant_path = store / "processed" / "validation" / "case_nvidia.json"
    quant = (json.loads(quant_path.read_text(encoding="utf-8"))
             if quant_path.exists() else None)
    return build_case_study(load_case_events(), pd.read_parquet(files["prices"]),
                            pd.read_parquet(files["market"]), quant_case=quant)


def write_case_study(out_dir: Path, case: dict | None) -> None:
    case_path = out_dir / "case_study.json"
    if case is not None:
        case_path.write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8",
                             newline="\n")
    elif case_path.exists():
        case_path.unlink()  # never leave the demo case next to real results


# Headline comparison of the quant session (decisions/quant/2026-12-08-scar-robustness.md,
# line B): mean |SCAR| per company, real attention shocks against random dates.
ASSOCIATION_PLACEBO, ASSOCIATION_WINDOW = "random_dates", "[0,2]"


def association_from_quant(path: Path) -> dict | None:
    """Headline row of processed/validation/scar_robustness.csv for the Home page, or None.

    The row is (placebo random_dates, window [0,2]); both sides use train + validation only.
    """
    if not path.exists():
        return None
    table = pd.read_csv(path, dtype={"window": str})
    row = table[(table["placebo"] == ASSOCIATION_PLACEBO)
                & (table["window"] == ASSOCIATION_WINDOW)]
    if len(row) != 1:
        log.warning("%s has no single %s %s row", path, ASSOCIATION_PLACEBO, ASSOCIATION_WINDOW)
        return None
    r = row.iloc[0]
    return {"placebo": ASSOCIATION_PLACEBO, "window": ASSOCIATION_WINDOW,
            "companies": int(r["n_companies"]), "n_real": int(r["n_real"]),
            "n_placebo": int(r["n_placebo"]), "real": float(r["real_mean"]),
            "placebo_mean": float(r["placebo_mean"]), "gap": float(r["gap"]),
            "gap_lo": float(r["gap_lo"]), "gap_hi": float(r["gap_hi"]),
            "p_two_sided": float(r["p_wilcoxon"]),
            "source": "processed/validation/scar_robustness.csv"}


def refresh_association(out_dir: Path, association: dict | None) -> dict:
    """Rewrite only the "association" key of an existing meta.json (no full re-export)."""
    path = out_dir / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    if association is None:
        meta.pop("association", None)
    else:
        meta["association"] = association
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


# GDELT article links of the shock days (user request of 2026-12-11, MR3): data's sample of at
# most 20 URLs per person-day (tone-blind pick), as person_id, date, url, domain, tone. No title:
# the GKG gives none. They reach the app as app/data/headlines.parquet (optional `url` column of
# load_headlines), and only from the frozen table `gdelt_articles` (contract request
# coordination/inbox/user/2026-12-11-contract-gdelt-articles.md): never from data's raw files.
ARTICLE_COLUMNS = ["person_id", "date", "url", "domain", "tone"]
HEADLINE_COLUMNS = ["person_id", "date", "title", "source", "url", "tone"]
ARTICLES_PER_DAY = 5


def _domain(url: str) -> str:
    from urllib.parse import urlsplit

    host = (urlsplit(str(url)).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def _plain_day(dates: pd.Series) -> pd.Series:
    """Dates as naive UTC days."""
    d = pd.to_datetime(dates)
    return (d.dt.tz_convert(None) if d.dt.tz is not None else d).dt.normalize()


def load_gdelt_articles() -> pd.DataFrame | None:
    """The frozen `gdelt_articles` table, or None while its contract or data's run is missing."""
    from kpr.schemas import TABLES
    from kpr.utils.io import read_table

    if "gdelt_articles" not in TABLES:
        log.info("no `gdelt_articles` table in the contracts yet: no article links exported")
        return None
    try:
        df = read_table("gdelt_articles")
    except FileNotFoundError as err:
        log.warning("gdelt_articles not written yet: no article links exported (%s)", err)
        return None
    return normalise_articles(df)


def normalise_articles(df: pd.DataFrame) -> pd.DataFrame:
    """person_id, date (naive UTC day), url, domain, tone."""
    df = df.copy()
    if "domain" not in df:
        df["domain"] = df["url"].map(_domain)
    if "tone" not in df:
        df["tone"] = np.nan
    df["date"] = _plain_day(df["date"])
    return df[ARTICLE_COLUMNS]


def gdelt_start(articles: pd.DataFrame | None,
                events: pd.DataFrame | None = None) -> pd.Timestamp | None:
    """First day GDELT covers: 1 January of the first year with an article link or a tone.

    tone_rel has a single source, GDELT (FNSPID has no tone), so a toned event dates the
    coverage even in a year whose article links were not kept (2022, queried before the
    sample existed).
    """
    days = []
    if articles is not None and not articles.empty:
        days.append(articles["date"].min())
    if events is not None and "tone_rel" in events and events["tone_rel"].notna().any():
        days.append(pd.to_datetime(events.loc[events["tone_rel"].notna(), "j0"]).min())
    if not days:
        return None
    return pd.Timestamp(year=int(min(days).year), month=1, day=1)


def shock_days(events: pd.DataFrame) -> pd.DataFrame:
    """(person_id, date) of each event's UTC spike day and the day before."""
    day = _plain_day(events["date_utc"] if "date_utc" in events else events["j0"])
    return pd.concat([pd.DataFrame({"person_id": events["person_id"].to_numpy(),
                                    "date": (day - pd.Timedelta(days=k)).to_numpy()})
                      for k in (0, 1)]).drop_duplicates()


def build_titles(headlines: pd.DataFrame | None, events: pd.DataFrame,
                 limit: int = ARTICLES_PER_DAY) -> pd.DataFrame:
    """Titles of data's frozen `headlines` table on each shown shock's day and the day before.

    At most `limit` per person-day, one per outlet first, then headline_id order (tone-blind).
    `source` "gkg:<domain>" becomes the domain, "fnspid:..." becomes "FNSPID". No URL: the
    table has none (links come from `gdelt_articles`, contract #118).
    """
    if headlines is None or headlines.empty or events.empty:
        return pd.DataFrame(columns=HEADLINE_COLUMNS)
    h = headlines.assign(date=_plain_day(headlines["date"]))
    out = h.merge(shock_days(events), on=["person_id", "date"])
    out = out[out["title"].fillna("").str.strip() != ""]
    parts = out["source"].fillna("").str.partition(":")
    out = out.assign(source=np.where(parts[0] == "gkg", parts[2],
                                     np.where(parts[0] == "fnspid", "FNSPID", out["source"])))
    out = out.sort_values(["person_id", "date", "headline_id"])
    out["_dup"] = out.duplicated(["person_id", "date", "source"])
    out = out.sort_values(["person_id", "date", "_dup", "headline_id"], kind="stable")
    out = out.groupby(["person_id", "date"]).head(limit)
    return out.assign(url="", tone=np.nan)[HEADLINE_COLUMNS].reset_index(drop=True)


def build_articles(articles: pd.DataFrame | None, events: pd.DataFrame,
                   limit: int = ARTICLES_PER_DAY) -> pd.DataFrame:
    """Links of each shown shock's UTC day and the day before, at most `limit` per person-day.

    Only http(s) URLs. The pick is tone-blind and stable: one article per domain first, in URL
    order, then the rest, so a day is not filled by one outlet.
    """
    if articles is None or articles.empty or events.empty:
        return pd.DataFrame(columns=ARTICLE_COLUMNS)
    out = articles.merge(shock_days(events), on=["person_id", "date"])
    out = out[out["url"].astype(str).str.match(r"https?://", case=False)]
    out = out.drop_duplicates(["person_id", "date", "url"]).sort_values(
        ["person_id", "date", "url"])
    out["_dup"] = out.duplicated(["person_id", "date", "domain"])
    out = out.sort_values(["person_id", "date", "_dup", "url"], kind="stable")
    out = out.groupby(["person_id", "date"]).head(limit)
    return out[ARTICLE_COLUMNS].reset_index(drop=True)


def as_headlines(links: pd.DataFrame) -> pd.DataFrame:
    """Article links in the app's headlines format: empty title, source = domain."""
    out = links.assign(title="", source=links["domain"])
    return out[HEADLINE_COLUMNS].reset_index(drop=True)


def sanity_checks(scores: pd.DataFrame, entities: pd.DataFrame) -> dict:
    """§10.7 checks, recorded in meta.json and logged (never silently 'fixed')."""
    latest = scores.loc[scores.groupby(["person_id", "company_id"])["year"].idxmax()]
    latest = latest.merge(entities[["person_id", "company_id", "group"]], how="left")
    top = latest.sort_values("v_pct", ascending=False).head(10)
    by_group = latest.groupby("group")["v_pct"].mean().round(3).to_dict()
    suspicious = latest[(latest["v_pct"] > latest["v_pct"].quantile(0.75))
                        & (latest["pi_share"] < 0.01)]
    checks = {
        "top10_control_group": int((top["group"] == "control").sum()),
        "mean_v_by_group": by_group,
        "low_confidence_person_years": int((scores["n_events"] < LOW_CONFIDENCE).sum()),
        "high_v_low_pi": suspicious["person_id"].tolist(),
    }
    if checks["top10_control_group"]:
        log.warning("control-group persons in the top 10 by V: look for a bug first (§10.7)")
    if checks["high_v_low_pi"]:
        log.warning("high V with Pi ~ 0, to investigate: %s", checks["high_v_low_pi"])
    return checks


def export(out_dir: Path, tables: dict[str, pd.DataFrame], persons: list[dict],
           companies: list[dict], car_pred: pd.Series | None, case: dict | None,
           source: str, demo: bool = False, calibration: dict | None = None,
           bench: pd.DataFrame | None = None,
           hidden_from: pd.Timestamp | None = None,
           association: dict | None = None,
           articles: pd.DataFrame | None = None,
           headlines: pd.DataFrame | None = None) -> dict:
    scores = tables["scores"]
    entities = build_entities(scores, tables["mandates"], persons, companies)
    frames = {
        "scores": scores,
        "events": build_events(tables["events"], car_pred),
        "daily": build_daily(tables["panel"], tables["prices"], tables["market"], companies,
                             scores["person_id"].unique()),
        "entities": entities,
        "benchmark": build_benchmark(scores, bench),
    }
    if hidden_from is not None:
        frames = hide_test_years(frames, hidden_from)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
    links = build_articles(articles, frames["events"])
    titles = build_titles(headlines, frames["events"])
    if hidden_from is not None:
        links = links[links["date"] < hidden_from].reset_index(drop=True)
        titles = titles[titles["date"] < hidden_from].reset_index(drop=True)
    news_path = out_dir / "headlines.parquet"
    parts = [df for df in (titles, as_headlines(links)) if len(df)]
    if parts:
        pd.concat(parts, ignore_index=True).to_parquet(news_path, index=False)
    elif news_path.exists():
        news_path.unlink()  # never leave titles or links of another run next to these results
    meta = {"source": source, "demo": demo, "exported_at": date.today().isoformat(),
            "years": [int(scores["year"].min()), int(scores["year"].max())],
            "checks": sanity_checks(scores, entities)}
    if calibration:
        meta["v_calibration"] = calibration
    if hidden_from is not None:
        meta["hidden_from"] = hidden_from.date().isoformat()
    if stats := summary(frames["benchmark"]):
        meta["v_benchmark"] = stats
    if association:
        meta["association"] = association
    if (start := gdelt_start(articles, frames["events"])) is not None:
        meta["gdelt_from"] = start.date().isoformat()
        meta["gdelt_articles"] = {
            "links": len(links),
            "person_days": int(links[["person_id", "date"]].drop_duplicates().shape[0]),
            "years": ([] if articles is None
                      else sorted(int(y) for y in articles["date"].dt.year.unique()))}
    if headlines is not None:
        meta["headline_titles"] = {"titles": len(titles), "person_days": int(
            titles[["person_id", "date"]].drop_duplicates().shape[0])}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_case_study(out_dir, case)
    sizes = {n: f"{(out_dir / f'{n}.parquet').stat().st_size / 1e6:.2f} MB" for n in frames}
    log.info("exported to %s: %s", out_dir, sizes)
    return meta


def best_model_predictions(events: pd.DataFrame) -> pd.Series | None:
    """car_pred per event from the M7 best model, if the models exist."""
    import joblib

    from kpr.models.baselines import load_features
    from kpr.utils.io import data_dir

    models = data_dir() / "processed" / "models"
    best = models / "best_models.json"
    if not best.exists():
        log.warning("no M7 model: car_pred left empty")
        return None
    name = json.loads(best.read_text(encoding="utf-8"))["car_signed"]
    model = joblib.load(models / f"car_signed__{name}.joblib")
    features = load_features(events)
    cols = [c for c in features.columns if c != "event_id"]
    return pd.Series(model.predict(features[cols]), index=features["event_id"])


def main(argv: list[str] | None = None) -> int:
    from kpr.utils.io import data_dir, read_table, use_fixtures

    parser = argparse.ArgumentParser(description="Export app data (dossier §12.3)")
    parser.add_argument("--out", type=Path, default=None, help="default: app/data/")
    parser.add_argument("--events", type=Path, default=None,
                        help="events snapshot behind the published V (keeps its car_pred)")
    parser.add_argument("--association-only", action="store_true",
                        help="only refresh the headline comparison in meta.json")
    parser.add_argument("--case-only", action="store_true",
                        help="only rebuild case_study.json (Nvidia 2026 case)")
    args = parser.parse_args(argv)
    # Fixture guard first: a fixture run never needs KPR_DATA_DIR nor touches app/data.
    if use_fixtures() and args.out is None:
        log.error("fixture run: pass --out so the app's data folder is not overwritten")
        return 2
    association = None if use_fixtures() else association_from_quant(
        data_dir() / "processed" / "validation" / "scar_robustness.csv")
    if args.association_only:
        meta = refresh_association(args.out or APP_DATA, association)
        log.info("meta.json association: %s", meta.get("association"))
        return 0
    case = None if use_fixtures() else app_case_study(data_dir())
    if args.case_only:
        write_case_study(args.out or APP_DATA, case)
        log.info("case_study.json: %s", "written" if case else "removed (no case data)")
        return 0
    tables = {n: read_table(n) for n in ("scores", "events", "mandates", "panel", "prices",
                                         "market")}
    if args.events:
        tables["events"] = pd.read_parquet(args.events)
    car_pred = (None if use_fixtures() or args.events
                else best_model_predictions(tables["events"]))
    value_path = None if use_fixtures() else data_dir() / "processed" / "scores" / "value.parquet"
    calibration = None
    if value_path is not None and value_path.exists():
        v = pd.read_parquet(value_path, columns=["lambda", "lambda_n"])
        calibration = {"lambda": float(v["lambda"].iloc[0]),
                       "departures": int(v["lambda_n"].iloc[0])}
    bench_path = None if value_path is None else value_path.with_name(
        "value_benchmark.parquet")
    bench = (pd.read_parquet(bench_path)
             if bench_path is not None and bench_path.exists() else None)
    articles = None if use_fixtures() else load_gdelt_articles()
    headlines = read_table("headlines")  # frozen table of data (FNSPID and GKG titles)
    log.info("GDELT article links: %s", "none" if articles is None else f"{len(articles):,}")
    export(args.out or APP_DATA, tables, _yaml_list("persons.yaml", "persons"),
           _yaml_list("universe.yaml", "companies"), car_pred, case,
           source="synthetic test fixtures" if use_fixtures() else "pipeline results",
           demo=use_fixtures(), calibration=calibration, bench=bench,
           hidden_from=test_start(), association=association, articles=articles,
           headlines=headlines)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
