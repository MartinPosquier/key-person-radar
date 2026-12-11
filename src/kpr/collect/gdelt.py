"""Aggregate GDELT GKG per person and day via BigQuery (dry run first).

Owner: data session. Task D5, D8 in PARALLEL_SESSIONS.md §7. Dossier §5.3, §6.4.

Economy rules of dossier §5.3, all enforced here:

1. the partitioned table is filtered on its partition column (`_PARTITIONTIME`);
2. only four columns are read: DATE, Persons, V2Tone, DocumentIdentifier;
3. `--dry-run` estimates the bytes of one month and extrapolates to the whole period before
   anything is run for real;
4. one query per year for all persons at once, aggregated per person and day in BigQuery, so
   that only a small table is downloaded;
5. every real query carries `maximum_bytes_billed`, so BigQuery refuses it rather than bill
   more than the dry run announced (set a billing cap at 0 in the project as well).

Commands:
  python -m kpr.collect.gdelt --dry-run 2019-06    # D5: estimate, extrapolate, apply the rule
  python -m kpr.collect.gdelt --year 2019          # D8: one real query, cached in raw/gdelt/
  python -m kpr.collect.gdelt --build              # D8: gdelt_daily table from the cache
  python -m kpr.collect.gdelt --articles           # gdelt_articles from the cached links
  python -m kpr.collect.gdelt --doc-api 2024 2025  # D8 without BigQuery: DOC API counts, tone
  # Possible extension (needs the user's go): DOC API from 2017, i.e. set
  # news.doc_api_start: "2017-01-01" in config/params/data.yaml, then
  #   python -m kpr.collect.gdelt --doc-api 2017 2018 2019 2020 2021 2022 2023 2024 2025 \
  #       --only-needed
  # Every answer is cached; after 3 refusals in a row the run stops cleanly (exit code 2)
  # and the same command resumes later.

Since 2026-12-11 (user decision: GKG for 2022-2025 only), --build keeps the older news
(FNSPID titles) before the first cached GKG year and the GKG aggregates from then on, and
records that switch (`bigquery_start`) in gdelt_daily's collection log for the panel. Each
yearly query also keeps up to ARTICLES_PER_DAY article URLs per person-day with their tone
(raw/gdelt/articles_<year>.parquet), at no extra byte, for the app's shock context.

Without BigQuery (user's decision of 2026-11-28), --build combines FNSPID title counts
(kpr.collect.fnspid --daily, until 2023) with the GDELT DOC 2.0 API (2024-2025: daily article
counts and average tone; the API covers 2017 onward). tone_neg_share and tone_std stay
missing on this route, and FNSPID gives no tone at all (FinBERT tone comes from task M5).

Needs GCP_PROJECT in .env and Google application-default credentials
(`gcloud auth application-default login`).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import pandas as pd
import requests

from kpr.collect.common import (
    append_collection_log,
    cache_key,
    load_params,
    load_persons,
)
from kpr.utils.io import raw_dir, write_table
from kpr.utils.logging import get_logger

log = get_logger(__name__)

TABLE = "gdelt-bq.gdeltv2.gkg_partitioned"
GKG_START = "2015-02-19"  # first day of GDELT 2.0 GKG
TIB = 1024**4

QUERY = """
WITH aliases AS (
  SELECT person_id, alias
  FROM UNNEST([{aliases}]) AS a
),
mentions AS (
  SELECT DISTINCT
    a.person_id,
    PARSE_DATE('%Y%m%d', SUBSTR(CAST(g.DATE AS STRING), 1, 8)) AS day,
    g.DocumentIdentifier AS url,
    SAFE_CAST(SPLIT(g.V2Tone, ',')[SAFE_OFFSET(0)] AS FLOAT64) AS tone
  FROM `{table}` AS g, UNNEST(SPLIT(LOWER(g.Persons), ';')) AS name
  JOIN aliases AS a ON TRIM(name) = a.alias
  WHERE g._PARTITIONTIME >= TIMESTAMP('{start}')
    AND g._PARTITIONTIME < TIMESTAMP('{end}')
)
SELECT
  person_id,
  day AS date,
  COUNT(DISTINCT url) AS n_articles,
  AVG(tone) AS tone_mean,
  SAFE_DIVIDE(COUNTIF(tone < 0), COUNT(tone)) AS tone_neg_share,
  STDDEV_SAMP(tone) AS tone_std{articles}
FROM mentions
GROUP BY person_id, day
"""

# Article sample kept with each person-day (for the app's shock context): a deterministic,
# tone-blind pick of at most `n` URLs with their tone. It reads no new column, so the bytes
# scanned (and billed) do not change; only the small result grows.
ARTICLES = """,
  ARRAY_AGG(STRUCT(url, tone) ORDER BY FARM_FINGERPRINT(url) LIMIT {n}) AS articles"""
ARTICLES_PER_DAY = 20

# Titles of the same article sample (same tone-blind pick by URL fingerprint). The title is
# only in the heavy Extras column (<PAGE_TITLE>...</PAGE_TITLE>), so this query reads five
# columns and costs much more: dry run first, run only within the agreed budget.
TITLE_QUERY = """
WITH aliases AS (
  SELECT person_id, alias
  FROM UNNEST([{aliases}]) AS a
),
mentions AS (
  SELECT DISTINCT
    a.person_id,
    PARSE_DATE('%Y%m%d', SUBSTR(CAST(g.DATE AS STRING), 1, 8)) AS day,
    g.DocumentIdentifier AS url,
    SAFE_CAST(SPLIT(g.V2Tone, ',')[SAFE_OFFSET(0)] AS FLOAT64) AS tone,
    REGEXP_EXTRACT(g.Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>') AS title
  FROM `{table}` AS g, UNNEST(SPLIT(LOWER(g.Persons), ';')) AS name
  JOIN aliases AS a ON TRIM(name) = a.alias
  WHERE g._PARTITIONTIME >= TIMESTAMP('{start}')
    AND g._PARTITIONTIME < TIMESTAMP('{end}')
)
SELECT
  person_id,
  day AS date,
  ARRAY_AGG(STRUCT(url, tone, title) ORDER BY FARM_FINGERPRINT(url) LIMIT {n}) AS articles
FROM mentions
GROUP BY person_id, day
"""


def alias_rows(persons: list[dict]) -> list[tuple[str, str]]:
    """Unique (person_id, alias) pairs; an alias shared by two persons is dropped (§4.5)."""
    pairs = {(p["person_id"], a.strip().lower())
             for p in persons for a in (p.get("aliases") or []) if a.strip()}
    owners: dict[str, set[str]] = {}
    for pid, alias in pairs:
        owners.setdefault(alias, set()).add(pid)
    ambiguous = {a for a, o in owners.items() if len(o) > 1}
    if ambiguous:
        log.warning("aliases shared by several persons, dropped: %s", sorted(ambiguous))
    return sorted((pid, a) for pid, a in pairs if a not in ambiguous)


def build_query(pairs: list[tuple[str, str]], start: str, end: str,
                articles: int = 0) -> str:
    """The aggregation query; `articles` > 0 adds a sample of that many URLs per person-day."""
    def lit(text: str) -> str:
        return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"

    structs = ", ".join(f"STRUCT({lit(pid)} AS person_id, {lit(a)} AS alias)" for pid, a in pairs)
    extra = ARTICLES.format(n=int(articles)) if articles > 0 else ""
    return QUERY.format(aliases=structs, table=TABLE, start=start, end=end, articles=extra)


def extrapolate(month_bytes: int, month: str, period_start: str, period_end: str) -> float:
    """Scale one month's scanned bytes to the whole period, pro rata of days."""
    m0 = pd.Timestamp(month + "-01")
    days_month = (m0 + pd.offsets.MonthBegin(1) - m0).days
    days_total = (pd.Timestamp(period_end) - pd.Timestamp(period_start)).days + 1
    return month_bytes * days_total / days_month


def decide(total_bytes: float, free_quota_bytes: float, max_share: float) -> str:
    """Rule of task D5: under max_share of the free quota -> GDELT, otherwise FNSPID."""
    return "GDELT" if total_bytes < max_share * free_quota_bytes else "FNSPID"


def _client():
    project = os.environ.get("GCP_PROJECT", "").strip()
    if not project:
        raise RuntimeError("GCP_PROJECT is empty in .env (see coordination/inbox/user/)")
    from google.cloud import bigquery

    return bigquery.Client(project=project), bigquery


def dry_run_bytes(sql: str) -> int:
    client, bq = _client()
    job = client.query(sql, job_config=bq.QueryJobConfig(dry_run=True, use_query_cache=False))
    return int(job.total_bytes_processed)


def title_query(year: int, pairs: list[tuple[str, str]], n: int = ARTICLES_PER_DAY) -> str:
    """Titles of the article sample of one year (reads Extras on top of the four columns)."""
    def lit(text: str) -> str:
        return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"

    structs = ", ".join(f"STRUCT({lit(pid)} AS person_id, {lit(a)} AS alias)" for pid, a in pairs)
    return TITLE_QUERY.format(aliases=structs, table=TABLE, n=int(n),
                              start=max(f"{year}-01-01", GKG_START), end=f"{year + 1}-01-01")


def year_query(year: int, pairs: list[tuple[str, str]], articles: int = 0) -> str:
    return build_query(pairs, max(f"{year}-01-01", GKG_START), f"{year + 1}-01-01", articles)


def year_cap(estimate: int, max_bytes: int) -> int:
    """maximum_bytes_billed just above a year's dry-run estimate (never above `max_bytes`).

    BigQuery bills whole megabytes (10 MB minimum per table), so the cap leaves 0.5 % plus
    100 MB of room over the estimate: enough for the rounding, too little for a surprise.
    """
    return min(int(estimate * 1.005) + 100 * 1024**2, max_bytes)


def dry_run_years(years: list[int], pairs: list[tuple[str, str]]) -> dict[int, int]:
    """Exact bytes of each yearly query (dry runs are free and read nothing)."""
    return {y: dry_run_bytes(year_query(y, pairs)) for y in years}


def plain_dates(df: pd.DataFrame) -> pd.DataFrame:
    """`date` as datetime64. BigQuery returns the db_dtypes extension type `dbdate`, which
    pandas stores in the parquet metadata: a later reader without db_dtypes imported fails
    ("data type 'dbdate' not understood")."""
    return df.assign(date=pd.to_datetime(df["date"].astype(str)))


def read_raw_year(path) -> pd.DataFrame:
    """A cached yearly file, readable whether or not its metadata names `dbdate`."""
    import pyarrow.parquet as pq

    return plain_dates(pq.read_table(path).to_pandas(ignore_metadata=True))


def write_raw_year(df: pd.DataFrame, path) -> None:
    tmp = path.with_suffix(".tmp")
    plain_dates(df).to_parquet(tmp, index=False)
    os.replace(tmp, path)


def url_domain(url: str) -> str:
    """Host of a URL, lower case, without a leading "www."."""
    from urllib.parse import urlsplit

    host = (urlsplit(str(url)).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def explode_articles(df: pd.DataFrame) -> pd.DataFrame:
    """One row per sampled article: person_id, date, url, domain, tone (no title)."""
    cols = ["person_id", "date", "url", "domain", "tone"]
    if "articles" not in df.columns or df.empty:
        return pd.DataFrame(columns=cols)
    rows = [(r.person_id, r.date, a["url"], a.get("tone"))
            for r in df[["person_id", "date", "articles"]].itertuples(index=False)
            if r.articles is not None for a in r.articles if a and a.get("url")]
    out = pd.DataFrame(rows, columns=["person_id", "date", "url", "tone"])
    out = out.drop_duplicates(["person_id", "date", "url"]).reset_index(drop=True)
    out["domain"] = out["url"].map(url_domain)
    out["tone"] = out["tone"].astype(float)
    return out[cols]


def run_year(year: int, pairs: list[tuple[str, str]], max_bytes: int) -> pd.DataFrame:
    """One real query for one year, unless the year is cached (one pass only, never rerun)."""
    path = raw_dir("gdelt") / f"{year}.parquet"
    if path.exists():
        log.info("%d: cached, not queried again", year)
        return read_raw_year(path)
    sql = year_query(year, pairs, ARTICLES_PER_DAY)
    estimate = dry_run_bytes(sql)
    if estimate > max_bytes:
        raise RuntimeError(f"{year}: dry run says {estimate / 1e9:.1f} GB > cap "
                           f"{max_bytes / 1e9:.1f} GB, not run")
    cap = year_cap(estimate, max_bytes)
    log.info("%d: dry run %.2f GB, maximum_bytes_billed %.2f GB", year, estimate / 1e9,
             cap / 1e9)
    client, bq = _client()
    job = client.query(sql, job_config=bq.QueryJobConfig(maximum_bytes_billed=cap))
    # Plain REST download (no BigQuery Storage API, which is billed separately).
    df = plain_dates(job.result().to_dataframe(create_bqstorage_client=False))
    links = explode_articles(df)
    # The article sample is written first: the yearly file marks the year as done.
    write_raw_year(links, raw_dir("gdelt") / f"articles_{year}.parquet")
    df = df.drop(columns=["articles"], errors="ignore")
    write_raw_year(df, path)
    append_collection_log("gdelt", year=year, rows=len(df), bytes_estimated=estimate,
                          bytes_cap=cap, bytes_processed=job.total_bytes_processed,
                          bytes_billed=job.total_bytes_billed, aliases=len(pairs),
                          article_links=len(links))
    log.info("%d: %d rows, %.2f GB processed, %.2f GB billed", year, len(df),
             (job.total_bytes_processed or 0) / 1e9, (job.total_bytes_billed or 0) / 1e9)
    return df


AGG_COLUMNS = ["n_articles", "tone_mean", "tone_neg_share", "tone_std"]


def compare_aggregates(cached: pd.DataFrame, new: pd.DataFrame, tol: float = 1e-9) -> dict:
    """Row-for-row comparison of two yearly aggregates (keys person_id, date)."""
    key = ["person_id", "date"]
    a = cached.assign(date=pd.to_datetime(cached["date"])).set_index(key)[AGG_COLUMNS]
    b = new.assign(date=pd.to_datetime(new["date"])).set_index(key)[AGG_COLUMNS]
    both = a.index.intersection(b.index)
    out = {"rows_cached": len(a), "rows_new": len(b),
           "only_cached": int(len(a.index.difference(b.index))),
           "only_new": int(len(b.index.difference(a.index)))}
    for col in AGG_COLUMNS:
        x, y = a.loc[both, col].astype(float), b.loc[both, col].astype(float)
        same = ((x - y).abs() <= tol * (1 + x.abs())) | (x.isna() & y.isna())
        out[f"diff_{col}"] = int((~same).sum())
    out["identical"] = (out["only_cached"] == 0 and out["only_new"] == 0
                        and all(out[f"diff_{c}"] == 0 for c in AGG_COLUMNS))
    return out


def requery_links(year: int, pairs: list[tuple[str, str]], max_bytes: int) -> dict:
    """Article sample of an already cached year (user exception of 2026-12-11, 2022 only).

    Runs the yearly query once more (dry run first, capped) and writes only
    raw/gdelt/articles_<year>.parquet. The cached aggregate raw/gdelt/<year>.parquet is never
    overwritten: the new aggregate goes to recheck_<year>.parquet and is compared with it
    row for row.
    """
    gdir = raw_dir("gdelt")
    cached_path, links_path = gdir / f"{year}.parquet", gdir / f"articles_{year}.parquet"
    if not cached_path.exists():
        raise RuntimeError(f"{year} is not cached: use --year")
    if links_path.exists():
        log.info("%d: article links already cached, not queried again", year)
        return {"year": year, "skipped": True}
    sql = year_query(year, pairs, ARTICLES_PER_DAY)
    estimate = dry_run_bytes(sql)
    if estimate > max_bytes:
        raise RuntimeError(f"{year}: dry run says {estimate / 1e9:.1f} GB > cap "
                           f"{max_bytes / 1e9:.1f} GB, not run")
    cap = year_cap(estimate, max_bytes)
    log.info("%d (links only): dry run %.2f GB, maximum_bytes_billed %.2f GB", year,
             estimate / 1e9, cap / 1e9)
    client, bq = _client()
    job = client.query(sql, job_config=bq.QueryJobConfig(maximum_bytes_billed=cap))
    df = plain_dates(job.result().to_dataframe(create_bqstorage_client=False))
    links = explode_articles(df)
    write_raw_year(links, links_path)
    new = df.drop(columns=["articles"], errors="ignore")
    write_raw_year(new, gdir / f"recheck_{year}.parquet")
    cmp = compare_aggregates(read_raw_year(cached_path), new)
    result = {"year": year, "kind": "links_only", "bytes_estimated": estimate,
              "bytes_cap": cap, "bytes_processed": job.total_bytes_processed,
              "bytes_billed": job.total_bytes_billed, "aliases": len(pairs),
              "article_links": len(links), **cmp}
    append_collection_log("gdelt", **result)
    log.info("%d (links only): %d links, %.2f GB billed; aggregate identical to the cache: %s",
             year, len(links), (job.total_bytes_billed or 0) / 1e9, cmp["identical"])
    return result


def explode_titles(df: pd.DataFrame) -> pd.DataFrame:
    """One row per sampled article with its title: person_id, date, url, domain, tone, title."""
    cols = ["person_id", "date", "url", "domain", "tone", "title"]
    if "articles" not in df.columns or df.empty:
        return pd.DataFrame(columns=cols)
    rows = [(r.person_id, r.date, a["url"], a.get("tone"), a.get("title"))
            for r in df[["person_id", "date", "articles"]].itertuples(index=False)
            if r.articles is not None for a in r.articles if a and a.get("url")]
    out = pd.DataFrame(rows, columns=["person_id", "date", "url", "tone", "title"])
    out = out.drop_duplicates(["person_id", "date", "url"]).reset_index(drop=True)
    out["domain"] = out["url"].map(url_domain)
    out["tone"] = out["tone"].astype(float)
    return out[cols]


def run_titles(year: int, pairs: list[tuple[str, str]], max_bytes: int) -> dict:
    """Titles of one year's article sample, cached in raw/gdelt/titles_<year>.parquet."""
    path = raw_dir("gdelt") / f"titles_{year}.parquet"
    if path.exists():
        log.info("%d: titles cached, not queried again", year)
        return {"year": year, "skipped": True}
    sql = title_query(year, pairs)
    estimate = dry_run_bytes(sql)
    if estimate > max_bytes:
        raise RuntimeError(f"{year}: title dry run says {estimate / 1e9:.1f} GB > cap "
                           f"{max_bytes / 1e9:.1f} GB, not run")
    cap = year_cap(estimate, max_bytes)
    log.info("%d (titles): dry run %.2f GB, maximum_bytes_billed %.2f GB", year,
             estimate / 1e9, cap / 1e9)
    client, bq = _client()
    job = client.query(sql, job_config=bq.QueryJobConfig(maximum_bytes_billed=cap))
    titles = explode_titles(plain_dates(job.result().to_dataframe(create_bqstorage_client=False)))
    write_raw_year(titles, path)
    result = {"year": year, "kind": "titles", "bytes_estimated": estimate, "bytes_cap": cap,
              "bytes_processed": job.total_bytes_processed,
              "bytes_billed": job.total_bytes_billed, "rows": len(titles),
              "with_title": int(titles["title"].notna().sum())}
    append_collection_log("gdelt", **result)
    log.info("%d (titles): %d rows, %.2f GB billed", year, len(titles),
             (job.total_bytes_billed or 0) / 1e9)
    return result


def build_daily(raw: pd.DataFrame, person_ids: list[str], start: str, end: str,
                min_articles_for_tone: int) -> pd.DataFrame:
    """Complete person x day grid: days without articles get n_articles = 0 and no tone."""
    days = pd.date_range(start, end, freq="D")
    grid = pd.MultiIndex.from_product([sorted(person_ids), days], names=["person_id", "date"])
    raw = raw.assign(date=pd.to_datetime(raw["date"]))
    df = raw.set_index(["person_id", "date"]).reindex(grid).reset_index()
    df["n_articles"] = df["n_articles"].fillna(0).astype("int64")
    thin = df["n_articles"] < min_articles_for_tone  # dossier §6.4: no tone under 3 articles
    for col in ("tone_mean", "tone_neg_share", "tone_std"):
        df[col] = df[col].astype(float)
        df.loc[thin, col] = float("nan")
    return df[["person_id", "date", "n_articles", "tone_mean", "tone_neg_share", "tone_std"]]


# ---- GDELT DOC 2.0 API (no BigQuery): daily article counts and tone, 2017 onward ----------

DOC_API = "https://api.gdeltproject.org/api/v2/doc/doc"
DOC_PAUSE = 15.0  # the API asks for one request every 5 s; bursts are penalised
DOC_WAIT_429 = 60
DOC_RETRIES = 3  # consecutive refusals of one request before stopping the whole run


class DocApiBlocked(RuntimeError):
    """The DOC API keeps refusing requests: stop cleanly, the cache keeps the progress."""


def doc_query(aliases: list[str], max_terms: int = 3) -> str:
    """Exact-phrase OR query on the person's main aliases, ASCII forms first."""
    terms: list[str] = []
    for a in sorted(aliases, key=lambda x: (not x.isascii(), len(x))):
        a = a.replace('"', "").strip()
        if a and a not in terms and len(a.split()) >= 2:
            terms.append(a)
    terms = terms[:max_terms]
    if not terms:
        return ""
    if len(terms) == 1:
        return f'"{terms[0]}"'
    return "(" + " OR ".join(f'"{t}"' for t in terms) + ")"


def fetch_doc_year(session, person_id: str, query: str, mode: str, year: int) -> pd.Series:
    """One year of a DOC timeline (daily resolution), cached in raw/gdelt_doc/.

    The API penalises bursts: after a 429 it is better to wait a full minute than to retry
    after a few seconds, so this uses its own pacing instead of the generic back-off.
    """
    import json
    import os

    path = raw_dir("gdelt_doc") / f"{person_id}_{mode}_{year}_{cache_key(query)}.json"
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))["payload"]
    else:
        params = {"query": query, "mode": mode, "format": "json",
                  "startdatetime": f"{year}0101000000", "enddatetime": f"{year}1231235959"}
        for attempt in range(DOC_RETRIES):
            time.sleep(DOC_PAUSE)
            # A timeout, a dropped connection or a non-JSON answer counts as a refusal, so the
            # run waits and, after DOC_RETRIES in a row, stops cleanly instead of crashing.
            try:
                resp = session.get(DOC_API, params=params, timeout=90)
                status = resp.status_code
                if status == 200:
                    payload = resp.json() if resp.text.strip() else {}
            except (requests.RequestException, ValueError) as exc:
                status = type(exc).__name__
            if status == 200:
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps({"status": 200, "url": resp.url,
                                           "payload": payload}), encoding="utf-8")
                os.replace(tmp, path)
                break
            log.warning("DOC API %s for %s %s %d (attempt %d), waiting %d s",
                        status, person_id, mode, year, attempt + 1, DOC_WAIT_429)
            time.sleep(DOC_WAIT_429)
        else:
            raise DocApiBlocked(f"DOC API refused {person_id} {mode} {year} "
                                f"{DOC_RETRIES} times in a row")
    timeline = (payload or {}).get("timeline") or [{"data": []}]
    data = timeline[0].get("data", [])
    if not data:
        return pd.Series(dtype=float)
    idx = pd.to_datetime([d["date"][:8] for d in data], format="%Y%m%d")
    return pd.Series([float(d["value"]) for d in data], index=idx)


def collect_doc(persons: list[dict], years: list[int]) -> pd.DataFrame:
    """person_id, date, n_articles, tone_mean from the DOC API, for every person with aliases."""
    from kpr.collect.common import http_session

    session = http_session()
    by_person: dict[str, list[str]] = {}
    for p in persons:
        by_person.setdefault(p["person_id"], [])
        by_person[p["person_id"]] += list(p.get("aliases") or [])
    frames = []
    for i, (pid, aliases) in enumerate(sorted(by_person.items()), 1):
        q = doc_query(aliases) or doc_query([pid.replace("_", " ")])
        for y in years:
            vol = fetch_doc_year(session, pid, q, "timelinevolraw", y)
            tone = fetch_doc_year(session, pid, q, "timelinetone", y)
            if len(vol):
                frames.append(pd.DataFrame({"person_id": pid, "date": vol.index,
                                            "n_articles": vol.values.astype("int64"),
                                            "tone_mean": tone.reindex(vol.index).values}))
        if i % 10 == 0:
            log.info("DOC API: %d / %d persons", i, len(by_person))
    if not frames:
        return pd.DataFrame(columns=["person_id", "date", "n_articles", "tone_mean"])
    return pd.concat(frames, ignore_index=True)


def needed_persons(persons: list[dict], first_year: int, params: dict) -> list[dict]:
    """Mandates of persons in office from `first_year` on who pass the views filter."""
    from kpr.build.panel import mandate_spans, select_persons
    from kpr.utils.io import read_table

    period = params["period"]
    spans = mandate_spans(persons, period["start"], period["end"])
    sel = select_persons(spans, read_table("wiki_views"), None,
                         params["selection"]["min_median_daily_views"], 1.0,
                         params["selection"].get("views_filter_exempt") or ())
    active = set(spans.loc[spans["end"] >= f"{first_year}-01-01", "person_id"])
    keep = set(sel.loc[sel["selected"], "person_id"]) & active
    return [p for p in persons if p["person_id"] in keep]


def combine_sources(fnspid: pd.DataFrame | None, doc: pd.DataFrame | None,
                    doc_start: str) -> pd.DataFrame:
    """FNSPID counts before `doc_start`, DOC API counts and tone from `doc_start` on."""
    parts = []
    if fnspid is not None and len(fnspid):
        f = fnspid.assign(date=pd.to_datetime(fnspid["date"]))
        parts.append(f[f["date"] < doc_start].assign(tone_mean=float("nan")))
    if doc is not None and len(doc):
        d = doc.assign(date=pd.to_datetime(doc["date"]))
        parts.append(d[d["date"] >= doc_start])
    if not parts:
        raise RuntimeError("no news source: run kpr.collect.fnspid --daily and/or --doc-api")
    out = pd.concat(parts, ignore_index=True)
    for col in ("tone_neg_share", "tone_std"):
        out[col] = float("nan")
    return out[["person_id", "date", "n_articles", "tone_mean", "tone_neg_share", "tone_std"]]


ARTICLE_COLUMNS = ["person_id", "date", "url", "domain", "tone"]


def build_articles(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """gdelt_articles from the cached yearly article samples (no new query).

    One row per (person_id, UTC day, url); rows without a URL are dropped, a URL repeated on
    the same person-day keeps its first tone, and a missing domain is taken from the URL.
    """
    if not frames:
        return pd.DataFrame({c: pd.Series(dtype="float64" if c == "tone" else
                                          "datetime64[ns]" if c == "date" else "object")
                             for c in ARTICLE_COLUMNS})
    df = pd.concat(frames, ignore_index=True)
    df = df[df["url"].notna() & (df["url"].astype(str).str.len() > 0)].copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    if "domain" not in df.columns:
        df["domain"] = None
    df["domain"] = df["domain"].where(df["domain"].notna(), df["url"].map(url_domain))
    df["tone"] = df["tone"].astype(float)
    df = df.drop_duplicates(["person_id", "date", "url"])
    return df.sort_values(["person_id", "date", "url"])[ARTICLE_COLUMNS].reset_index(drop=True)


def with_bigquery_tail(fnspid: pd.DataFrame | None, doc: pd.DataFrame | None, doc_start: str,
                       bq: pd.DataFrame, bq_start: str) -> pd.DataFrame:
    """Older news (FNSPID, DOC API if collected) before `bq_start`, BigQuery GKG from then on.

    Without DOC API data, FNSPID runs up to `bq_start` (as in the table built before), so the
    rows before `bq_start` are those of the FNSPID-only table.
    """
    before = combine_sources(fnspid, doc, doc_start if doc is not None else bq_start)
    before = before[before["date"] < bq_start]
    g = bq.assign(date=pd.to_datetime(bq["date"]))
    g = g[g["date"] >= bq_start]
    cols = ["person_id", "date", "n_articles", "tone_mean", "tone_neg_share", "tone_std"]
    return pd.concat([before[cols], g[cols]], ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kpr.collect.gdelt")
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", metavar="YYYY-MM", help="estimate one month and extrapolate")
    g.add_argument("--dry-run-years", action="store_true",
                   help="exact dry run of every yearly query of the period (free), with the "
                        "D5 rule on their sum")
    g.add_argument("--year", type=int, nargs="+", help="run the real query for these years")
    g.add_argument("--build", action="store_true", help="write gdelt_daily from raw/gdelt/")
    g.add_argument("--links-only", type=int, metavar="YEAR",
                   help="article sample of a cached year, without touching its aggregate")
    g.add_argument("--titles", type=int, nargs="+", metavar="YEAR",
                   help="real title queries (Extras column), 2022-2025 only, cached")
    g.add_argument("--dry-run-titles", type=int, nargs="+", metavar="YEAR",
                   help="free dry run of the title query (adds the Extras column)")
    g.add_argument("--articles", action="store_true",
                   help="write gdelt_articles from raw/gdelt/articles_<year>.parquet "
                        "(no BigQuery query)")
    g.add_argument("--print-sql", metavar="YYYY-MM", help="print the query of one month")
    g.add_argument("--doc-api", type=int, nargs="+", metavar="YEAR",
                   help="collect daily counts and tone from the GDELT DOC API (no BigQuery)")
    parser.add_argument("--only-needed", action="store_true",
                        help="with --doc-api: only persons in office during those years who "
                             "pass the views filter of the panel (dossier §4.4 step 3)")
    args = parser.parse_args(argv)

    if args.articles:
        files = sorted(raw_dir("gdelt").glob("articles_[0-9][0-9][0-9][0-9].parquet"))
        arts = build_articles([read_raw_year(f) for f in files])
        write_table(arts, "gdelt_articles")
        years = [int(f.stem.split("_")[1]) for f in files]
        append_collection_log("gdelt_articles", rows=len(arts), years=years,
                              persons=int(arts["person_id"].nunique()))
        log.info("gdelt_articles: %d links, %d persons, years %s", len(arts),
                 arts["person_id"].nunique(), years)
        return 0

    params = load_params()
    gp = params["gdelt"]
    period_start = max(params["period"]["start"], GKG_START)
    period_end = params["period"]["end"]
    persons = load_persons()
    pairs = alias_rows(persons)

    if args.print_sql or args.dry_run:
        month = args.print_sql or args.dry_run
        m0 = pd.Timestamp(month + "-01")
        sql = build_query(pairs, m0.date().isoformat(),
                          (m0 + pd.offsets.MonthBegin(1)).date().isoformat())
        if args.print_sql:
            print(sql)
            return 0
        month_bytes = dry_run_bytes(sql)
        total = extrapolate(month_bytes, month, period_start, period_end)
        quota = gp.get("free_quota_tib", 1.0) * TIB
        choice = decide(total, quota, gp["max_share_of_free_quota"])
        result = {"month": month, "month_bytes": month_bytes, "total_bytes": total,
                  "free_quota_bytes": quota, "share_of_quota": total / quota,
                  "aliases": len(pairs), "decision": choice,
                  "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (raw_dir("gdelt") / f"dry_run_{month}.json").write_text(json.dumps(result, indent=2))
        append_collection_log("gdelt", **result)
        print(json.dumps(result, indent=2))
        return 0

    if args.dry_run_years:
        years = list(range(pd.Timestamp(period_start).year, pd.Timestamp(period_end).year + 1))
        per_year = dry_run_years(years, pairs)
        total = sum(per_year.values())
        quota = gp.get("free_quota_tib", 1.0) * TIB
        result = {"bytes_per_year": per_year, "total_bytes": total, "free_quota_bytes": quota,
                  "share_of_quota": total / quota, "aliases": len(pairs),
                  "decision": decide(total, quota, gp["max_share_of_free_quota"]),
                  "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        (raw_dir("gdelt") / "dry_run_years.json").write_text(json.dumps(result, indent=2))
        append_collection_log("gdelt", kind="dry_run_years", total_bytes=total,
                              share_of_quota=total / quota)
        for y, b in per_year.items():
            print(f"{y}: {b / 1e9:8.2f} GB")
        print(f"total: {total / 1e9:.2f} GB = {total / quota:.1%} of the free quota "
              f"-> {result['decision']}")
        return 0

    if args.links_only:
        cap = int(gp.get("max_bytes_per_query_gb", 200) * 1e9)
        print(json.dumps(requery_links(args.links_only, pairs, cap), indent=2, default=str))
        return 0

    if args.titles:
        if any(y < 2022 for y in args.titles):
            raise SystemExit("titles: 2022-2025 only (user decision)")
        cap = int(gp.get("max_bytes_per_query_gb", 200) * 1e9)
        for y in args.titles:  # one year at a time, each capped by its own dry run
            print(json.dumps(run_titles(y, pairs, cap), default=str))
        return 0

    if args.dry_run_titles:
        per_year = {y: dry_run_bytes(title_query(y, pairs)) for y in args.dry_run_titles}
        total = sum(per_year.values())
        append_collection_log("gdelt", kind="dry_run_titles", bytes_per_year=per_year,
                              total_bytes=total)
        for y, b in per_year.items():
            print(f"{y}: {b / 1e9:8.2f} GB")
        print(f"total: {total / 1e9:.2f} GB")
        return 0

    if args.year:
        cap = int(gp.get("max_bytes_per_query_gb", 200) * 1e9)
        for year in args.year:
            df = run_year(year, pairs, cap)
            log.info("%d: %d person-days", year, len(df))
        return 0

    if args.doc_api:
        targets = persons
        if args.only_needed:
            targets = needed_persons(persons, min(args.doc_api), params)
            log.info("DOC API limited to %d persons", len({p["person_id"] for p in targets}))
        try:
            doc = collect_doc(targets, args.doc_api)
        except DocApiBlocked as exc:
            cached = len(list(raw_dir("gdelt_doc").glob("*.json")))
            log.error("%s. Stopped cleanly: %d answers are cached; rerun the same command "
                      "later to resume. daily.parquet is not written until the run is "
                      "complete.", exc, cached)
            return 2
        out = raw_dir("gdelt_doc") / "daily.parquet"
        doc.to_parquet(out, index=False)
        append_collection_log("gdelt_doc", years=args.doc_api, rows=len(doc),
                              persons=doc["person_id"].nunique())
        log.info("DOC API: %d person-days for %d persons -> %s", len(doc),
                 doc["person_id"].nunique(), out)
        return 0

    person_ids = sorted({p["person_id"] for p in persons})
    files = sorted(raw_dir("gdelt").glob("[0-9][0-9][0-9][0-9].parquet"))
    years = [int(f.stem) for f in files]
    doc_start = params.get("news", {}).get("doc_api_start", "2024-01-01")
    fn_path = raw_dir("fnspid") / "daily_counts.parquet"
    doc_path = raw_dir("gdelt_doc") / "daily.parquet"
    fn = pd.read_parquet(fn_path) if fn_path.exists() else None
    doc = pd.read_parquet(doc_path) if doc_path.exists() else None
    extra: dict = {}
    if files and years[0] <= pd.Timestamp(period_start).year:  # GKG over the whole period
        raw = pd.concat([read_raw_year(f) for f in files], ignore_index=True)
        source = f"BigQuery GKG ({len(files)} yearly files)"
    elif files:  # GKG for the last years only (user decision of 2026-12-11: 2022-2025)
        if years != list(range(years[0], years[-1] + 1)):
            raise RuntimeError(f"cached GKG years are not contiguous: {years}")
        bq_start = f"{years[0]}-01-01"
        bq = pd.concat([read_raw_year(f) for f in files], ignore_index=True)
        raw = with_bigquery_tail(fn, doc, doc_start, bq, bq_start)
        period_start = params["period"]["start"]
        older = (f"FNSPID titles before {doc_start}, GDELT DOC API" if doc is not None
                 else "FNSPID titles")
        # Must not start with "BigQuery GKG": the panel then applies the source breaks.
        source = (f"{older} before {bq_start}, BigQuery GKG from {bq_start} "
                  f"({years[0]}-{years[-1]})")
        extra = {"bigquery_start": bq_start, "bigquery_years": years}
    else:  # FNSPID route chosen by the user on 2026-11-28, completed by the DOC API
        raw = combine_sources(fn, doc, doc_start)
        period_start = params["period"]["start"]
        if doc is None:  # no news source after doc_start: stop the grid there, not zeros
            period_end = (pd.Timestamp(doc_start) - pd.DateOffset(days=1)).date().isoformat()
            log.warning("no GDELT DOC data yet: gdelt_daily stops on %s", period_end)
        source = (f"FNSPID titles before {doc_start} ({'ok' if fn is not None else 'missing'}),"
                  f" GDELT DOC API from then on ({'ok' if doc is not None else 'missing'})")
    daily = build_daily(raw, person_ids, period_start, period_end, gp["min_articles_for_tone"])
    write_table(daily, "gdelt_daily")
    append_collection_log("gdelt_daily", rows=len(daily), sources=source, **extra)
    log.info("gdelt_daily: %d rows; source: %s", len(daily), source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
