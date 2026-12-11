"""Owner: data session. GDELT query building and aggregation (tasks D5, D8, dossier §5.3)."""

import numpy as np
import pandas as pd

from kpr.collect.gdelt import alias_rows, build_daily, build_query, decide, extrapolate
from kpr.schemas import validate

TIB = 1024**4


def test_query_filters_partitions_and_reads_only_four_columns():
    sql = build_query([("jensen_huang", "jensen huang"), ("x", "o'leary")], "2019-06-01",
                      "2019-07-01")
    assert "_PARTITIONTIME >= TIMESTAMP('2019-06-01')" in sql
    assert "_PARTITIONTIME < TIMESTAMP('2019-07-01')" in sql
    assert r"'o\'leary'" in sql  # quotes are escaped
    for col in ("g.DATE", "g.Persons", "g.V2Tone", "g.DocumentIdentifier"):
        assert col in sql
    assert "SELECT *" not in sql.upper()


def test_alias_shared_by_two_persons_is_dropped():
    persons = [{"person_id": "a", "aliases": ["luca de meo", "a b"]},
               {"person_id": "b", "aliases": ["luca de meo"]}]
    assert alias_rows(persons) == [("a", "a b")]


def test_extrapolation_and_decision_rule():
    total = extrapolate(10 * 10**9, "2019-06", "2015-02-19", "2025-12-31")
    assert np.isclose(total, 10e9 * 3969 / 30)
    assert decide(0.4 * TIB, TIB, 0.5) == "GDELT"
    assert decide(0.6 * TIB, TIB, 0.5) == "FNSPID"


def test_build_daily_fills_days_without_articles_and_hides_thin_tone():
    raw = pd.DataFrame({"person_id": ["a", "a"], "date": ["2020-01-01", "2020-01-03"],
                        "n_articles": [5, 2], "tone_mean": [-1.0, 2.0],
                        "tone_neg_share": [0.6, 0.0], "tone_std": [1.0, 0.5]})
    df = build_daily(raw, ["a", "b"], "2020-01-01", "2020-01-03", 3)
    validate(df, "gdelt_daily")
    assert len(df) == 6
    a = df[df.person_id == "a"].set_index("date")
    assert a["n_articles"].tolist() == [5, 0, 2]
    assert a["tone_mean"].iloc[0] == -1.0 and np.isnan(a["tone_mean"].iloc[2])


def test_year_cap_is_just_above_the_estimate_and_never_above_the_ceiling():
    from kpr.collect.gdelt import year_cap

    est = 42_180_000_000
    cap = year_cap(est, 200 * 10**9)
    assert est < cap < est * 1.01  # room for BigQuery's MB rounding, nothing more
    assert year_cap(est, 40 * 10**9) == 40 * 10**9


def test_year_query_starts_at_the_first_gkg_day_and_divides_safely():
    from kpr.collect.gdelt import year_query

    sql = year_query(2015, [("p", "jane doe")])
    assert "TIMESTAMP('2015-02-19')" in sql and "TIMESTAMP('2016-01-01')" in sql
    assert "SAFE_DIVIDE" in sql and "COUNT(DISTINCT url)" in sql


def test_a_cached_year_is_never_queried_again(tmp_path, monkeypatch):
    import kpr.collect.gdelt as G

    pd.DataFrame({"person_id": ["p"], "date": ["2019-01-01"], "n_articles": [3]}).to_parquet(
        tmp_path / "2019.parquet")
    monkeypatch.setattr(G, "raw_dir", lambda source: tmp_path)
    monkeypatch.setattr(G, "dry_run_bytes", lambda sql: (_ for _ in ()).throw(AssertionError))
    assert len(G.run_year(2019, [("p", "jane doe")], 10**9)) == 1


def test_raw_year_with_bigquery_dbdate_reads_back_in_a_fresh_process(tmp_path):
    # BigQuery returns `date` as db_dtypes' "dbdate"; pandas writes that name in the parquet
    # metadata and a later reader without db_dtypes imported failed.
    import subprocess
    import sys

    import db_dtypes  # noqa: F401  (registers "dbdate", as the BigQuery client does)

    from kpr.collect.gdelt import write_raw_year

    df = pd.DataFrame({"person_id": ["p", "p"], "n_articles": [3, 4],
                       "date": pd.Series(["2022-01-01", "2022-01-02"], dtype="dbdate")})
    legacy = tmp_path / "2021.parquet"  # as the first cached year was written
    df.to_parquet(legacy, index=False)
    fixed = tmp_path / "2022.parquet"
    write_raw_year(df, fixed)
    # The child ends with os._exit(0) after a marker: on Linux, pyarrow's threads can abort
    # the teardown of a short-lived interpreter ("terminate called without an active
    # exception", exit code -6) even though every check passed.
    code = (
        "import os, sys\n"
        "import pyarrow as pa\n"
        "pa.set_cpu_count(1); pa.set_io_thread_count(1)\n"
        "import pandas as pd\n"
        "from kpr.collect.gdelt import read_raw_year\n"
        "a = read_raw_year(sys.argv[1]); b = pd.read_parquet(sys.argv[2])\n"
        "assert str(a['date'].dtype).startswith('datetime64'), a.dtypes\n"
        "assert str(b['date'].dtype).startswith('datetime64'), b.dtypes\n"
        "assert 'db_dtypes' not in sys.modules\n"
        "print('DBDATE-READ-OK'); sys.stdout.flush(); os._exit(0)\n"
    )
    out = subprocess.run([sys.executable, "-c", code, str(legacy), str(fixed)],
                         capture_output=True, text=True)
    assert out.returncode == 0 and "DBDATE-READ-OK" in out.stdout, out.stderr


def test_article_sample_reads_no_new_column_and_is_tone_blind():
    from kpr.collect.gdelt import year_query

    plain = year_query(2023, [("p", "jane doe")])
    with_links = year_query(2023, [("p", "jane doe")], 20)
    assert "ARRAY_AGG" not in plain
    assert "ARRAY_AGG(STRUCT(url, tone) ORDER BY FARM_FINGERPRINT(url) LIMIT 20)" in with_links
    # Same table columns, so the same bytes scanned (checked by dry run: 31.51 GB both ways).
    for col in ("g.DATE", "g.Persons", "g.V2Tone", "g.DocumentIdentifier"):
        assert with_links.count(col) == plain.count(col)
    assert "Title" not in with_links and "Extras" not in with_links


def test_explode_articles_gives_domain_url_and_tone_without_titles():
    from kpr.collect.gdelt import explode_articles, url_domain

    df = pd.DataFrame({
        "person_id": ["p", "q"], "date": pd.to_datetime(["2023-05-02", "2023-05-03"]),
        "n_articles": [3, 0],
        "articles": [[{"url": "https://www.Reuters.com/a", "tone": -2.5},
                      {"url": "https://www.Reuters.com/a", "tone": -2.5},
                      {"url": "http://lesechos.fr/b?x=1", "tone": 1.0}], None]})
    out = explode_articles(df)
    assert list(out.columns) == ["person_id", "date", "url", "domain", "tone"]
    assert len(out) == 2  # duplicate URL dropped, empty day gives nothing
    assert out["domain"].tolist() == ["reuters.com", "lesechos.fr"]
    assert url_domain("not a url") == ""


def test_bigquery_tail_keeps_fnspid_before_and_gkg_from_its_first_year():
    from kpr.collect.gdelt import with_bigquery_tail

    fn = pd.DataFrame({"person_id": "p", "n_articles": [1, 2, 3],
                       "date": pd.to_datetime(["2016-06-01", "2021-12-31", "2022-03-01"])})
    bq = pd.DataFrame({"person_id": "p", "date": pd.to_datetime(["2022-01-01"]),
                       "n_articles": [40], "tone_mean": [-1.0], "tone_neg_share": [0.7],
                       "tone_std": [2.0]})
    out = with_bigquery_tail(fn, None, "2017-01-01", bq, "2022-01-01").set_index("date")
    # Without DOC API data FNSPID runs until GKG starts (not cut at doc_api_start).
    assert out.loc["2016-06-01", "n_articles"] == 1 and out.loc["2021-12-31", "n_articles"] == 2
    assert "2022-03-01" not in out.index.strftime("%Y-%m-%d")  # FNSPID dropped after the switch
    assert out.loc["2022-01-01", "n_articles"] == 40 and out.loc["2022-01-01", "tone_mean"] == -1
    assert np.isnan(out.loc["2021-12-31", "tone_mean"])


def test_gdelt_articles_from_yearly_samples_match_the_fixture_schema():
    from pathlib import Path

    from kpr.collect.gdelt import build_articles

    fx = pd.read_parquet(Path(__file__).parents[1] / "fixtures" / "gdelt_articles.parquet")
    years = [g for _, g in fx.groupby(fx["date"].dt.year)]  # as raw/gdelt/articles_<year>
    out = build_articles(years)
    validate(out, "gdelt_articles")
    key = ["person_id", "date", "url"]
    expected = fx.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(out, expected[out.columns], check_dtype=False)


def test_gdelt_articles_drop_empty_urls_and_repeats_and_fill_the_domain():
    from kpr.collect.gdelt import build_articles

    raw = pd.DataFrame({"person_id": ["p", "p", "p", "p"],
                        "date": pd.to_datetime(["2023-05-02 00:00", "2023-05-02 00:00",
                                                "2023-05-02 09:30", "2023-05-03 00:00"]),
                        "url": ["https://www.ft.com/a", "https://www.ft.com/a", None,
                                "https://lemonde.fr/b"],
                        "domain": ["ft.com", "ft.com", "x.com", None],
                        "tone": [-1.0, 3.0, 0.0, 2.0]})
    out = build_articles([raw])
    validate(out, "gdelt_articles")
    assert out["url"].tolist() == ["https://www.ft.com/a", "https://lemonde.fr/b"]
    assert out["tone"].tolist() == [-1.0, 2.0]  # first tone kept for a repeated URL
    assert out["domain"].tolist() == ["ft.com", "lemonde.fr"]
    validate(build_articles([]), "gdelt_articles")


def test_articles_command_reads_only_the_cache(tmp_path, monkeypatch):
    import kpr.collect.gdelt as G

    pd.DataFrame({"person_id": ["p"], "date": pd.to_datetime(["2024-01-02"]),
                  "url": ["https://x.org/1"], "domain": ["x.org"], "tone": [1.5]}).to_parquet(
        tmp_path / "articles_2024.parquet")
    written = {}
    monkeypatch.setattr(G, "raw_dir", lambda source: tmp_path)
    monkeypatch.setattr(G, "dry_run_bytes", lambda sql: (_ for _ in ()).throw(AssertionError))
    monkeypatch.setattr(G, "_client", lambda: (_ for _ in ()).throw(AssertionError))
    monkeypatch.setattr(G, "write_table", lambda df, name: written.update({name: df}))
    monkeypatch.setattr(G, "append_collection_log", lambda *a, **k: None)
    assert G.main(["--articles"]) == 0
    assert len(written["gdelt_articles"]) == 1


def _agg(n=(3, 4), tone=(-1.0, 0.5)):
    return pd.DataFrame({"person_id": ["p", "p"], "date": pd.to_datetime(["2022-01-01",
                                                                           "2022-01-02"]),
                         "n_articles": list(n), "tone_mean": list(tone),
                         "tone_neg_share": [1.0, 0.0], "tone_std": [np.nan, 0.2]})


def test_compare_aggregates_row_for_row():
    from kpr.collect.gdelt import compare_aggregates

    assert compare_aggregates(_agg(), _agg())["identical"]
    diff = compare_aggregates(_agg(), _agg(n=(3, 5)))
    assert not diff["identical"] and diff["diff_n_articles"] == 1
    extra = pd.concat([_agg(), _agg().assign(person_id="q")])
    assert compare_aggregates(_agg(), extra)["only_new"] == 2


def test_links_only_requery_never_overwrites_the_cached_aggregate(tmp_path, monkeypatch):
    import kpr.collect.gdelt as G

    G.write_raw_year(_agg(), tmp_path / "2022.parquet")
    before = (tmp_path / "2022.parquet").read_bytes()
    answer = _agg(n=(3, 5)).assign(articles=[[{"url": "https://a.com/x", "tone": -1.0}],
                                             [{"url": "https://b.org/y", "tone": 0.5}]])

    class Job:
        total_bytes_processed = total_bytes_billed = 10

        def result(self):
            return self

        def to_dataframe(self, create_bqstorage_client=True):
            assert create_bqstorage_client is False
            return answer

    class Client:
        def query(self, sql, job_config=None):
            assert "ARRAY_AGG" in sql and job_config.maximum_bytes_billed > 0
            return Job()

    import types
    bq = types.SimpleNamespace(QueryJobConfig=lambda **kw: types.SimpleNamespace(**kw))
    monkeypatch.setattr(G, "raw_dir", lambda source: tmp_path)
    monkeypatch.setattr(G, "dry_run_bytes", lambda sql: 10)
    monkeypatch.setattr(G, "_client", lambda: (Client(), bq))
    monkeypatch.setattr(G, "append_collection_log", lambda *a, **k: None)
    out = G.requery_links(2022, [("p", "jane doe")], 10**9)
    assert (tmp_path / "2022.parquet").read_bytes() == before  # cache untouched
    assert len(pd.read_parquet(tmp_path / "articles_2022.parquet")) == 2
    assert not out["identical"] and out["diff_n_articles"] == 1  # reported, not applied
    assert G.requery_links(2022, [("p", "jane doe")], 10**9)["skipped"]  # links cached


def test_title_query_adds_only_the_extras_column_and_keeps_the_same_pick():
    from kpr.collect.gdelt import title_query

    sql = title_query(2022, [("p", "jane doe")])
    assert "g.Extras" in sql and "<PAGE_TITLE>" in sql
    assert "ORDER BY FARM_FINGERPRINT(url) LIMIT 20" in sql
    assert "TIMESTAMP('2022-01-01')" in sql and "TIMESTAMP('2023-01-01')" in sql
    assert "SELECT *" not in sql.upper()


def test_explode_titles_keeps_url_domain_tone_and_title():
    from kpr.collect.gdelt import explode_titles

    df = pd.DataFrame({"person_id": ["p"], "date": pd.to_datetime(["2022-03-01"]),
                       "articles": [[{"url": "https://www.ft.com/a", "tone": -1.0,
                                      "title": "Jane Doe quits"},
                                     {"url": "https://x.com/b", "tone": 2.0, "title": None}]]})
    out = explode_titles(df)
    assert out["domain"].tolist() == ["ft.com", "x.com"]
    assert out["title"].tolist()[0] == "Jane Doe quits" and out["title"].isna().sum() == 1
