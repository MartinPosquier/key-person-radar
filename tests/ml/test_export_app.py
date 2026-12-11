"""Owner: ml session. Tests for kpr.scores.export_app (task M13, dossier §12)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from kpr.scores import export_app as X

APP_DIR = Path(__file__).resolve().parents[2] / "app"
sys.path.insert(0, str(APP_DIR))

import common  # noqa: E402

PERSONS = [{"person_id": "p_alpha", "wiki_pages": {"en": "Alex_Alpha"}}]
COMPANIES = [{"company_id": "FAKE1", "name": "Fakecorp", "region": "US", "sector": "Semis",
              "market_index": "^GSPC", "group": "media"},
             {"company_id": "FAKE3", "name": "Synth", "region": "EU", "sector": "Energy",
              "market_index": "^STOXX", "group": "control"}]


@pytest.fixture(scope="module")
def tables(monkeypatch_module):
    monkeypatch_module.setenv("KPR_USE_FIXTURES", "1")
    from kpr.utils.io import read_table

    return {n: read_table(n) for n in ("scores", "events", "mandates", "panel", "prices",
                                       "market")}


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


@pytest.fixture(scope="module")
def exported(tables, tmp_path_factory):
    out = tmp_path_factory.mktemp("app_data")
    car_pred = pd.Series(0.01, index=tables["events"]["event_id"])
    meta = X.export(out, tables, PERSONS, COMPANIES, car_pred, None, "test", demo=False)
    return out, meta


def test_every_app_file_matches_what_the_pages_read(exported):
    out, _ = exported
    for name in common.APP_FILES:
        common.load_frame(name, data_dir=out)
    assert not (out / "case_study.json").exists()


def test_entities_use_config_names_and_fall_back_to_ids(exported):
    out, _ = exported
    ent = pd.read_parquet(out / "entities.parquet").set_index("person_id")
    assert ent.loc["p_alpha", "person_name"] == "Alex Alpha"
    assert ent.loc["p_beta", "person_name"] == "P Beta"
    assert ent.loc["p_alpha", "company_name"] == "Fakecorp"
    assert ent.loc["p_gamma", "region"] == "unknown"  # FAKE2 not in the test universe


def test_daily_abnormal_return_is_market_adjusted(exported, tables):
    out, _ = exported
    daily = pd.read_parquet(out / "daily.parquet")
    row = daily.query("person_id == 'p_alpha'").iloc[10]
    px = tables["prices"].query("company_id == 'FAKE1' and date == @row.date")["ret"].iloc[0]
    mk = tables["market"].query("index_id == '^GSPC' and date == @row.date")["ret"].iloc[0]
    assert row["ar"] == pytest.approx(px - mk)


def test_meta_records_the_sanity_checks(exported):
    out, meta = exported
    saved = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert saved["demo"] is False
    assert set(saved["checks"]) == {"top10_control_group", "mean_v_by_group",
                                    "low_confidence_person_years", "high_v_low_pi"}
    assert saved["checks"]["top10_control_group"] >= 1  # FAKE3 is a control company here


def test_case_study_is_left_out_without_its_data(tmp_path):
    assert X.app_case_study(tmp_path) is None
    (tmp_path / "case_study.json").write_text("{}")
    X.write_case_study(tmp_path, None)  # a stale case never stays next to real results
    assert not (tmp_path / "case_study.json").exists()


def test_fixture_export_needs_an_explicit_folder(monkeypatch):
    monkeypatch.setenv("KPR_USE_FIXTURES", "1")
    assert X.main([]) == 2


def test_app_renders_on_an_export(exported, monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    out, _ = exported
    monkeypatch.setattr(common, "DATA_DIR", out)
    st.cache_data.clear()
    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not any("Demo mode" in i.value for i in at.info)  # real export: no demo banner
    st.cache_data.clear()


# ---- GDELT article links of the shock days (MR3, user request of 2026-12-11) ----------------


def _articles(events: pd.DataFrame) -> pd.DataFrame:
    """Seven links per person-day on each shock day, the day before and two days before."""
    rows = []
    for e in events.itertuples():
        day = pd.Timestamp(e.date_utc).tz_localize(None).normalize()
        for k in (0, 1, 2):
            for i in range(7):
                rows.append({"person_id": e.person_id, "date": day - pd.Timedelta(days=k),
                             "url": f"https://www.site{i % 3}.com/{e.event_id}/{k}/{i}",
                             "tone": -1.0 + i})
    rows.append({"person_id": events["person_id"].iloc[0], "date": rows[0]["date"],
                 "url": "javascript:alert(1)", "tone": 0.0})
    return pd.DataFrame(rows)


def test_articles_keep_the_shock_day_and_the_day_before(tables, tmp_path):
    ev = tables["events"]
    raw = X.normalise_articles(_articles(ev).drop(columns="tone"))
    assert raw["tone"].isna().all()
    raw = X.normalise_articles(_articles(ev))
    assert set(raw["domain"]) >= {"site0.com", "site1.com", "site2.com"}  # www. dropped
    links = X.build_articles(raw, ev, limit=5)
    per_day = links.groupby(["person_id", "date"]).size()
    assert per_day.max() <= 5
    days = pd.to_datetime(ev["date_utc"]).dt.tz_localize(None).dt.normalize()
    allowed = {(p, d - pd.Timedelta(days=k)) for p, d in zip(ev["person_id"], days, strict=True)
               for k in (0, 1)}
    assert set(zip(links["person_id"], links["date"], strict=True)) <= allowed
    assert links["url"].str.startswith("https://").all()  # no other scheme reaches the app
    first = links.groupby(["person_id", "date"]).head(3)  # one link per outlet first
    assert (first.groupby(["person_id", "date"])["domain"].nunique() == 3).all()
    assert X.build_articles(None, ev).empty


def test_export_writes_links_and_gdelt_start_without_test_years(tables, tmp_path):
    ev = tables["events"]
    articles = X.normalise_articles(_articles(ev))
    out = tmp_path / "app"
    meta = X.export(out, tables, PERSONS, COMPANIES, None, None, "test",
                    hidden_from=pd.Timestamp("2021-07-01"), articles=articles)
    links = common.load_headlines(data_dir=out)  # the app's optional url column (MR3)
    assert (links["title"] == "").all() and (links["source"] == _domains(links)).all()
    assert meta["gdelt_from"] == f"{articles['date'].min().year}-01-01"
    assert len(links) == meta["gdelt_articles"]["links"] > 0
    assert (links["date"] < pd.Timestamp("2021-07-01")).all()
    shown = pd.read_parquet(out / "events.parquet")
    assert set(links["person_id"]) <= set(shown["person_id"])
    assert meta["gdelt_articles"]["years"] == sorted(articles["date"].dt.year.unique())
    untoned = {**tables, "events": ev.assign(tone_rel=float("nan"))}
    meta = X.export(out, untoned, PERSONS, COMPANIES, None, None, "test")  # no GDELT this run
    assert "gdelt_from" not in meta and common.load_headlines(data_dir=out) is None


def test_gdelt_start_counts_toned_years_without_links():
    ev = pd.DataFrame({"j0": pd.to_datetime(["2021-05-03", "2022-04-11"]),
                       "tone_rel": [float("nan"), 0.7]})
    links = pd.DataFrame({"date": pd.to_datetime(["2023-02-01"])})
    assert X.gdelt_start(links, ev) == pd.Timestamp("2022-01-01")
    assert X.gdelt_start(links) == pd.Timestamp("2023-01-01")
    assert X.gdelt_start(None, ev.assign(tone_rel=float("nan"))) is None


def _domains(links: pd.DataFrame) -> pd.Series:
    return links["url"].str.extract(r"https?://(?:www\.)?([^/]+)")[0]


def test_real_export_reads_no_article_file_before_the_contract(monkeypatch):
    """Until `gdelt_articles` is a frozen table, the export reads no article file at all."""
    from kpr.schemas import TABLES

    if "gdelt_articles" in TABLES:
        pytest.skip("contract merged: the table is read through read_table")
    monkeypatch.setattr("kpr.utils.io.read_table", lambda name: pytest.fail(name))
    assert X.load_gdelt_articles() is None


def test_person_page_shows_the_news_context(tables, tmp_path, monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    ev = tables["events"]
    out = tmp_path / "app"
    X.export(out, tables, PERSONS, COMPANIES, None, None, "test",
             articles=X.normalise_articles(_articles(ev)), headlines=_titles(ev))
    monkeypatch.setattr(common, "DATA_DIR", out)
    st.cache_data.clear()
    at = AppTest.from_file(str(APP_DIR / "pages" / "3_Person.py"), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    html = " ".join(m.value for m in at.markdown)
    assert "What the news said" in html and "site0.com" in html and "javascript:" not in html
    assert "Title 0 on p_" in html  # the day's titles, from the frozen headlines table
    st.cache_data.clear()


def test_export_reads_the_frozen_table_once_the_contract_is_merged(tables, monkeypatch,
                                                                    tmp_path):
    """Contract #118: `gdelt_articles` read through read_table (fixture here), links exported."""
    from kpr.schemas import TABLES

    if "gdelt_articles" not in TABLES:
        pytest.skip("contract gdelt_articles not merged yet")
    monkeypatch.setenv("KPR_USE_FIXTURES", "1")
    articles = X.load_gdelt_articles()
    assert articles is not None and len(articles)
    out = tmp_path / "app"
    meta = X.export(out, tables, PERSONS, COMPANIES, None, None, "test", articles=articles)
    links = common.load_headlines(data_dir=out)
    assert len(links) == meta["gdelt_articles"]["links"] > 0
    assert (links.groupby(["person_id", "date"]).size() <= X.ARTICLES_PER_DAY).all()
    assert meta["gdelt_from"] == f"{articles['date'].min().year}-01-01"


# ---- titles of data's frozen `headlines` table (FNSPID + GKG, 2026-12-11) -------------------


def _titles(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for e in events.itertuples():
        day = pd.Timestamp(e.date_utc).normalize()
        for k in (0, 1, 3):
            for i in range(7):
                rows.append({"person_id": e.person_id, "date": day - pd.Timedelta(days=k),
                             "headline_id": f"{e.event_id}-{k}-{i}",
                             "title": f"Title {i} on {e.person_id}",
                             "source": "fnspid:" if i == 6 else f"gkg:site{i % 3}.com"})
    return pd.DataFrame(rows).drop_duplicates("headline_id")


def test_titles_keep_the_shock_day_and_the_day_before(tables):
    ev = tables["events"]
    titles = X.build_titles(_titles(ev), ev, limit=5)
    assert (titles.groupby(["person_id", "date"]).size() <= 5).all()
    days = pd.to_datetime(ev["date_utc"]).dt.normalize()
    allowed = {(p, d - pd.Timedelta(days=k)) for p, d in zip(ev["person_id"], days, strict=True)
               for k in (0, 1)}
    assert set(zip(titles["person_id"], titles["date"], strict=True)) <= allowed
    assert set(titles["source"]) <= {"site0.com", "site1.com", "site2.com", "FNSPID"}
    first = titles.groupby(["person_id", "date"]).head(4)  # one per outlet first
    assert (first.groupby(["person_id", "date"])["source"].nunique() == 4).all()
    assert (titles["url"] == "").all() and titles["tone"].isna().all()
    assert X.build_titles(None, ev).empty


def test_export_writes_titles_and_links_together_without_test_years(tables, tmp_path):
    ev = tables["events"]
    out = tmp_path / "app"
    meta = X.export(out, tables, PERSONS, COMPANIES, None, None, "test",
                    hidden_from=pd.Timestamp("2021-07-01"), headlines=_titles(ev),
                    articles=X.normalise_articles(_articles(ev)))
    news = common.load_headlines(data_dir=out)
    titled = news["title"] != ""
    assert titled.sum() == meta["headline_titles"]["titles"] > 0
    assert (news.loc[~titled, "url"].str.startswith("https://")).all() and (~titled).any()
    assert (news["date"] < pd.Timestamp("2021-07-01")).all()


def test_fixture_headlines_table_exports(tables, monkeypatch, tmp_path):
    monkeypatch.setenv("KPR_USE_FIXTURES", "1")
    from kpr.utils.io import read_table

    meta = X.export(tmp_path, tables, PERSONS, COMPANIES, None, None, "test",
                    headlines=read_table("headlines"))
    assert "headline_titles" in meta and "gdelt_from" in meta  # fixtures carry tone_rel
