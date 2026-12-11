"""Owner: ml session. Tests for the Streamlit app (task M1).

- the helpers of app/common.py on small hand-made frames;
- every page renders without exception on the demo files of app/data/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

APP_DIR = Path(__file__).resolve().parents[2] / "app"
sys.path.insert(0, str(APP_DIR))

import common  # noqa: E402

PAGES = ["Home.py", *sorted(p.relative_to(APP_DIR).as_posix()
                            for p in (APP_DIR / "pages").glob("*.py"))]


def test_every_page_of_the_dossier_exists():
    names = " ".join(PAGES)
    for page in ["All_estimates", "Company", "Person", "Compare", "Shock_explorer",
                 "Case_study", "Methodology"]:
        assert page in names


def test_demo_files_have_required_columns():
    for name in common.APP_FILES:
        common.load_frame(name)  # raises AppDataError on a missing column


def test_load_frame_reports_missing_file(tmp_path):
    with pytest.raises(common.AppDataError, match="missing"):
        common.load_frame("scores", data_dir=tmp_path)


def test_load_frame_reports_missing_column(tmp_path):
    pd.DataFrame({"person_id": ["a"]}).to_parquet(tmp_path / "entities.parquet")
    with pytest.raises(common.AppDataError, match="lacks columns"):
        common.load_frame("entities", data_dir=tmp_path)


def test_company_dependence_is_max_and_upper_bound_is_sum():
    scores = pd.DataFrame({
        "company_id": ["C", "C", "D"], "year": [2020, 2020, 2020],
        "person_id": ["a", "b", "c"], "v_pct": [3.0, 1.5, 2.0],
    })
    dep = common.company_dependence(scores).set_index("company_id")
    assert dep.loc["C", "dependence_index"] == 3.0
    assert dep.loc["C", "upper_bound"] == 4.5
    assert dep.loc["C", "n_persons"] == 2


def test_latest_year_keeps_most_recent_row():
    scores = pd.DataFrame({"person_id": ["a", "a", "b"], "company_id": ["C", "C", "D"],
                           "year": [2020, 2021, 2020], "v_pct": [1.0, 2.0, 3.0]})
    latest = common.latest_year(scores).set_index("person_id")
    assert latest.loc["a", "year"] == 2021


def test_honest_display_formatting():
    assert common.fmt_v(6.0, 3.0, 9.0) == "6.0% [3.0–9.0%] (estimate)"
    assert "estimate" in common.fmt_v(6.0, float("nan"), float("nan"))
    assert common.fmt_score(10.0) == "10.0 (capped)"
    assert common.fmt_score(4.21) == "4.2"
    assert common.confidence_badge(7) == "low confidence"
    assert common.confidence_badge(8) == ""
    assert common.fmt_usd(2.5e9) == "$2.5bn"


def test_mean_car_curve_cumulates_abnormal_returns():
    dates = pd.bdate_range("2021-01-01", periods=30)
    daily = pd.DataFrame({"company_id": "C", "date": dates, "ar": 0.0})
    daily.loc[15, "ar"] = -0.05  # the shock day
    events = pd.DataFrame({"event_id": ["e"], "company_id": ["C"], "j0": [dates[15]],
                           "sign": ["negative"]})
    curve = common.mean_car_curve(events, daily, window=10).set_index("k")
    assert curve.loc[-1, "car"] == 0.0
    assert curve.loc[0, "car"] == pytest.approx(-0.05)
    assert curve.loc[10, "car"] == pytest.approx(-0.05)
    assert len(curve) == 21


def test_mean_car_curve_skips_events_too_close_to_the_edges():
    dates = pd.bdate_range("2021-01-01", periods=12)
    daily = pd.DataFrame({"company_id": "C", "date": dates, "ar": 0.01})
    events = pd.DataFrame({"event_id": ["e"], "company_id": ["C"], "j0": [dates[2]],
                           "sign": ["positive"]})
    assert common.mean_car_curve(events, daily).empty


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_on_demo_data(page):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_DIR / page), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    texts = [m.value for m in at.markdown]
    assert any(common.DISCLAIMER in t for t in texts), "disclaimer missing"


def test_app_data_shows_no_test_years():
    """The test split stays closed until M12: no test event, nothing dated from the boundary."""
    meta = common.load_meta()
    start = pd.Timestamp(meta["hidden_from"])
    frames = common.hide_test_rows({n: common.load_frame(n) for n in common.APP_FILES}, meta)
    for raw, kept in ((common.load_frame("events"), frames["events"]),):
        assert (raw["split"] != "test").all() and (raw["j0"] < start).all()  # export
        assert (kept["split"] != "test").all() and (kept["j0"] < start).all()  # loader
    assert (frames["daily"]["date"] < start).all()


def test_loader_hides_test_rows_even_from_an_old_export():
    events = pd.DataFrame({"event_id": ["a", "b", "c", "d"],
                           "split": ["train", "test", "reserved", "validation"],
                           "j0": pd.to_datetime(["2020-05-01", "2024-02-01", "2025-03-01",
                                                 "2023-06-01"])})
    daily = pd.DataFrame({"date": pd.to_datetime(["2023-12-29", "2024-01-02"])})
    out = common.hide_test_rows({"events": events, "daily": daily},
                                {"hidden_from": "2024-01-01"})
    assert out["events"]["event_id"].tolist() == ["a", "d"]
    assert len(out["daily"]) == 1
    no_meta = common.hide_test_rows({"events": events, "daily": daily}, {})
    assert "b" not in set(no_meta["events"]["event_id"])  # the test split goes anyway


def test_export_drops_the_test_years():
    from kpr.scores.export_app import hide_test_years, test_start

    assert test_start() == pd.Timestamp("2024-01-01")  # config/params/quant.yaml
    frames = {"events": pd.DataFrame({"split": ["train", "test", "reserved"],
                                      "j0": pd.to_datetime(["2021-01-04", "2024-03-01",
                                                            "2025-05-05"])}),
              "daily": pd.DataFrame({"date": pd.to_datetime(["2023-12-29", "2024-01-02"])})}
    out = hide_test_years(frames, pd.Timestamp("2024-01-01"))
    assert out["events"]["split"].tolist() == ["train"] and len(out["daily"]) == 1


# ---- professor's feedback of 2026-12-08: labels, shock context, headlines -------------------


def _daily_one_stock(n=120, shock_at=100):
    dates = pd.bdate_range("2020-01-01", periods=n)
    ar = [0.01 if i % 2 else -0.01 for i in range(n)]
    ar[shock_at], ar[shock_at + 1], ar[shock_at + 2] = 0.03, 0.02, 0.01
    views = [100.0] * n
    views[shock_at] = 800.0
    close = [100.0 * (1.001 ** i) for i in range(n)]
    return pd.DataFrame({"person_id": "p", "company_id": "C", "date": dates, "views": views,
                         "close_adj": close, "ar": ar}), dates[shock_at]


def test_labels_always_carry_the_company():
    assert common.company_label("Nvidia", "NVDA") == "Nvidia (NVDA)"
    assert common.person_label("Jensen Huang", "Nvidia", "NVDA") == "Jensen Huang — Nvidia (NVDA)"


def test_logo_path_is_none_without_a_file(tmp_path):
    assert common.logo_path("NVDA", logo_dir=tmp_path) is None
    (tmp_path / "NVDA.png").write_bytes(b"png")
    assert common.logo_path("NVDA", logo_dir=tmp_path) == tmp_path / "NVDA.png"


def test_shock_context_and_window():
    daily, j0 = _daily_one_stock()
    event = {"person_id": "p", "company_id": "C", "j0": j0, "car_0_2": 0.06}
    ctx = common.shock_context(event, daily)
    assert ctx["car"] == 0.06
    assert ctx["before"] == pytest.approx(0.01)  # days 95-99: three +1 %, two -1 %
    assert ctx["views_x"] == pytest.approx(8.0)
    assert ctx["usual"] > 0 and ctx["ratio"] == pytest.approx(0.06 / ctx["usual"])
    assert ctx["market"] == pytest.approx(ctx["raw"] - 0.06)
    win = common.shock_window(event, daily, window=3)
    assert win["k"].tolist() == [-3, -2, -1, 0, 1, 2, 3]
    assert win.loc[win["k"] == -1, "price"].iloc[0] == pytest.approx(100.0)


def test_shock_context_survives_a_short_series():
    daily, j0 = _daily_one_stock(n=4, shock_at=1)
    ctx = common.shock_context({"person_id": "p", "company_id": "C", "j0": j0,
                                "car_0_2": 0.01}, daily)
    assert ctx["usual"] != ctx["usual"] and ctx["before"] != ctx["before"]  # NaN, no error


def test_headlines_for_keeps_the_day_and_the_day_before(tmp_path):
    assert common.load_headlines(data_dir=tmp_path) is None
    heads = pd.DataFrame({"person_id": ["p", "p", "p", "q"],
                          "date": pd.to_datetime(["2020-05-04", "2020-05-05", "2020-05-09",
                                                  "2020-05-05"]),
                          "title": ["a", "b", "c", "d"], "source": "s"})  # no url column
    heads.to_parquet(tmp_path / "headlines.parquet")
    loaded = common.load_headlines(data_dir=tmp_path)
    got = common.headlines_for(loaded, "p", pd.Timestamp("2020-05-05"))
    assert got["title"].tolist() == ["b", "a"]


def test_plain_reading_is_an_association_in_percent():
    daily, j0 = _daily_one_stock()
    events = pd.DataFrame({"car_0_2": [0.06, -0.02]})
    text = common.plain_reading("Ann Lee", "Acme", events, daily, "C")
    assert "4.0%" in text and "association" in text and "2 times" in text
    empty = common.plain_reading("Ann Lee", "Acme", events.iloc[:0], daily, "C")
    assert "no usable attention spike" in empty


# ---- GDELT context of a shock (MR3, user request of 2026-12-11) ----------------------------


def _event(day: str, tone=float("nan"), sign="neutral", **extra) -> pd.Series:
    return pd.Series({"person_id": "p", "j0": pd.Timestamp(day), "date_utc": pd.Timestamp(day),
                      "tone_rel": tone, "sign": sign, "tone_neg_share": 0.4, "n_articles": 12,
                      **extra})


def test_news_context_says_no_gdelt_data_before_its_start():
    start = pd.Timestamp("2022-01-01")
    old = common.news_context(_event("2021-06-01"), start)
    assert old["label"] == common.NO_GDELT and not old["covered"]
    assert old["n_articles"] != old["n_articles"]  # FNSPID counts are not GDELT's
    assert common.news_context(_event("2023-03-01"), None)["label"] == common.NO_GDELT
    finbert = common.news_context(_event("2019-01-02", sign="negative"), start)
    assert finbert["label"] == "Bad news" and "FinBERT" in finbert["source"]
    good = common.news_context(_event("2022-05-02", tone=1.8, sign="positive"), start)
    assert (good["label"], good["source"], good["tone"]) == ("Good news", "GDELT tone", 1.8)
    assert good["n_articles"] == 12 and good["neg_share"] == 0.4
    gap = common.news_context(_event("2022-01-10"), start)
    assert gap["label"] == "No tone" and gap["covered"]


def test_news_context_uses_the_utc_day_of_the_spike():
    # Spike on Friday 2021-12-31 (UTC), first trading session Monday 2022-01-03.
    ev = _event("2022-01-03")
    ev["date_utc"] = pd.Timestamp("2021-12-31 22:00", tz="UTC")
    assert common.shock_day(ev) == pd.Timestamp("2021-12-31")
    assert not common.has_gdelt(ev, pd.Timestamp("2022-01-01"))


def test_headlines_carry_gdelt_links_without_titles(tmp_path):
    links = pd.DataFrame({"person_id": ["p", "p", "p", "q"],
                          "date": pd.to_datetime(["2023-05-05", "2023-05-04", "2023-05-03",
                                                  "2023-05-05"]),
                          "title": ["", "", "", ""], "source": ["b.com", "a.com", "a.com", "q.com"],
                          "url": ["https://b.com/1", "https://a.com/2", "https://a.com/3",
                                  "https://q.com/4"], "tone": [1.0, -2.0, 0.0, 0.0]})
    links.to_parquet(tmp_path / "headlines.parquet")
    loaded = common.load_headlines(data_dir=tmp_path)
    got = common.headlines_for(loaded, "p", pd.Timestamp("2023-05-05"), limit=10)
    assert got["url"].tolist() == ["https://b.com/1", "https://a.com/2"]
    assert got["tone"].tolist() == [1.0, -2.0]
    links.assign(title="Kind&#x2026; &amp; more").to_parquet(tmp_path / "headlines.parquet")
    assert common.load_headlines(data_dir=tmp_path)["title"].iloc[0] == "Kind… & more"
    links.drop(columns="tone").to_parquet(tmp_path / "headlines.parquet")
    assert common.load_headlines(data_dir=tmp_path)["tone"].isna().all()
