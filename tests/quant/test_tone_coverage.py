"""Owner: quant session. Signs from tone_rel when GDELT tone covers only recent years (QR3)."""

import numpy as np
import pandas as pd
import pytest

from kpr.validation import robustness as RB
from kpr.validation import tone_coverage as TC

FIXTURES = RB.E.REPO_ROOT / "tests" / "fixtures"
T = pd.Timestamp
# Fixture panel covers 2020-2021: tone and news are kept only from this day, as GDELT tone
# covers only 2022-2025 in the real panel.
TONE_START = T("2021-01-01")


@pytest.fixture(scope="module")
def late_tone_tables():
    tables = {n: pd.read_parquet(FIXTURES / f"{n}.parquet") for n in RB.TABLE_NAMES}
    panel = tables["panel"].copy()
    early = panel["date"] < TONE_START
    panel.loc[early, ["tone_rel", "z_news"]] = np.nan
    panel.loc[early, "n_articles"] = 0
    tables["panel"] = panel
    return tables


def _events(rows):
    cols = ["event_id", "j0", "split", "excluded", "sign", "tone_rel", "z_news", "n_articles"]
    ev = pd.DataFrame(rows, columns=cols)
    ev["j0"] = pd.to_datetime(ev["j0"])
    return ev


def test_sign_detail_separates_measured_neutral_from_missing_tone():
    ev = _events([
        ["a", "2022-03-01", "validation", False, "negative", -2.0, 3.0, 5],
        ["b", "2022-03-02", "validation", False, "neutral", 0.4, 1.0, 5],
        ["c", "2022-03-03", "validation", False, "positive", 1.5, 3.0, 2],
        ["d", "2019-03-01", "train", False, "neutral", np.nan, np.nan, 0],
        ["e", "2019-03-02", "train", False, "negative", np.nan, np.nan, 0],
    ])
    assert list(TC.sign_detail(ev)) == ["negative", "neutral_tone", "positive",
                                        "neutral_no_tone", "finbert_negative"]
    # news rule of §7.2: z_news > 2 and at least 3 articles
    assert list(TC.news_confirmed(ev)) == [True, False, False, False, False]


def test_build_events_signs_only_where_tone_exists(late_tone_tables):
    ev = RB.run_variant(late_tone_tables, {}, universe={})
    early = pd.to_datetime(ev["date_utc"]) < TONE_START
    assert early.any() and (~early).any()
    detail = TC.sign_detail(ev)
    # no tone_rel and no headlines: every early shock is neutral for lack of tone
    assert set(detail[early]) == {"neutral_no_tone"}
    assert set(ev.loc[early, "sign"]) == {"neutral"}
    late = ev[~early]
    assert late["tone_rel"].notna().all()
    thr = RB.E.load_params()["tone_sign_threshold"]
    assert (late.loc[late["sign"] == "negative", "tone_rel"] < -thr).all()
    assert (late.loc[late["sign"] == "positive", "tone_rel"] > thr).all()
    assert (late.loc[late["sign"] == "neutral", "tone_rel"].abs() <= thr).all()
    assert {"negative", "positive"} <= set(late["sign"])


def test_news_confirmed_variant_keeps_only_covered_period(late_tone_tables):
    main = RB.run_variant(late_tone_tables, {}, universe={})
    news = RB.run_variant(late_tone_tables, RB.default_variants()["news_confirmed"],
                          universe={})
    assert 0 < len(news) < len(main)
    assert (pd.to_datetime(news["date_utc"]) >= TONE_START).all()
    assert (news["z_news"] > 2).all() and (news["n_articles"] >= 3).all()


def test_coverage_table_hides_test_signs():
    ev = _events([
        ["a", "2019-05-01", "train", False, "neutral", np.nan, np.nan, 0],
        ["b", "2022-05-01", "validation", False, "negative", -1.5, 3.0, 4],
        ["c", "2022-06-01", "validation", False, "neutral", 0.2, 0.5, 4],
        ["d", "2022-07-01", "validation", True, "positive", 2.0, 3.0, 4],
        ["e", "2024-05-01", "test", False, "negative", -3.0, 3.0, 4],
        ["f", "2024-06-01", "test", False, "neutral", np.nan, np.nan, 0],
    ])
    by_split = TC.coverage_table(ev, "split")
    assert list(by_split.index) == ["train", "validation", "test"]
    assert by_split.loc["validation", "kept"] == 2  # the excluded event is left out
    assert by_split.loc["validation", ["negative", "neutral_tone", "news_confirmed"]].tolist() \
        == [1, 1, 1]
    assert by_split.loc["train", "neutral_no_tone"] == 1
    assert by_split.loc["test", ["kept", "with_tone"]].tolist() == [2, 1]
    assert by_split.loc["test", ["negative", "neutral_no_tone", "share_tone"]].isna().all()
    by_year = TC.coverage_table(ev, "year")
    assert by_year.loc[2024, "negative"] != by_year.loc[2024, "negative"]  # NaN
    assert by_year.loc[2022, "with_tone"] == 2


def test_estimability_on_training_years_without_tone():
    rows = [[f"t{i}", f"{2015 + i % 7}-03-01", "train", False, "neutral", np.nan, np.nan, 0]
            for i in range(70)]
    rows += [[f"v{i}", f"{2022 + i % 2}-04-01", "validation", False,
              "negative" if i % 3 else "positive", -2.0 if i % 3 else 2.0, 3.0, 5]
             for i in range(40)]
    rows += [["x", "2024-04-01", "test", False, "negative", -2.0, 3.0, 5]]
    est = TC.estimability(_events(rows), min_signed=30)
    assert est.index.min() == 2015 and est.index.max() == 2023  # nothing on the test years
    train = est[est["train_only"]]
    assert list(train.index) == list(range(2015, 2022))
    assert (train["signed"] == 0).all() and not train["estimable"].any()
    assert est.loc[2022, "signed"] == 20 and not est.loc[2022, "estimable"]
    assert est.loc[2023, "signed"] == 40 and est.loc[2023, "estimable"]
    text = TC.verdict(est, 30)
    assert "not estimable on the training period" in text and "2023" in text
    assert "at most 0 signed events" in text


def test_min_signed_events_reads_ml_params():
    assert TC.min_signed_events() >= 1


def test_main_on_fixtures_writes_tables(tmp_path, monkeypatch):
    monkeypatch.setenv("KPR_USE_FIXTURES", "1")
    assert TC.main(["--out-dir", str(tmp_path)]) == 0
    cov = pd.read_csv(tmp_path / "tone_coverage.csv")
    assert {"by", "key", "kept", "with_tone", "neutral_no_tone"} <= set(cov.columns)
    assert (tmp_path / "tone_estimability.csv").exists()
