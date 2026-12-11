"""Owner: ml session. MR1 (PARALLEL_SESSIONS.md §12): attention-only shocks.

With the attention-only sample, `z_news` is missing on days without articles (contract
PR #53) and most events have no tone. Every ml step must accept both.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kpr.build.features import build_features
from kpr.models import mixed as M
from kpr.models.baselines import make_baselines
from kpr.models.cv import load_ml_params, modelling_frame
from kpr.models.tune import CLASSIFIERS, REGRESSORS, make_model
from kpr.schemas import validate
from kpr.scores import export_app as X
from kpr.scores import sensitivity as SE
from kpr.scores import smoothing as SM
from kpr.scores import value as VA

APP_DIR = Path(__file__).resolve().parents[2] / "app"
sys.path.insert(0, str(APP_DIR))

import common  # noqa: E402

COMPANIES = pd.DataFrame({"company_id": ["FAKE1", "FAKE2", "FAKE3"],
                          "region": ["US", "US", "EU"], "sector": ["S1", "S2", "S3"],
                          "market_index": ["^GSPC", "^GSPC", "^STOXX"]})


@pytest.fixture(scope="module")
def mp():
    m = pytest.MonkeyPatch()
    yield m
    m.undo()


@pytest.fixture(scope="module")
def tables(mp):
    mp.setenv("KPR_USE_FIXTURES", "1")
    from kpr.utils.io import read_table

    names = ("events", "panel", "prices", "market", "vix", "mandates", "trends_ratio",
             "wiki_views", "gdelt_daily", "scores")
    t = {n: read_table(n) for n in names}
    ev = t["events"].copy()  # attention-only shocks: no news on a third, no tone on a third
    ev.loc[ev.index % 3 == 0, "z_news"] = np.nan
    ev.loc[ev.index % 3 == 1, ["tone_rel", "tone_neg_share"]] = np.nan
    ev.loc[ev["tone_rel"].isna(), "sign"] = "neutral"
    t["events"] = ev
    return t


@pytest.fixture(scope="module")
def features(tables):
    names = ("panel", "prices", "market", "vix", "mandates", "trends_ratio", "wiki_views",
             "gdelt_daily")
    return build_features(tables["events"], **{n: tables[n] for n in names},
                          companies=COMPANIES)


@pytest.fixture(scope="module")
def params():
    p = load_ml_params()
    p["scores"]["min_signed_events"] = 1
    return p


def test_features_keep_missing_news_and_tone(features, tables):
    validate(features, "features")
    f = features.set_index("event_id")
    ev = tables["events"].set_index("event_id")
    assert f.loc[ev.index[ev["z_news"].isna()], "z_news"].isna().all()
    assert f.loc[ev.index[ev["tone_rel"].isna()], ["tone_neg", "tone_pos"]].isna().all().all()
    assert f["z_wiki"].notna().all()


def test_every_model_fits_with_missing_news_and_tone():
    rng = np.random.default_rng(0)
    n = 300
    X_ = pd.DataFrame({"z_wiki": rng.normal(4, 1, n), "z_news": rng.normal(2, 1, n),
                       "tone_neg": rng.uniform(0, 2, n), "vix": rng.normal(20, 5, n)})
    X_.loc[X_.index % 2 == 0, "z_news"] = np.nan
    X_.loc[X_.index % 3 == 0, "tone_neg"] = np.nan
    y = 0.01 * X_["z_wiki"] + rng.normal(0, 0.01, n)
    cols = list(X_.columns)
    for name in REGRESSORS:
        assert np.isfinite(make_model(name, cols).fit(X_, y).predict(X_)).all(), name
    for name in CLASSIFIERS:
        clf = make_model(name, cols, "classification").fit(X_, (y > y.median()).astype(int))
        assert np.isfinite(clf.predict_proba(X_)).all(), name
    X_b = X_.assign(company_id="C")
    for name, model in make_baselines(cols).items():
        assert np.isfinite(model.fit(X_b, y).predict(X_b)).all(), name


def test_mixed_model_leaves_untoned_events_out(features, tables, params):
    frame = modelling_frame(tables["events"], features, ("train", "validation"))
    data = M.prepare(frame, params["mixed"]["controls"], 1)
    assert data[list(M.TONE)].notna().all().all()
    assert len(data) == int(frame[list(M.TONE)].notna().all(axis=1).sum())


def test_profiles_count_signed_events_and_pool_missing_tone():
    rows = []
    for pid, tones in (("toned", [-2.0, -1.0, 0.5, 1.5]), ("silent", [np.nan] * 3)):
        for i, t in enumerate(tones):
            rows.append({"person_id": pid, "company_id": "C", "z_wiki": 4.0, "tone_rel": t,
                         "j0": pd.Timestamp(f"2020-0{i + 1}-15")})
    frame = pd.DataFrame(rows)
    prof = SE.window_profiles(frame, ["z_wiki"], [2020], 3, min_signed=2).set_index(
        "person_id")
    assert prof.loc["toned", "n_events"] == 4 and prof.loc["silent", "n_events"] == 0
    assert prof.loc["silent", "n_events_all"] == 3
    assert prof.loc["silent", "tone_source"] == "pooled"
    assert prof.loc["silent", "tone_q10"] == pytest.approx(prof.loc["toned", "tone_q10"])
    assert SE.window_profiles(frame, ["z_wiki"], [2020], 3, min_signed=10).empty
    assert len(SE.window_profiles(frame, ["z_wiki"], [2020], 3)) == 2  # V: no gate


def test_scores_and_export_accept_missing_news(features, tables, params, tmp_path):
    sens = SE.build_sensitivities(tables["events"], features, params, ("train", "validation"),
                                  n_boot=3, mandates=tables["mandates"], companies=COMPANIES)
    assert len(sens) and sens["s_minus_raw"].notna().all()
    value = VA.build_values(tables["events"], features, params, ("train", "validation"),
                            {n: tables[n] for n in ("prices", "market")},
                            VA.load_departures(), COMPANIES, n_model_boot=3)
    scale = SM.load_or_compute_scale(sens, write=False)
    scores = SM.build_scores(sens, value, tables["mandates"], COMPANIES, params, scale)
    validate(scores, "scores")

    X.export(tmp_path, {**tables, "scores": scores}, [], [], None, None, "test")
    for name in common.APP_FILES:
        common.load_frame(name, data_dir=tmp_path)
    assert pd.read_parquet(tmp_path / "events.parquet")["z_news"].isna().any()


def test_no_signed_event_means_no_s_minus_s_plus(features, tables, params):
    untoned = tables["events"].assign(tone_rel=np.nan, tone_neg_share=np.nan, sign="neutral")
    feats = features.assign(tone_rel=np.nan, tone_neg=np.nan, tone_pos=np.nan,
                            tone_x_attention=np.nan, tone_x_founder=np.nan)
    out = SE.build_sensitivities(untoned, feats, params, ("train", "validation"), n_boot=0)
    assert out.empty


def test_scores_publish_v_when_no_event_is_signed(features, tables, params, tmp_path):
    """Contract #60: S-/S+ empty, V published, and no 0-10 scale computed from nothing."""
    untoned = tables["events"].assign(tone_rel=np.nan, tone_neg_share=np.nan, sign="neutral")
    feats = features.assign(tone_rel=np.nan, tone_neg=np.nan, tone_pos=np.nan,
                            tone_x_attention=np.nan, tone_x_founder=np.nan)
    sens = SE.build_sensitivities(untoned, feats, params, ("train", "validation"), n_boot=0)
    value = VA.build_values(untoned, feats, params, ("train", "validation"),
                            {n: tables[n] for n in ("prices", "market")},
                            VA.load_departures(), COMPANIES, n_model_boot=0)
    scores = SM.build_scores(sens, value, tables["mandates"], COMPANIES, params, None)
    validate(scores, "scores")
    assert len(scores) == len(value)
    assert scores[["s_minus_raw", "s_plus_raw", "s_minus", "s_plus"]].isna().all().all()
    assert scores["v_pct"].notna().all() and (scores["n_events"] == 0).all()

    import streamlit as st
    from streamlit.testing.v1 import AppTest

    X.export(tmp_path, {**tables, "events": untoned, "scores": scores}, [], [], None, None,
             "test")
    mp = pytest.MonkeyPatch()
    mp.setattr(common, "DATA_DIR", tmp_path)
    st.cache_data.clear()
    try:
        for page in ("Home.py", "pages/1_All_estimates.py", "pages/2_Company.py",
                     "pages/3_Person.py", "pages/4_Compare.py"):
            at = AppTest.from_file(str(APP_DIR / page), default_timeout=60).run()
            assert not at.exception, (page, [e.value for e in at.exception])
            # V is a stock-level estimate: no person ranking, no value at risk per person
            texts = [x.value for x in (*at.markdown, *at.caption, *at.info, *at.title)]
            assert any("stock-level estimate" in t for t in texts), page
            assert not any("at risk" in t or "Top 10" in t for t in texts), page
            if page == "pages/1_All_estimates.py":
                assert any("not estimable yet" in c.value for c in at.caption)
                assert "rank" not in at.dataframe[0].value.columns
            if page == "pages/3_Person.py":
                assert any("not estimable yet" in t.lower() for t in texts)
                assert not any("rests on 0 shocks" in w.value for w in at.warning)
    finally:
        mp.undo()
        st.cache_data.clear()


def test_smoothing_skips_a_year_without_estimate():
    rows = pd.DataFrame({"person_id": "p", "company_id": "C", "year": [2018, 2019, 2020],
                         "target": [4.0, np.nan, 10.0], "group_mean": 5.0,
                         "succession_flag": False})
    out = SM.smooth(rows, "target", omega=0.4, cap=2.0).tolist()
    assert out[0] == 4.0 and np.isnan(out[1])
    assert out[2] == pytest.approx(6.0)  # 0.4*10 + 0.6*4 = 6.4, capped at 4 + 2


def test_export_hides_predictions_on_the_test_split(tables, tmp_path):
    car_pred = pd.Series(0.01, index=tables["events"]["event_id"])
    ev = X.build_events(tables["events"], car_pred)
    assert ev.loc[ev["split"] == "test", "car_pred"].isna().all()
    assert ev.loc[ev["split"] != "test", "car_pred"].notna().all()


def test_tone_outside_the_training_split_gives_no_s_minus_s_plus(features, tables, params):
    """GDELT tone from 2022 only (validation): the models learned no tone effect (MR3)."""
    ev = tables["events"].copy()
    untrained = ev["split"] == "train"
    ev.loc[untrained, ["tone_rel", "tone_neg_share"]] = np.nan
    feats = features.copy()
    cols = ["tone_rel", "tone_neg", "tone_pos", "tone_x_attention", "tone_x_founder"]
    feats.loc[feats["event_id"].isin(ev.loc[untrained, "event_id"]), cols] = np.nan
    assert ev.loc[~untrained, "tone_rel"].notna().any()
    out = SE.build_sensitivities(ev, feats, params, ("train", "validation"), n_boot=0)
    assert out.empty
