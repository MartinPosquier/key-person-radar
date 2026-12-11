"""Frozen: every fixture matches its contract, and validate() catches common mistakes."""

import pandas as pd
import pytest

from kpr.schemas import TABLES, SchemaError, validate
from kpr.utils.io import FIXTURES_DIR


@pytest.mark.parametrize("name", sorted(TABLES))
def test_fixture_matches_contract(name):
    path = FIXTURES_DIR / TABLES[name].filename
    assert path.exists(), f"missing fixture {path.name}: run python scripts/make_fixtures.py"
    validate(pd.read_parquet(path), name)


def test_missing_column_is_rejected():
    df = pd.read_parquet(FIXTURES_DIR / "vix.parquet").drop(columns="vix")
    with pytest.raises(SchemaError, match="missing columns"):
        validate(df, "vix")


def test_duplicate_keys_are_rejected():
    df = pd.read_parquet(FIXTURES_DIR / "vix.parquet")
    with pytest.raises(SchemaError, match="duplicate keys"):
        validate(pd.concat([df, df.head(1)]), "vix")


def test_bad_sign_is_rejected():
    df = pd.read_parquet(FIXTURES_DIR / "events.parquet")
    df.loc[0, "sign"] = "bad"
    with pytest.raises(SchemaError, match="sign must be"):
        validate(df, "events")


def test_extra_columns_only_where_allowed():
    vix = pd.read_parquet(FIXTURES_DIR / "vix.parquet").assign(extra=1.0)
    with pytest.raises(SchemaError, match="undeclared"):
        validate(vix, "vix")
    features = pd.read_parquet(FIXTURES_DIR / "features.parquet").assign(new_feature=1.0)
    validate(features, "features")


def test_bad_region_is_rejected():
    df = pd.read_parquet(FIXTURES_DIR / "ff_factors.parquet")
    df.loc[0, "region"] = "ASIA"
    with pytest.raises(SchemaError, match="region must be"):
        validate(df, "ff_factors")


def test_events_accept_missing_z_news():
    """Attention-only shocks have no news window, so z_news may be missing."""
    df = pd.read_parquet(FIXTURES_DIR / "events.parquet")
    df.loc[df.index[:3], "z_news"] = float("nan")
    validate(df, "events")


def test_panel_rejects_missing_n_articles():
    """n_articles stays required: write 0 when there is no article."""
    df = pd.read_parquet(FIXTURES_DIR / "panel.parquet")
    df["n_articles"] = df["n_articles"].astype("float")
    df.loc[df.index[0], "n_articles"] = float("nan")
    with pytest.raises(SchemaError):
        validate(df, "panel")


def test_scores_accept_missing_s_minus_s_plus():
    """S- and S+ are not estimable while no event has a sign; V may still be published."""
    df = pd.read_parquet(FIXTURES_DIR / "scores.parquet")
    for col in ["s_minus_raw", "s_plus_raw", "s_minus", "s_plus"]:
        df[col] = float("nan")
    validate(df, "scores")


def test_gdelt_articles_require_url_and_tone():
    """GDELT links are keyed by URL and always carry the GKG tone (no title column)."""
    df = pd.read_parquet(FIXTURES_DIR / "gdelt_articles.parquet")
    assert "title" not in df.columns
    with pytest.raises(SchemaError):
        validate(df.drop(columns="tone"), "gdelt_articles")
    with pytest.raises(SchemaError, match="duplicate keys"):
        validate(pd.concat([df, df.head(1)]), "gdelt_articles")
