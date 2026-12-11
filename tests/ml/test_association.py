"""Owner: ml session. Home "What we found": the quant headline comparison, from the
scar_robustness table to meta.json to the page (decisions/quant/2026-12-08-scar-robustness.md)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

APP_DIR = Path(__file__).resolve().parents[2] / "app"
sys.path.insert(0, str(APP_DIR))

import common  # noqa: E402

from kpr.scores import export_app as X  # noqa: E402

COLS = ["placebo", "window", "n_companies", "n_real", "n_placebo", "real_mean", "placebo_mean",
        "gap", "gap_lo", "gap_hi", "share_boot_le_0", "p_wilcoxon", "p_wilcoxon_greater"]


def _table(tmp_path: Path) -> Path:
    rows = [
        ["random_dates", "[0,1]", 41, 1240, 980, 0.857, 0.683, 0.174, 0.082, 0.265, 0, 2e-4, 1e-4],
        ["random_dates", "[0,2]", 41, 1240, 978, 0.8434, 0.7176, 0.1258, 0.0417, 0.2085, 0.0013,
         0.0031, 0.0016],
        ["unrelated_people", "[0,2]", 41, 1240, 628, 0.843, 0.684, 0.159, 0.07, 0.249, 0, 0.002,
         0.001],
    ]
    path = tmp_path / "scar_robustness.csv"
    pd.DataFrame(rows, columns=COLS).to_csv(path, index=False)
    return path


def test_reads_the_random_dates_row_of_window_0_2(tmp_path):
    a = X.association_from_quant(_table(tmp_path))
    assert a["placebo"] == "random_dates" and a["window"] == "[0,2]"
    assert (a["real"], a["placebo_mean"], a["gap"]) == (0.8434, 0.7176, 0.1258)
    assert (a["gap_lo"], a["gap_hi"], a["p_two_sided"]) == (0.0417, 0.2085, 0.0031)
    assert (a["companies"], a["n_real"], a["n_placebo"]) == (41, 1240, 978)


def test_missing_table_or_row_gives_none(tmp_path):
    assert X.association_from_quant(tmp_path / "absent.csv") is None
    path = _table(tmp_path)
    pd.read_csv(path).query("window != '[0,2]'").to_csv(path, index=False)
    assert X.association_from_quant(path) is None


def test_refresh_rewrites_only_the_association_key(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps({"demo": False, "hidden_from": "2024-01-01",
                                                    "association": {"real": 0.84}}))
    a = X.association_from_quant(_table(tmp_path))
    meta = X.refresh_association(tmp_path, a)
    assert meta["association"] == a and meta["hidden_from"] == "2024-01-01"
    assert json.loads((tmp_path / "meta.json").read_text())["association"]["gap"] == 0.1258
    assert "association" not in X.refresh_association(tmp_path, None)


def test_home_sentence_reads_the_new_figures(tmp_path):
    text = common.association_text(X.association_from_quant(_table(tmp_path)))
    for part in ("over J0–J+2", "0.84 vs 0.72 per company", "a gap of 0.13",
                 "95% company-bootstrap interval 0.04 to 0.21", "41 companies",
                 "two-sided paired test p = 0.003", "training and validation years only",
                 "association, not causation"):
        assert part in text, part
    bare = common.association_text(None)
    assert "association, not causation" in bare and "vs" not in bare


def test_app_meta_holds_the_corrected_headline():
    a = common.load_meta()["association"]
    assert a["placebo"] == "random_dates" and a["window"] == "[0,2]"
    assert round(a["placebo_mean"], 2) == 0.73 and round(a["gap"], 2) == 0.12
    assert (round(a["gap_lo"], 2), round(a["gap_hi"], 2)) == (0.03, 0.21)
    assert a["companies"] == 43  # quant's rerun with the GDELT tone (2026-12-11, PR #120)


def test_home_shows_the_corrected_headline():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP_DIR / "Home.py"), default_timeout=60).run()
    assert not at.exception
    card = next(m.value for m in at.markdown if "What we found" in m.value)
    assert "0.85 vs 0.73" in card and "0.03 to 0.21" in card and "p = 0.006" in card
    assert "0.74" not in card and "celebrit" not in card.lower()  # no longer separates


def test_fixture_runs_never_need_kpr_data_dir(monkeypatch, tmp_path):
    """Regression (#92): main() read KPR_DATA_DIR before the fixture guard, so CI failed."""
    monkeypatch.delenv("KPR_DATA_DIR", raising=False)
    monkeypatch.setenv("KPR_USE_FIXTURES", "1")
    assert X.main([]) == 2  # refuses to overwrite app/data
    assert X.main(["--association-only"]) == 2
    (tmp_path / "meta.json").write_text(json.dumps({"demo": True}))
    assert X.main(["--association-only", "--out", str(tmp_path)]) == 0
    assert "association" not in json.loads((tmp_path / "meta.json").read_text())
