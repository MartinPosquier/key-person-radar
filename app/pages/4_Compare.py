"""Compare two persons side by side, Huang vs Pouyanné by default (dossier §12.2)."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
from common import (
    cached_meta,
    company_label,
    gap_reading,
    latest_year,
    load_all,
    logo_path,
    page_header,
    v_reading,
)
from ui import esc, html_block, pill

st.set_page_config(page_title="Compare · Key-Person Risk Radar", layout="wide",
                   initial_sidebar_state="collapsed")
page_header("Compare", "Two leaders and their companies' stocks, with the uncertainty.")
st.info(v_reading(cached_meta()))

data = load_all()
latest = latest_year(data["scores_named"]).sort_values("person_name")
latest = latest.drop_duplicates("person_id")  # one company per person in the pickers
names = {r.person_id: f"{r.person_name} ({r.company_name})" for r in latest.itertuples()}
ids = list(names)

if len(ids) < 2:
    st.info("At least two persons are needed.")
    st.stop()

defaults = [p for p in ("jensen_huang", "patrick_pouyanne") if p in names]
defaults += [p for p in ids if p not in defaults][: 2 - len(defaults)]
col_a, col_b = st.columns(2)
a = col_a.selectbox("Leader A", ids, index=ids.index(defaults[0]), format_func=names.get,
                    help="Type a name or a company to search.")
b = col_b.selectbox("Leader B", ids, index=ids.index(defaults[1]), format_func=names.get,
                    help="Type a name or a company to search.")
pair = latest.set_index("person_id").loc[[a, b]]
pair["axis"] = [f"{r.person_name}<br>{company_label(r.company_name, r.company_id)}"
                for r in pair.itertuples()]


def company_card(r) -> str:
    """Who the leader is and which company: ticker badge (or logo), sector, region, role."""
    logo = logo_path(r.company_id)
    badge = ("" if logo else
             f'<div class="kpr-avatar" style="margin:0;flex:none;width:64px;height:64px;'
             f'border-radius:14px;font-size:15px">{esc(r.company_id)}</div>')
    founder = " · founder" if bool(r.founder) else ""
    who = pill(f"{r.person_name}, {r.role}{founder}", "teal")
    return (f'<div class="kpr-card" style="display:flex;gap:18px;align-items:center">{badge}'
            f'<div><div class="value" style="margin:0">{esc(r.company_name)}</div>'
            f'<div class="kpr-muted">{esc(r.company_id)} · {esc(r.sector)} · {esc(r.region)}'
            f'</div><div style="margin-top:8px">{who}</div></div></div>')


for col, (_pid, r) in zip(st.columns(2), pair.iterrows(), strict=True):
    with col:
        logo = logo_path(r.company_id)
        if logo:
            st.image(str(logo), width=96)
        html_block(company_card(r))

has_s = bool(pair[["s_minus", "s_plus"]].notna().all().all())
if not has_s:
    st.info("S⁻ and S⁺ are not estimable: the press tone starts in 2022, after "
            "the years the models learn from (2015–2021).")
fig = go.Figure()
for label, col, lo, hi in (("S⁻", "s_minus", "s_minus_lo", "s_minus_hi"),
                           ("S⁺", "s_plus", "s_plus_lo", "s_plus_hi")):
    fig.add_bar(
        name=label, x=pair["axis"], y=pair[col],
        error_y={"type": "data", "symmetric": False,
                 "array": (pair[hi] - pair[col]).clip(lower=0),
                 "arrayminus": (pair[col] - pair[lo]).clip(lower=0)},
    )
fig.update_layout(barmode="group", yaxis={"range": [0, 10.5], "title": "Score (0–10)"},
                  height=380)
if has_s:
    st.plotly_chart(fig, width="stretch", theme=None)



def compare_cell(mid, lo, hi, unit="%", big=False) -> str:
    if mid != mid:
        return '<div class="val">n/a</div>'
    sign = "+" if unit == " pts" else ""
    interval = ("" if lo != lo or hi != hi
                else f"<small>90% interval {lo:{sign}.1f} to {hi:{sign}.1f}{unit}</small>")
    return (f'<div class="val{" big" if big else ""}">{mid:{sign}.1f}{unit}{interval}</div>')


def compare_symbol(a_mid, b_mid, tol) -> tuple[str, bool, bool]:
    """'>' or '<' when the two values differ by more than `tol` (a share of the larger value,
    or points for the gap), '≈' when they are that close."""
    if a_mid != a_mid or b_mid != b_mid:
        return '<div class="sym eq">·</div>', False, False
    if abs(a_mid - b_mid) <= tol(a_mid, b_mid):
        return '<div class="sym eq" title="Within 10% of each other">≈</div>', False, False
    if a_mid > b_mid:
        return '<div class="sym">&gt;</div>', True, False
    return '<div class="sym">&lt;</div>', False, True


ra, rb = pair.iloc[0], pair.iloc[1]
rows_html = [
    '<div class="row"><div></div>'
    f'<div class="head">{esc(ra.person_name)}<small>{esc(ra.company_name)} · {int(ra.year)}'
    '</small></div><div></div>'
    f'<div class="head">{esc(rb.person_name)}<small>{esc(rb.company_name)} · {int(rb.year)}'
    "</small></div></div>"
]
def share(a, b):
    return 0.10 * max(abs(a), abs(b))


def points(a, b):
    return 0.5


for label, col, lo, hi, unit, tol in (
        ("V of the stock (estimate)", "v_pct", "v_lo", "v_hi", "%", share),
        ("Volatility alone (estimate)", "bench_pct", "bench_lo", "bench_hi", "%", share),
        ("Gap V − volatility alone", "gap_pct", "gap_lo", "gap_hi", " pts", points)):
    sym, a_big, b_big = compare_symbol(ra[col], rb[col], tol)
    rows_html.append(
        f'<div class="row"><div class="metric">{label}</div>'
        f"{compare_cell(ra[col], ra[lo], ra[hi], unit, a_big)}{sym}"
        f"{compare_cell(rb[col], rb[lo], rb[hi], unit, b_big)}</div>")
rows_html.append(
    '<div class="row"><div class="metric">Reading of the gap</div>'
    f'<div>{esc(gap_reading(ra.gap_lo, ra.gap_hi))}</div><div></div>'
    f'<div>{esc(gap_reading(rb.gap_lo, rb.gap_hi))}</div></div>')
html_block(f'<div class="kpr-vs">{"".join(rows_html)}</div>')
st.caption("The sign \\> or < marks a difference of more than 10% between the two values "
           "(0.5 point for the gap); ≈ means they are within that. The 90% interval under "
           "each value shows how uncertain it is. V and volatility describe the stocks, not "
           "the people.")

overlap = not (pair.iloc[0].s_minus_hi < pair.iloc[1].s_minus_lo
               or pair.iloc[1].s_minus_hi < pair.iloc[0].s_minus_lo)
if has_s and overlap:
    st.caption("The S⁻ intervals overlap: the data does not separate these two persons on "
               "sensitivity to bad news.")

if any(logo_path(c) for c in pair["company_id"]):
    st.caption("Logos are trademarks of their owners, shown for identification only.")
