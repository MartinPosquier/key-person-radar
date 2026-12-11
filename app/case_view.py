"""Nvidia 2026 case page: timeline of hand-sourced events above the NVDA share price.

Reads the dict of app/data/case_study.json (version 2, written by kpr.scores.case_study).
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from ui import COLORS

ROLES = {  # role -> (label, colour); top lane first
    "crisis": ("Crisis (Huang)", "#B42318"),
    "control": ("Control (without Huang)", COLORS["teal"]),
    "competing_news": ("Competing news", COLORS["amber"]),
}
SHORT_ROLES = {"crisis": "Crisis", "control": "Control", "competing_news": "Competing news"}
ILLUSTRATION = ("A single case is an illustration, not a statistical test: one stock, a "
                "handful of dates, and news that overlap. The statistical evidence of the "
                "project is the comparison over all leaders on the Home page.")


def fmt_pct(value, digits: int = 1) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"{value:+.{digits}%}".replace("-", "−")


def is_timeline_case(case: dict | None) -> bool:
    return bool(case) and case.get("version") == 2 and bool(case.get("events"))


def events_frame(case: dict) -> pd.DataFrame:
    df = pd.DataFrame(case["events"])
    for col in ("date_et", "j0"):
        df[col] = pd.to_datetime(df[col])
    df["session"] = pd.to_datetime(df["session"])
    df["role_label"] = df["role"].map(lambda r: ROLES.get(r, (r, ""))[0])
    return df


def highlights(case: dict) -> list[tuple[str, str, str]]:
    """Cards: the absence window, the largest drop and the largest rise among the events."""
    out = []
    absence = case.get("absence")
    if absence and absence.get("car") is not None:
        out.append(("Abnormal return while Huang was away", fmt_pct(absence["car"]),
                    f"{absence['start']} to {absence['end']}, {absence['n_sessions']} sessions"))
    ev = events_frame(case).dropna(subset=["ar"]).drop_duplicates("session")
    if not ev.empty:
        for label, row in (("Largest one-day drop", ev.loc[ev["ar"].idxmin()]),
                           ("Largest one-day rise", ev.loc[ev["ar"].idxmax()])):
            out.append((label, fmt_pct(row["ar"]),
                        f"{row['session']:%d %b}: {row['event']}"))
    return out


def _hover(row) -> str:
    who = "Huang speaks" if row["speaker_is_huang"] else "not a Huang statement"
    approx = " (approximate date)" if row["date_confidence"] == "approx" else ""
    shared = (f"<br>Same reaction day as {', '.join(row['same_day_as'])}: cannot be "
              "separated" if row["same_day_as"] else "")
    return (f"<b>{row['event']}</b><br>{row['date_et']:%a %d %b} {row['time_et']} ET"
            f"{approx}, {who}<br>Reaction day {row['session']:%d %b}: abnormal return "
            f"{fmt_pct(row['ar'])} (raw {fmt_pct(row['raw'])}){shared}")


def label_positions(days: pd.Series, gap_days: int = 4) -> list[str]:
    """Text above each marker, below it when the previous one of the lane is too close."""
    out, prev, flip = [], None, False
    for day in days:
        close = prev is not None and (day - prev).days <= gap_days
        flip = (not flip) if close else False
        out.append("bottom center" if flip else "top center")
        prev = day
    return out


def timeline_figure(case: dict) -> go.Figure:
    """Top: one lane per role, a marker per event with its AR. Bottom: NVDA closing price."""
    ev = events_frame(case)
    prices = pd.DataFrame(case["prices"])
    prices["date"] = pd.to_datetime(prices["date"])
    lanes = [r for r in ROLES if r in set(ev["role"])]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.36, 0.64],
                        vertical_spacing=0.05)
    for role in lanes:
        label, colour = ROLES[role]
        sub = ev[ev["role"] == role].sort_values(["j0", "event_id"])
        x = sub["session"].fillna(sub["j0"])
        approx = sub["date_confidence"].eq("approx")
        fig.add_scatter(
            x=x, y=[label] * len(sub), mode="markers+text", name=label,
            text=[("≈ " if a else "") + fmt_pct(v) for v, a in zip(sub["ar"], approx,
                                                                         strict=True)],
            textposition=label_positions(x), textfont={"color": colour, "size": 12},
            marker={"size": 13, "color": colour,
                    "symbol": ["circle-open" if a else "circle" for a in approx],
                    "line": {"width": 2, "color": colour}},
            hovertext=[_hover(r) for _, r in sub.iterrows()], hoverinfo="text",
            row=1, col=1)
    fig.add_scatter(x=prices["date"], y=prices["close_adj"], mode="lines+markers",
                    name=f"{case['company_id']} close (adjusted, USD)",
                    line={"color": COLORS["text"], "width": 2}, marker={"size": 4},
                    hovertemplate="%{x|%a %d %b}: %{y:.2f} USD<extra></extra>", row=2, col=1)
    # Shapes after the traces: row="all" skips subplots that are still empty.
    absence = case.get("absence")
    if absence:
        fig.add_vrect(x0=absence["start"], x1=absence["end"], fillcolor=COLORS["muted"],
                      opacity=0.18, line_width=0, layer="below", row="all", col=1)
        fig.add_annotation(x=absence["start"], y=1.0, xref="x2", yref="y2 domain",
                           text="Huang away", showarrow=False, xanchor="left",
                           yanchor="top", font={"color": COLORS["muted"], "size": 11})
    for day in ev["session"].dropna().unique():
        fig.add_vline(x=day, line_dash="dot", line_width=1, line_color=COLORS["muted"],
                      opacity=0.5, row="all", col=1)
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(
        [ROLES[r][0] for r in lanes])), range=[-0.7, len(lanes) - 0.3], showgrid=False,
        row=1, col=1)
    fig.update_yaxes(title_text="USD", row=2, col=1)
    fig.update_xaxes(range=[pd.Timestamp(case["period"][0]),
                            prices["date"].max() + pd.Timedelta(days=2)],
                     rangebreaks=[{"bounds": ["sat", "mon"]}])
    fig.update_layout(height=600, margin={"l": 10, "r": 10, "t": 20, "b": 10},
                      legend={"orientation": "h", "y": -0.08}, hovermode="closest")
    return fig


def events_table(case: dict) -> pd.DataFrame:
    """One row per event for st.dataframe (returns in %)."""
    ev = events_frame(case)
    return pd.DataFrame({
        "Reaction day": ev["session"].fillna(ev["j0"]).dt.date,
        "Role": ev["role"].map(SHORT_ROLES).fillna(ev["role"]),
        "Event": ev["event"] + ev["date_confidence"].map({"approx": " (approx. date)"})
        .fillna(""),
        "Abnormal return (%)": 100 * ev["ar"].astype(float),
        "Raw return (%)": 100 * ev["raw"].astype(float),
        "Huang speaks": ev["speaker_is_huang"],
        "Source": ev["source_url"].replace("", None),
    })
