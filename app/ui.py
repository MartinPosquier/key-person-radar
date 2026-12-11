"""Look and feel of the app (white editorial theme, redesign of 2026-12-09), plus the
person carousel logic.

Owner: ml session. Only presentation lives here: every number comes from app/data/ through
common.py, and no text attributes a share of value to a person or ranks people (user choice of
2026-12-02, decisions/ml/2026-12-02-v-and-volatility-benchmark.md).
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd
from names import sort_by_surname

COLORS = {
    # White, editorial look (brief of 2026-12-09: white background, faces and logos, inspired by
    # fashion and cosmetics sites). Keys kept from the dark theme so other modules still work:
    # "teal" is now the main accent (oxblood) and "amber" the caution / benchmark colour.
    "bg": "#F5EFEE", "surface": "#FFFFFF", "surface2": "#FFFFFF", "border": "#E6DEDD",
    "text": "#1A1718", "muted": "#6F6869", "teal": "#7A1F2B", "teal_dark": "#F4E6E4",
    "amber": "#8A5A12", "amber_soft": "#F6EEDF", "slate": "#5E6B78",
}

PEOPLE_DIR = Path(__file__).resolve().parent / "assets" / "people"
LOGO_DIR = Path(__file__).resolve().parent / "assets" / "logos"
_IMAGE_TYPES = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".webp": "webp"}

FONT_URL = ("https://fonts.googleapis.com/css2?family=Bodoni+Moda:opsz,wght@6..96,400;"
            "6..96,500;6..96,600&family=Jost:wght@300;400;500;600&display=swap")

CSS = """
<style>
@import url('{font_url}');
:root {{ --bg:{bg}; --surface:{surface}; --surface2:{surface2}; --border:{border};
  --text:{text}; --muted:{muted}; --teal:{teal}; --teal-dark:{teal_dark}; --amber:{amber};
  --serif:'Bodoni Moda', Georgia, serif; --sans:'Jost', 'Helvetica Neue', sans-serif; }}
.stApp, [data-testid="stAppViewContainer"] {{ color: var(--text); font-family: var(--sans);
  background: radial-gradient(1100px 520px at 88% -140px, #E9CFCB 0%, rgba(233,207,203,0) 70%),
              radial-gradient(900px 480px at -10% 30%, #EFE4E2 0%, rgba(239,228,226,0) 70%),
              var(--bg) fixed; }}
[data-testid="stHeader"] {{ background: rgba(245,239,238,.85); backdrop-filter: blur(8px); }}
[data-testid="stSidebar"] {{ background: var(--surface); border-right: 1px solid var(--border); }}
[data-testid="stSidebarNav"] a span {{ color: var(--muted); font-family: var(--sans); }}
[data-testid="stSidebarNav"] a[aria-current="page"] {{ background: var(--teal-dark); }}
[data-testid="stSidebarNav"] a[aria-current="page"] span {{ color: var(--teal);
  font-weight:500; }}
p, li, label, .stMarkdown {{ color: var(--text); font-family: var(--sans); }}
h1, h2, h3, h4 {{ color: var(--text); font-family: var(--serif) !important;
  font-weight:500 !important; letter-spacing:-.01em; }}
h1 {{ font-size:3.1rem !important; line-height:1.08 !important; max-width:22ch;
  padding-top:.6rem !important; }}
h2, h3 {{ border-top:1px solid var(--border); padding-top:1.1rem !important;
  margin-top:1.6rem !important; }}
[data-testid="stCaptionContainer"], .kpr-muted {{ color: var(--muted) !important; }}
[data-testid="stCaptionContainer"] p {{ font-size:.95rem; max-width:70ch; }}
.kpr-pill {{ display:inline-block; padding:3px 12px; border-radius:999px; font-size:.78rem;
  font-weight:500; border:1px solid; font-family: var(--sans); }}
.kpr-pill.amber {{ color: var(--amber); border-color:{amber_soft}; background:{amber_soft}; }}
.kpr-pill.teal {{ color: var(--teal); border-color: var(--teal-dark);
  background: var(--teal-dark); }}
.kpr-card {{ background: var(--surface2); border:1px solid var(--border); border-radius:6px;
  padding:20px 22px; height:100%; box-shadow: 0 1px 2px rgba(26,23,24,.04),
  0 10px 28px rgba(26,23,24,.05); }}
.kpr-card .label {{ color: var(--muted); font-size:.85rem; }}
.kpr-card .value {{ font-family: var(--serif); font-size:2.1rem; font-weight:500;
  margin:4px 0 2px; color: var(--text); }}
.kpr-card .sub {{ color: var(--muted); font-size:.85rem; }}
.kpr-card.teal .value {{ color: var(--teal); }}
.kpr-card.amber .value {{ color: var(--amber); }}
.kpr-card .tag {{ font-family: var(--serif); font-size:1.25rem; color: var(--teal);
  margin-bottom:6px; }}
.kpr-avatar {{ display:flex; align-items:center; justify-content:center; border-radius:50%;
  background: var(--teal-dark); color: var(--teal); font-family: var(--serif);
  font-weight:500; margin:0 auto; overflow:hidden; }}
.kpr-avatar img, .kpr-portrait img, .kpr-avatar svg, .kpr-portrait svg {{ width:100%;
  height:100%; object-fit:cover; display:block; }}
/* real photos: the blurred, faded edges are baked into the files (no filter at runtime) */
.kpr-portrait img, .kpr-avatar img {{ object-position: 50% 30%; }}
.kpr-co-logo {{ background:#fff; border:1px solid var(--border); border-radius:10px;
  padding:14px 16px; display:flex; align-items:center; justify-content:center;
  box-shadow: 0 1px 2px rgba(26,23,24,.04), 0 10px 28px rgba(26,23,24,.06);
  animation: kpr-pop .6s cubic-bezier(.2,.7,.2,1) .2s both; }}
.kpr-co-logo img {{ max-width:100%; max-height:84px; object-fit:contain; display:block; }}
.kpr-logo {{ height:18px; width:auto; vertical-align:-3px; margin-right:6px; }}
.kpr-carousel {{ display:flex; justify-content:center; align-items:flex-end; gap:22px;
  padding:26px 0 14px; }}
.kpr-person {{ flex:0 1 220px; min-width:0; text-align:left; opacity:.8;
  overflow-wrap:anywhere; box-sizing:border-box; transition:opacity .3s; }}
.kpr-person.front {{ flex:0 1 290px; opacity:1; }}
.kpr-portrait {{ aspect-ratio:3/4; width:100%; background: var(--teal-dark); overflow:hidden;
  display:flex; align-items:center; justify-content:center; color: var(--teal);
  font-family: var(--serif); font-size:3.4rem; border-radius:2px; }}
.kpr-person.front .kpr-portrait {{ font-size:4.4rem; outline:1px solid var(--text);
  outline-offset:6px; }}
.kpr-person .co {{ color: var(--muted); font-size:.8rem; margin-top:16px; }}
.kpr-person .name {{ font-family: var(--serif); font-size:1.25rem; margin-top:2px;
  color: var(--text); }}
.kpr-person.front .name {{ font-size:1.6rem; }}
.kpr-person .role {{ color: var(--muted); font-size:.85rem; margin-top:2px; }}
.kpr-person .bench {{ color: var(--muted); font-size:.8rem; margin-top:6px; }}
.kpr-person.front .kpr-pill {{ white-space:normal; margin-top:10px; }}
@media (max-width: 760px) {{ .kpr-person.left, .kpr-person.right {{ display:none; }}
  .kpr-person.front {{ flex-basis:min(320px, 100%); }} }}
.kpr-dots {{ text-align:center; color: var(--muted); letter-spacing:4px; font-size:.6rem; }}
.kpr-dots .on {{ color: var(--teal); }}
.kpr-step {{ text-align:center; }}
.kpr-arrow {{ display:flex; align-items:center; justify-content:center; height:100%;
  color: var(--teal); font-size:1.6rem; }}
.kpr-warn {{ border:1px solid {amber_soft}; background:{amber_soft}; border-radius:4px;
  padding:18px 24px; }}
.kpr-warn h4 {{ color: var(--amber); margin-top:0; border:none; }}
[data-testid="stAlert"], [data-testid="stAlertContainer"] {{
  background: #fff !important; border:1px solid var(--border); border-left:3px solid var(--teal);
  border-radius:6px; }}
[data-testid="stAlert"] p, [data-testid="stAlertContainer"] p {{ color: var(--text) !important; }}
[data-baseweb="select"] > div {{ background:#fff; border-color: var(--border);
  border-radius:2px; color: var(--text); }}
[data-baseweb="select"] span, [data-baseweb="select"] div {{ color: var(--text); }}
[data-testid="stGraphVizChart"] {{ background: transparent; }}
.stButton button {{ border-radius:2px; background:#fff; color: var(--text);
  border:1px solid var(--text); white-space:nowrap; font-family: var(--sans); }}
.stButton button p {{ color: var(--text); font-weight:500; }}
.stButton button:hover {{ background: var(--text); border-color: var(--text); }}
.stButton button:hover p {{ color:#fff; }}
.stButton button:focus-visible {{ outline:2px solid var(--teal); outline-offset:2px; }}

[data-testid="stTabs"] button[aria-selected="true"] p {{ color: var(--teal); }}
.kpr-grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap:0; margin-top:8px; border-top:1px solid var(--border);
  border-bottom:1px solid var(--border); }}
.kpr-grid .kpr-card {{ border:none; border-right:1px solid var(--border);
  border-radius:0; height:auto;
  background:transparent; }}
.kpr-grid .kpr-card:last-child {{ border-right:none; }}
/* ---- menu on the left, folded by default, opened by the "Menu" button ---- */
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stToolbar"] {{ opacity:.55; }}
[data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] {{
  background: var(--text); border-radius:999px; padding:2px 14px 2px 8px;
  display:flex; align-items:center; transition: transform .22s ease, background .2s ease; }}
[data-testid="stSidebarCollapsedControl"] button, [data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"] svg, [data-testid="stExpandSidebarButton"] svg {{
  color:#fff !important; fill:#fff; }}
[data-testid="stSidebarCollapsedControl"]::after, [data-testid="stExpandSidebarButton"]::after {{
  content:"Menu"; color:#fff; font-family: var(--sans); font-size:.85rem; font-weight:500;
  margin-left:4px; }}
[data-testid="stSidebarCollapsedControl"]:hover, [data-testid="stExpandSidebarButton"]:hover {{
  background: var(--teal); transform: translateY(-2px); }}
[data-testid="stSidebar"] {{ box-shadow: 12px 0 40px rgba(26,23,24,.08); }}
[data-testid="stSidebarNav"] a {{ border-radius:6px; }}
/* ---- site name, centred at the top of every page ---- */
.kpr-brand {{ font-family: var(--serif); font-size:1.5rem; color: var(--text);
  display:flex; align-items:center; justify-content:center; gap:10px; margin:-2.2rem 0 18px;
  padding-bottom:14px; border-bottom:1px solid var(--border); letter-spacing:.01em; }}
.kpr-brand .dot {{ width:10px; height:10px; border-radius:50%; background: var(--teal);
  animation: kpr-pulse 2.8s ease-out infinite; }}
@keyframes kpr-pulse {{ 0% {{ box-shadow: 0 0 0 0 rgba(122,31,43,.45); }}
  70% {{ box-shadow: 0 0 0 10px rgba(122,31,43,0); }}
  100% {{ box-shadow: 0 0 0 0 rgba(122,31,43,0); }} }}
/* ---- hover definitions ---- */
.kpr-term {{ border-bottom:1px dotted currentColor; cursor:help; position:relative;
  outline:none; }}
.kpr-term::after {{ content: attr(data-tip); position:absolute; left:0; top:calc(100% + 10px);
  width:min(280px, 70vw); background: var(--text); color:#F3EEEE; padding:10px 12px;
  border-radius:6px; font: 400 .8rem/1.45 var(--sans); letter-spacing:0; text-transform:none;
  white-space:normal; box-shadow: 0 12px 30px rgba(26,23,24,.25); z-index:50; opacity:0;
  transform: translateY(-4px); pointer-events:none; transition: opacity .18s, transform .18s; }}
.kpr-term:hover::after, .kpr-term:focus::after {{ opacity:1; transform:none; }}
.kpr-term:hover, .kpr-term:focus {{ color: var(--teal); }}
/* ---- hero search ---- */
.st-key-home_search [data-baseweb="select"] > div {{ min-height:58px; border-radius:999px;
  padding-left:14px; font-size:1.05rem; background:#fff; border:1px solid var(--border);
  box-shadow: 0 1px 2px rgba(26,23,24,.04), 0 14px 34px rgba(122,31,43,.08); }}
.st-key-home_search label p {{ font-family: var(--serif); font-size:1.15rem;
  text-align:center; width:100%; }}
.st-key-home_search label {{ justify-content:center; width:100%; }}
/* ---- three-step guide ---- */
.kpr-steps {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap:14px; margin:18px 0 6px; }}
.kpr-steps .kpr-card {{ display:flex; gap:14px; align-items:flex-start; height:auto; }}
.kpr-steps .num {{ font-family: var(--serif); font-size:2rem; line-height:1; color: var(--teal);
  min-width:28px; }}
.kpr-steps b {{ font-weight:500; display:block; margin-bottom:2px; }}
.kpr-steps span {{ color: var(--muted); font-size:.88rem; }}
/* ---- person hero ---- */
.kpr-hero-portrait .kpr-portrait {{ border-radius:6px; font-size:5rem;
  box-shadow: 0 20px 50px rgba(26,23,24,.18); animation: kpr-reveal .7s cubic-bezier(.2,.7,.2,1)
  both; }}
.kpr-hero-meta {{ color: var(--muted); font-size:.95rem; margin:2px 0 12px; }}
.kpr-hero-cards {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
  gap:14px; margin-top:12px; }}
.kpr-hero-cards .kpr-card {{ height:auto; }}
/* ---- footer ---- */
.kpr-footer {{ margin-top:56px; padding:28px 0 12px; border-top:1px solid var(--border);
  display:grid; grid-template-columns: 1.4fr 1fr 1fr; gap:24px; color: var(--muted);
  font-size:.85rem; }}
.kpr-footer .brand {{ font-family: var(--serif); font-size:1.3rem; color: var(--text); }}
.kpr-footer b {{ color: var(--text); font-weight:500; display:block; margin-bottom:4px; }}
@media (max-width: 760px) {{ .kpr-footer {{ grid-template-columns:1fr; }} }}
/* ---- ticker of companies under the hero ---- */
.kpr-marquee {{ overflow:hidden; background: var(--text); margin:18px 0 6px;
  border-radius:2px; mask-image: linear-gradient(90deg, transparent, #000 6%, #000 94%,
  transparent); }}
.kpr-marquee .track {{ display:flex; width:max-content;
  animation: kpr-scroll 60s linear infinite; }}
.kpr-marquee:hover .track {{ animation-play-state: paused; }}
.kpr-marquee span {{ color:#fff; font-family: var(--serif); font-size:1.05rem; white-space:nowrap;
  padding:11px 26px; }}
.kpr-marquee span::after {{ content:"✦"; color:#C99AA1; font-size:.7rem; margin-left:52px;
  vertical-align:2px; }}
@keyframes kpr-scroll {{ from {{ transform: translateX(0); }}
  to {{ transform: translateX(-50%); }} }}
/* ---- inverted block, chart frames ---- */
.kpr-card.ink {{ background: linear-gradient(135deg, #EBD8D4 0%, #E3CAC5 100%);
  border:none; border-left:4px solid var(--teal); padding:28px 32px; }}
.kpr-card.ink p {{ color: var(--text); font-size:1.05rem; max-width:80ch; }}
.kpr-card.ink .kpr-muted {{ color:#5C5354 !important; font-size:.95rem; }}
.kpr-card.ink .tag {{ color: var(--teal); font-size:1.5rem; }}
.kpr-grid {{ background:#fff; border:1px solid var(--border); border-radius:6px;
  box-shadow: 0 1px 2px rgba(26,23,24,.04), 0 10px 28px rgba(26,23,24,.05); }}
.kpr-grid .kpr-card {{ box-shadow:none; }}
[data-testid="stPlotlyChart"], [data-testid="stGraphVizChart"], [data-testid="stDataFrame"],
[data-testid="stMetric"], [data-testid="stExpander"] details {{ background:#fff;
  border:1px solid var(--border); border-radius:6px; padding:12px 14px;
  box-shadow: 0 1px 2px rgba(26,23,24,.04), 0 10px 28px rgba(26,23,24,.05); }}
[data-testid="stMetric"] {{ padding:18px 20px; }}
[data-testid="stMetricLabel"] p {{ color: var(--muted); font-size:.85rem; }}
[data-testid="stMetricValue"] {{ font-family: var(--serif); font-size:1.7rem !important; }}
/* captions under a chart: centred under it */
[data-testid="stElementContainer"]:has([data-testid="stPlotlyChart"])
  + [data-testid="stElementContainer"] [data-testid="stCaptionContainer"],
.element-container:has([data-testid="stPlotlyChart"])
  + .element-container [data-testid="stCaptionContainer"] {{ text-align:center; }}
[data-testid="stElementContainer"]:has([data-testid="stPlotlyChart"])
  + [data-testid="stElementContainer"] [data-testid="stCaptionContainer"] p {{ margin:6px auto 0;
  max-width:120ch; font-size:1rem; line-height:1.65; color: var(--muted); }}
.kpr-leaders {{ display:grid; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr));
  gap:14px; margin:6px 0 4px; }}
.kpr-leader {{ display:flex; gap:16px; align-items:center; height:auto; }}
.kpr-leader .name {{ font-family: var(--serif); font-size:1.2rem; }}
.kpr-leader .role {{ color: var(--muted); font-size:.85rem; }}
.kpr-leader .line {{ font-size:.85rem; margin-top:6px; }}
/* ---- motion: one entrance on page load, feedback on user actions ---- */
@keyframes kpr-rise {{ from {{ opacity:0; transform: translateY(14px); }}
  to {{ opacity:1; transform:none; }} }}
@keyframes kpr-reveal {{ from {{ opacity:0; transform: scale(1.04); filter: blur(4px); }}
  to {{ opacity:1; transform:none; filter:none; }} }}
h1 {{ animation: kpr-rise .7s cubic-bezier(.2,.7,.2,1) both; }}
[data-testid="stCaptionContainer"] {{ animation: kpr-rise .7s .12s cubic-bezier(.2,.7,.2,1) both; }}
.kpr-marquee {{ animation: kpr-rise .7s .2s cubic-bezier(.2,.7,.2,1) both; }}
.kpr-carousel {{ animation: kpr-rise .8s .28s cubic-bezier(.2,.7,.2,1) both; }}
.kpr-grid .kpr-card {{ animation: kpr-rise .6s cubic-bezier(.2,.7,.2,1) both; }}
.kpr-grid .kpr-card:nth-child(2) {{ animation-delay:.36s; }}
.kpr-grid .kpr-card:nth-child(3) {{ animation-delay:.44s; }}
.kpr-grid .kpr-card:nth-child(4) {{ animation-delay:.52s; }}
.kpr-grid .kpr-card:first-child {{ animation-delay:.28s; }}
.kpr-person.front .kpr-portrait {{ animation: kpr-reveal .55s cubic-bezier(.2,.7,.2,1) both; }}
.kpr-portrait img {{ transition: transform .6s cubic-bezier(.2,.7,.2,1); }}
.kpr-person:hover .kpr-portrait img {{ transform: scale(1.05); }}
.kpr-person:hover {{ opacity:1; }}
/* everything clickable lifts a little under the cursor */
.stButton button, [data-testid="stPopover"] button, [data-testid="stLinkButton"] a,
[data-baseweb="select"] > div, [data-testid="stExpander"] summary,
[data-testid="stTabs"] button, [data-testid="stSidebarNav"] a,
[data-testid="stPageLink"] a, [data-testid="stButtonGroup"] button,
[data-baseweb="radio"], [data-baseweb="checkbox"] {{
  transition: transform .22s cubic-bezier(.2,.7,.2,1), box-shadow .22s ease,
  background .2s ease, border-color .2s ease; }}
.stButton button:hover, [data-testid="stPopover"] button:hover,
[data-testid="stLinkButton"] a:hover, [data-testid="stButtonGroup"] button:hover {{
  transform: translateY(-2px); box-shadow: 0 8px 18px rgba(26,23,24,.14); }}
.stButton button:active, [data-testid="stButtonGroup"] button:active {{
  transform: translateY(0) scale(.98); box-shadow:none; }}
[data-baseweb="select"] > div:hover {{ border-color: var(--teal) !important;
  transform: translateY(-1px); box-shadow: 0 6px 14px rgba(122,31,43,.08); }}
[data-testid="stExpander"] summary:hover {{ transform: translateX(3px); }}
[data-testid="stExpander"] summary:hover p {{ color: var(--teal); }}
[data-testid="stTabs"] button:hover {{ transform: translateY(-2px); }}
[data-testid="stSidebarNav"] a:hover, [data-testid="stPageLink"] a:hover {{
  transform: translateX(4px); background: var(--teal-dark); }}
[data-baseweb="radio"]:hover, [data-baseweb="checkbox"]:hover {{ transform: translateX(2px); }}
.stMarkdown a {{ color: var(--teal); text-decoration:none; background-image:
  linear-gradient(currentColor, currentColor); background-size:0 1px;
  background-position:0 100%; background-repeat:no-repeat; transition: background-size .3s ease; }}
.stMarkdown a:hover {{ background-size:100% 1px; }}
/* page entrance and charts that draw themselves */
@keyframes kpr-fade {{ from {{ opacity:0; }} to {{ opacity:1; }} }}
@keyframes kpr-draw {{ from {{ clip-path: inset(0 100% 0 0); }}
  to {{ clip-path: inset(0 0 0 0); }} }}
@keyframes kpr-enter {{ from {{ opacity:0; transform: translateY(18px); filter: blur(3px); }}
  to {{ opacity:1; transform:none; filter:none; }} }}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > * {{
  animation: kpr-enter .9s cubic-bezier(.2,.7,.2,1) both; }}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]>:nth-child(2){{
  animation-delay:0.07s; }}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]>:nth-child(3){{
  animation-delay:0.14s; }}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]>:nth-child(4){{
  animation-delay:0.21s; }}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]>:nth-child(5){{
  animation-delay:0.28s; }}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]>:nth-child(6){{
  animation-delay:0.35s; }}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]>:nth-child(7){{
  animation-delay:0.42s; }}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]>:nth-child(8){{
  animation-delay:0.49s; }}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]>:nth-child(9){{
  animation-delay:0.56s; }}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]>:nth-child(10){{
  animation-delay:0.63s; }}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]>:nth-child(11){{
  animation-delay:0.70s; }}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]>:nth-child(12){{
  animation-delay:0.77s; }}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]>:nth-child(13){{
  animation-delay:0.84s; }}
[data-testid="stMainBlockContainer"]>[data-testid="stVerticalBlock"]>:nth-child(14){{
  animation-delay:0.91s; }}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > *:nth-child(n+15) {{
  animation-delay:.95s; }}
[data-testid="stPlotlyChart"] .scatterlayer, [data-testid="stPlotlyChart"] .barlayer {{
  animation: kpr-draw 1.1s cubic-bezier(.3,.7,.2,1) .15s both; }}
/* ---- no grey flash while the page updates ---- */
[data-stale="true"] {{ opacity:1 !important; transition: opacity .25s ease; }}
/* ---- no fullscreen trap, no swipe-back while scrolling a wide table ---- */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"],
[data-testid="stDataFrame"], [data-testid="stDataFrame"] * {{ overscroll-behavior-x: none; }}
[data-testid="stElementToolbar"], .modebar-container {{ display:none !important; }}
/* ---- right / wrong banner ---- */
@keyframes kpr-pop {{ 0% {{ opacity:0; transform: translateY(8px) scale(.98); }}
  100% {{ opacity:1; transform:none; }} }}
.kpr-result {{ display:flex; align-items:center; gap:16px; padding:16px 20px; border-radius:8px;
  margin:14px 0; animation: kpr-pop .45s cubic-bezier(.2,.7,.2,1) both; }}
.kpr-result .mark {{ width:38px; height:38px; flex:none; border-radius:50%; display:flex;
  align-items:center; justify-content:center; color:#fff; font-size:1.2rem; }}
.kpr-result.ok {{ background:#E7F1EA; border:1px solid #BFD9C7; }}
.kpr-result.ok .mark {{ background:#2F6B4F; }}
.kpr-result.no {{ background:#F8E4E1; border:1px solid #E7BDB7; }}
.kpr-result.no .mark {{ background:#B42318; }}
.kpr-result p {{ margin:0; }}
/* ---- side-by-side comparison ---- */
.kpr-vs {{ background:#fff; border:1px solid var(--border); border-radius:6px; overflow:hidden;
  box-shadow: 0 1px 2px rgba(26,23,24,.04), 0 10px 28px rgba(26,23,24,.05); margin-top:14px; }}
.kpr-vs .row {{ display:grid; grid-template-columns: 1fr 1.1fr 90px 1.1fr; align-items:center;
  border-top:1px solid var(--border); padding:14px 22px; }}
.kpr-vs .row:first-child {{ border-top:none; background: var(--surface); }}
.kpr-vs .metric {{ color: var(--muted); font-size:.9rem; }}
.kpr-vs .val {{ font-family: var(--serif); font-size:1.5rem; }}
.kpr-vs .val small {{ display:block; font-family: var(--sans); font-size:.8rem;
  color: var(--muted); }}
.kpr-vs .val.big {{ color:#5E1420; font-weight:600; }}
.kpr-vs .sym {{ text-align:center; font-family: var(--serif); font-size:2.2rem;
  font-weight:600; color:#5E1420; }}
.kpr-vs .sym.eq {{ color: var(--muted); font-size:1.4rem; }}
.kpr-vs .head {{ font-family: var(--serif); font-size:1.15rem; }}
.kpr-vs .head small {{ display:block; font-family: var(--sans); font-size:.8rem;
  color: var(--muted); }}
@media (max-width: 760px) {{ .kpr-vs .row {{ grid-template-columns: 1fr 1fr 40px 1fr; }} }}
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ animation:none !important; transition:none !important; }} }}
</style>
""".format(font_url=FONT_URL, **COLORS)

PLOTLY_LAYOUT = {
    "template": "plotly_white", "paper_bgcolor": "rgba(0,0,0,0)", "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {"family": "Jost, Helvetica Neue, sans-serif", "color": COLORS["text"]},
    "colorway": [COLORS["teal"], COLORS["slate"], COLORS["amber"], "#B8868C", "#9AA5B1",
                 "#3F3A3B"],
    "hoverlabel": {"bgcolor": "#FFFFFF", "bordercolor": COLORS["border"],
                   "font": {"family": "Jost, Helvetica Neue, sans-serif", "size": 13,
                            "color": COLORS["text"]}, "align": "left"},
    "xaxis": {"gridcolor": "#EFEAE9", "zerolinecolor": COLORS["border"]},
    "yaxis": {"gridcolor": "#EFEAE9", "zerolinecolor": COLORS["border"]},
}


def esc(text) -> str:
    return html.escape(str(text))


def apply_theme() -> None:
    """White theme: CSS for the page, a matching default template for Plotly."""
    import plotly.graph_objects as go
    import plotly.io as pio
    import streamlit as st

    if "kpr" not in pio.templates:
        template = go.layout.Template(pio.templates["plotly_white"])
        template.layout.update(**{k: v for k, v in PLOTLY_LAYOUT.items() if k != "template"})
        pio.templates["kpr"] = template
    pio.templates.default = "kpr"
    st.markdown(CSS, unsafe_allow_html=True)


def marquee_html(names) -> str:
    """Black ticker of company names (doubled so the loop is seamless; pauses on hover)."""
    items = "".join(f"<span>{esc(n)}</span>" for n in names)
    return (f'<div class="kpr-marquee" aria-hidden="true"><div class="track">{items}{items}'
            "</div></div>")


def brand_html() -> str:
    """Name of the site, centred at the top of every page."""
    return '<div class="kpr-brand"><span class="dot"></span>Key-Person Radar</div>'


FULL_CSS = """<style>
.st-key-{key}_area {{ position:fixed; inset:0; z-index:100000; background:#F5EFEE;
  padding:76px 28px 24px; overflow:auto; animation: kpr-fade .35s ease both; }}
.st-key-{key}_exit {{ position:fixed; top:18px; right:28px; z-index:100001;
  width:auto !important; }}
</style>"""


def fullscreen_toggle(key: str) -> bool:
    """A "Full screen" button above a table; when on, the container keyed `{key}_area` fills
    the screen (full width, scroll up and down only) and an exit button stays top right."""
    import streamlit as st

    on = bool(st.session_state.get(key))

    def flip() -> None:
        st.session_state[key] = not on

    if on:
        html_block(FULL_CSS.format(key=key))
        with st.container(key=f"{key}_exit"):
            st.button("Exit full screen  ✕", key=f"{key}_btn_exit", on_click=flip)
    else:
        with st.container(horizontal=True, horizontal_alignment="right"):
            st.button("⤢  Full screen", key=f"{key}_btn", on_click=flip)
    return on


def steps_html(steps: list[tuple[str, str]]) -> str:
    """Numbered how-to cards (the steps are a real sequence)."""
    cards = "".join(f'<div class="kpr-card"><div class="num">{i}</div><div><b>{esc(t)}</b>'
                    f"<span>{esc(d)}</span></div></div>"
                    for i, (t, d) in enumerate(steps, start=1))
    return f'<div class="kpr-steps">{cards}</div>'


def footer_html() -> str:
    return (
        '<div class="kpr-footer"><div><div class="brand">Key-Person Radar</div>'
        "<p>How much of a company is one person? A research project on public attention "
        "and stock prices. Not investment advice.</p></div>"
        "<div><b>Project</b>ESILV, Machine Learning (MESIIN470226), 2026<br>"
        "Martin Posquier, Alexandre Omiel, Nhu Dao</div>"
        "<div><b>Data</b>Wikipedia page views (Wikimedia), daily prices (Yahoo Finance), "
        "Fama-French factors (Kenneth French data library), press coverage (GDELT)</div></div>"
    )


def html_block(markup: str) -> None:
    import streamlit as st

    st.markdown(markup, unsafe_allow_html=True)


def pill(text: str, kind: str = "amber") -> str:
    return f'<span class="kpr-pill {kind}">{esc(text)}</span>'


def card(label: str, value: str, sub: str = "", kind: str = "") -> str:
    return (f'<div class="kpr-card {kind}"><div class="label">{_label_html(label)}</div>'
            f'<div class="value">{esc(value)}</div><div class="sub">{esc(sub)}</div></div>')


def card_grid(items: list[tuple[str, str, str]]) -> str:
    """Metric cards in a grid that wraps onto two rows when the page is narrow."""
    return '<div class="kpr-grid">' + "".join(card(*it) for it in items) + "</div>"


def initials(name: str) -> str:
    """Two capital initials from a display name ("Jensen Huang" -> "JH")."""
    parts = [p for p in str(name).replace("-", " ").split() if p[:1].isalpha()]
    if not parts:
        return "?"
    letters = parts[0][0] + (parts[-1][0] if len(parts) > 1 else "")
    return letters.upper()


# ---- generative portraits (no photo needed) ------------------------------------------------

_PALETTES = (  # (background top, background bottom, shape 1, shape 2, letters)
    ("#7A1F2B", "#3E0F16", "#C99AA1", "#F4E6E4", "#FFFFFF"),
    ("#F4E6E4", "#E2C3BF", "#7A1F2B", "#1A1718", "#1A1718"),
    ("#1A1718", "#3A3133", "#C99AA1", "#7A1F2B", "#FFFFFF"),
    ("#E9E1D8", "#CFC0AE", "#5E6B78", "#7A1F2B", "#1A1718"),
    ("#5E6B78", "#323B45", "#E9E1D8", "#C99AA1", "#FFFFFF"),
    ("#EFE4E2", "#D9C3B0", "#8A5A12", "#1A1718", "#1A1718"),
)


def _seed(key: str) -> list[int]:
    return list(hashlib.sha256(str(key).encode()).digest())


def portrait_svg(name: str, key: str | None = None, width: int = 300, height: int = 400) -> str:
    """A unique abstract portrait drawn from a hash of the person: two soft shapes and the
    initials, in the site palette. Same person, same picture, every time."""
    b = _seed(key or name)
    top, bottom, c1, c2, ink = _PALETTES[b[0] % len(_PALETTES)]
    uid = "g" + hashlib.md5(str(key or name).encode()).hexdigest()[:8]
    cx1, cy1, r1 = 40 + b[1] % 220, 60 + b[2] % 200, 90 + b[3] % 90
    cx2, cy2, r2 = 40 + b[4] % 220, 200 + b[5] % 180, 60 + b[6] % 80
    angle = b[7] % 180
    arc_r = 120 + b[8] % 60
    return (
        f'<svg viewBox="0 0 {width} {height}" preserveAspectRatio="xMidYMid slice" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{esc(name)}">'
        f'<defs><linearGradient id="{uid}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0" stop-color="{top}"/><stop offset="1" stop-color="{bottom}"/>'
        f"</linearGradient></defs>"
        f'<rect width="{width}" height="{height}" fill="url(#{uid})"/>'
        f'<circle cx="{cx1}" cy="{cy1}" r="{r1}" fill="{c1}" opacity=".55"/>'
        f'<circle cx="{cx2}" cy="{cy2}" r="{r2}" fill="{c2}" opacity=".35"/>'
        f'<g transform="rotate({angle} {width / 2} {height / 2})"><circle cx="{width / 2}" '
        f'cy="{height / 2}" r="{arc_r}" fill="none" stroke="{c1}" stroke-width="1.2" '
        f'stroke-dasharray="{arc_r * 2.2:.0f} 999" opacity=".9"/></g>'
        f'<text x="50%" y="56%" text-anchor="middle" dominant-baseline="middle" '
        f'font-family="Bodoni Moda, Didot, Georgia, serif" font-size="{width // 4}" '
        f'fill="{ink}">{esc(initials(name))}</text></svg>'
    )


def face_html(name: str, person_id: str | None = None) -> str:
    """Photo when the team has added one, generative portrait otherwise."""
    uri = image_uri("people", str(person_id)) if person_id else None
    if uri:
        return f'<img src="{uri}" alt="{esc(name)}">'
    return portrait_svg(name, person_id or name)


# ---- glossary: short definitions shown when hovering a term ----------------------------------

GLOSSARY = {
    "V": "How much the stock would move on an extreme attention shock, in % of market value. "
         "An estimate for the stock, not the worth of a person.",
    "Volatility alone": "The same estimate built from the stock's usual volatility only. "
                        "If V is close to it, the person adds nothing measurable.",
    "Benchmark": "The same estimate built from the stock's usual volatility only. If V is "
                 "close to it, the person adds nothing measurable.",
    "Gap": "V minus the volatility-only benchmark. An interval that contains zero means no "
           "measurable difference.",
    "Attention shocks": "Days when a leader's Wikipedia page gets far more views than usual "
                        "(more than 3 standard deviations above the previous 60 days).",
    "Abnormal return": "How much the stock moved beyond what the market's move predicts "
                       "for it. 0% means it did exactly what the market did.",
    "S⁻": "Sensitivity to bad news, 0 to 10. Needs the press tone in the training years.",
    "S⁺": "Sensitivity to good news, 0 to 10. Needs the press tone in the training years.",
}


def term(word: str, tip: str | None = None) -> str:
    """A word with a dotted underline that shows its definition on hover or keyboard focus."""
    tip = tip or GLOSSARY.get(word, "")
    if not tip:
        return esc(word)
    return f'<span class="kpr-term" tabindex="0" data-tip="{esc(tip)}">{esc(word)}</span>'


def _label_html(label: str) -> str:
    """Escaped card label, its leading glossary term (if any) made hoverable."""
    for key in sorted(GLOSSARY, key=len, reverse=True):
        if re.match(rf"{re.escape(key)}(?![\w])", label):
            return term(label[:len(key)]) + esc(label[len(key):])
    return esc(label)


@lru_cache(maxsize=512)
def image_uri(folder: str, key: str) -> str | None:
    """Data URI of app/assets/<folder>/<key>.jpg|png|webp when the team has added it, else None.

    Images are inlined because st.markdown cannot serve local files. No image ships with the
    repo: photos and logos are added by hand with their licence (see app/assets/*/README.md).
    """
    base = {"people": PEOPLE_DIR, "logos": LOGO_DIR}[folder]
    for ext, kind in _IMAGE_TYPES.items():
        path = base / f"{key}{ext}"
        if path.exists():
            return f"data:image/{kind};base64," + base64.b64encode(path.read_bytes()).decode()
    return None


def avatar(name: str, size: int = 72, centered: bool = True, person_id: str | None = None) -> str:
    """Round photo of the person when available, generative portrait otherwise."""
    margin = "" if centered else "margin:0;flex:none;"
    return (f'<div class="kpr-avatar" style="{margin}width:{size}px;height:{size}px;'
            f'font-size:{size // 3}px">{face_html(name, person_id)}</div>')


def portrait(name: str, person_id: str | None = None) -> str:
    """Tall 3:4 portrait: photo when available, generative portrait otherwise."""
    return f'<div class="kpr-portrait">{face_html(name, person_id)}</div>'


def logo(company_id: str, company_name: str = "") -> str:
    """Small company logo when available, empty string otherwise."""
    uri = image_uri("logos", str(company_id))
    return f'<img class="kpr-logo" src="{uri}" alt="{esc(company_name)}">' if uri else ""


# ---- carousel ---------------------------------------------------------------------------------


def carousel_people(scores_named: pd.DataFrame) -> pd.DataFrame:
    """One row per (person, company), latest year with data, in alphabetical order of surname
    (same order as the leader grid).

    Never sorted by V: the carousel is not a ranking.
    """
    rows = scores_named.dropna(subset=["v_pct"])
    if rows.empty:
        return rows
    latest = rows.loc[rows.groupby(["person_id", "company_id"])["year"].idxmax()]
    return sort_by_surname(latest, then=("company_name",)).reset_index(drop=True)


def carousel_window(n: int, index: int) -> tuple[int, int, int]:
    """(left, front, right) positions around `index`, wrapping around."""
    if n <= 0:
        raise ValueError("empty carousel")
    front = index % n
    return (front - 1) % n, front, (front + 1) % n


def person_card(row, position: str, fmt_v_short) -> str:
    """Portrait card of one person; only the front card shows V and its benchmark."""
    extra = ""
    if position == "front":
        extra = (f'<div>{pill(fmt_v_short(row), "teal")}</div>'
                 f'<div class="bench">Benchmark (volatility only) '
                 f'{esc(_pct(row.bench_pct))} · {int(row.year)}</div>')
    pid = getattr(row, "person_id", None)
    cid = getattr(row, "company_id", "")
    return (f'<div class="kpr-person {position}">{portrait(row.person_name, pid)}'
            f'<div class="co">{logo(cid, row.company_name)}{esc(row.company_name)}</div>'
            f'<div class="name">{esc(row.person_name)}</div>'
            f'<div class="role">{esc(row.role)}</div>{extra}</div>')


def _pct(value) -> str:
    return "n/a" if pd.isna(value) else f"{value:.1f}%"


def carousel_html(people: pd.DataFrame, index: int) -> str:
    left, front, right = carousel_window(len(people), index)
    def short(r):
        return f"V {_pct(r.v_pct)} · stock-level estimate"

    cards = [person_card(people.iloc[i], pos, short)
             for i, pos in ((left, "left"), (front, "front"), (right, "right"))]
    return f'<div class="kpr-carousel">{"".join(cards)}</div>'


def dots_html(n: int, index: int, shown: int = 9) -> str:
    """A short row of dots, the current position highlighted (the list wraps around)."""
    front = index % n
    start = max(0, min(front - shown // 2, n - shown))
    dots = ["<span class='on'>●</span>" if i == front else "●"
            for i in range(start, min(n, start + shown))]
    return f'<div class="kpr-dots">{" ".join(dots)}<br>{front + 1} / {n}</div>'


# ---- 3D carousel, run in the browser so it turns without reloading the page -----------------

_COVERFLOW = """<!DOCTYPE html><html><head><meta charset="utf-8">
<link href="__FONT__" rel="stylesheet">
<style>
html,body{margin:0;background:transparent;overflow:hidden;font-family:Jost,'Helvetica Neue',
 sans-serif;color:#1A1718;-webkit-user-select:none;user-select:none}
.stage{position:relative;height:540px;margin-top:2px;perspective:1400px;touch-action:pan-y;
 cursor:grab}
.stage.drag{cursor:grabbing}
.card{position:absolute;left:50%;top:30px;width:250px;margin-left:-125px;
 transform-style:preserve-3d;will-change:transform,opacity;backface-visibility:hidden;
 transition:transform .55s cubic-bezier(.22,.8,.18,1),opacity .45s ease}
.stage.drag .card{transition:none}
.ph{width:250px;aspect-ratio:3/4;border-radius:6px;overflow:hidden;background:#F4E6E4;
 box-shadow:0 16px 34px rgba(26,23,24,.16)}
.ph svg,.ph img{width:100%;height:100%;display:block;object-fit:cover;object-position:50% 30%;
 -webkit-user-drag:none}
.card.front .ph{outline:1px solid #1A1718;outline-offset:6px}
.info{text-align:center;margin-top:16px;transition:opacity .35s ease}
.co{color:#6F6869;font-size:13px;display:flex;align-items:center;justify-content:center;gap:6px}
.co img{height:26px;width:auto;max-width:90px;border-radius:3px;mix-blend-mode:multiply}
.mode{display:flex;justify-content:center;margin:0 0 4px}
.mode div{display:flex;background:#fff;border:1px solid #E6DEDD;border-radius:999px;padding:4px;
 box-shadow:0 6px 18px rgba(26,23,24,.06)}
.mode button{border:none;background:transparent;font:500 13.5px Jost,sans-serif;
 color:#6F6869;
 padding:8px 20px;border-radius:999px;cursor:pointer;transition:background .25s,color .25s}
.mode button.on{background:#1A1718;color:#fff}
.mode button:not(.on):hover{color:#7A1F2B}
.lg{width:100%;height:100%;display:flex;align-items:center;justify-content:center;
 background:linear-gradient(160deg,#fff 0%,#F7EDEB 100%);padding:28px;box-sizing:border-box}
.lg img{max-width:100%;max-height:55%;object-fit:contain;mix-blend-mode:multiply}
.lg span{font-family:'Bodoni Moda',Georgia,serif;font-size:54px;color:#7A1F2B}
.stage.swap .card{opacity:0 !important;transition:opacity .25s ease}
.nm{font-family:'Bodoni Moda',Georgia,serif;font-size:22px;margin-top:2px}
.rl{color:#6F6869;font-size:13px;margin-top:2px}
.more{opacity:0;max-height:0;overflow:hidden;transition:opacity .35s ease .1s,max-height .4s}
.card.front .more{opacity:1;max-height:90px}
.pill{display:inline-block;margin-top:10px;padding:3px 12px;border-radius:999px;
 background:#F4E6E4;color:#7A1F2B;font-size:12.5px;font-weight:500}
.bench{color:#6F6869;font-size:12px;margin-top:6px}
.open{display:inline-block;margin-top:10px;font-size:13px;color:#7A1F2B;
 border-bottom:1px solid currentColor;cursor:pointer}
.nav{display:flex;align-items:center;justify-content:center;gap:18px;margin-top:8px}
.arrow{width:46px;height:46px;border-radius:50%;border:1px solid #1A1718;background:#fff;
 font-size:20px;cursor:pointer;transition:transform .22s cubic-bezier(.2,.7,.2,1),
 background .2s,color .2s,box-shadow .22s}
.arrow:hover{background:#1A1718;color:#fff;transform:translateY(-2px);
 box-shadow:0 8px 18px rgba(26,23,24,.18)}
.arrow:active{transform:scale(.95)}
.count{font-size:13px;color:#6F6869;min-width:70px;text-align:center;
 font-variant-numeric:tabular-nums}
.bar{height:2px;background:#E6DEDD;width:220px;margin:12px auto 0;border-radius:2px;
 overflow:hidden}
.bar i{display:block;height:100%;background:#7A1F2B;transition:width .5s cubic-bezier(.22,.8,.18,1)}
@media (prefers-reduced-motion:reduce){.card,.info,.more,.bar i{transition:none}}
</style></head><body>
<div class="mode"><div><button id="m-p" class="on">Leaders</button>
<button id="m-c">Companies</button></div></div>
<div class="stage" id="stage"></div>
<div class="nav"><button class="arrow" id="prev" aria-label="Previous">&#8249;</button>
<div class="count" id="count"></div>
<button class="arrow" id="next" aria-label="Next">&#8250;</button></div>
<div class="bar"><i id="bar"></i></div>
<script>
const PEOPLE = __DATA__, COMPANIES = __COMPANIES__, STEP = 210;
const stage = document.getElementById('stage');
let P = PEOPLE, N = P.length, mode = 'p', cards = [];
let pos = 0;            // continuous position: 3.4 = between card 3 and card 4
function build() {
  stage.innerHTML = '';
  P.forEach((p, i) => {
    const c = document.createElement('div');
    c.className = 'card';
    c.innerHTML = '<div class="ph">' + p.face + '</div><div class="info"><div class="co">' +
      p.logo + p.company + '</div><div class="nm">' + p.name + '</div><div class="rl">' +
      p.role + '</div><div class="more"><div class="pill">' + p.v + '</div><div class="bench">' +
      p.bench + '</div><div class="open">' + p.open + '</div></div></div>';
    c.addEventListener('click', () => {
      if (moved) return;
      if (i === cur()) { openPage(p.url); } else { goTo(pos + off(i, pos)); }
    });
    stage.appendChild(c);
  });
  cards = [...stage.children];
}
function setMode(m) {
  if (m === mode) return;
  mode = m; stage.classList.add('swap');
  document.getElementById('m-p').classList.toggle('on', m === 'p');
  document.getElementById('m-c').classList.toggle('on', m === 'c');
  setTimeout(() => { P = m === 'p' ? PEOPLE : COMPANIES; N = P.length; pos = 0; build();
    render(); requestAnimationFrame(() => stage.classList.remove('swap')); }, 250);
}
document.getElementById('m-p').onclick = () => setMode('p');
document.getElementById('m-c').onclick = () => setMode('c');
build();

function cur() { return ((Math.round(pos) % N) + N) % N; }
function off(i, at) { let d = i - at; d -= N * Math.round(d / N); return d; }
function render() {
  const front = cur();
  cards.forEach((c, i) => {
    const d = off(i, pos), a = Math.abs(d);
    if (a > 3.6) { c.style.opacity = 0; c.style.pointerEvents = 'none'; c.style.zIndex = 0;
      c.style.transform = 'translate3d(' + (Math.sign(d) * 3.6 * STEP) + 'px,0,-500px)';
      return; }
    c.classList.toggle('front', i === front && Math.abs(d) < 0.5);
    c.style.transform = 'translate3d(' + (d * STEP) + 'px,0,' + (-a * 140) + 'px) rotateY(' +
      (-Math.max(-1.2, Math.min(1.2, d)) * 24) + 'deg) scale(' +
      (1 + 0.06 * Math.max(0, 1 - a)) + ')';
    c.style.opacity = 1 - Math.min(a, 3.6) * 0.2;
    c.style.zIndex = String(100 - Math.round(a * 10));
    c.style.pointerEvents = 'auto';
    c.querySelector('.info').style.opacity = Math.max(0, 1 - Math.max(0, a - 0.6) * 1.4);
  });
  document.getElementById('count').textContent = (front + 1) + ' / ' + N;
  document.getElementById('bar').style.width = ((front + 1) / N * 100) + '%';
}
function goTo(p) { pos = Math.round(p); render(); }
document.getElementById('prev').onclick = () => goTo(pos - 1);
document.getElementById('next').onclick = () => goTo(pos + 1);
document.addEventListener('keydown', (e) => {
  if (e.key === 'ArrowLeft') goTo(pos - 1); if (e.key === 'ArrowRight') goTo(pos + 1); });
// drag: the cards follow the pointer, then snap to the nearest card
let x0 = null, p0 = 0, moved = false, last = 0, vel = 0, lastT = 0;
stage.addEventListener('pointerdown', (e) => {
  x0 = e.clientX; p0 = pos; moved = false; last = e.clientX; lastT = e.timeStamp; vel = 0; });
window.addEventListener('pointermove', (e) => {
  if (x0 === null) return;
  const dx = e.clientX - x0;
  if (!moved && Math.abs(dx) > 4) { moved = true; stage.classList.add('drag'); }
  if (!moved) return;
  const dt = Math.max(1, e.timeStamp - lastT);
  vel = (e.clientX - last) / dt; last = e.clientX; lastT = e.timeStamp;
  pos = p0 - dx / STEP; render(); });
window.addEventListener('pointerup', () => {
  if (x0 === null) return; x0 = null;
  if (moved) { stage.classList.remove("drag");
    goTo(pos - Math.max(-1.5, Math.min(1.5, vel * 1.2))); }
  setTimeout(() => { moved = false; }, 0); });
// trackpad: two-finger swipe moves continuously, snaps when the fingers stop
let snapT = null;
stage.addEventListener('wheel', (e) => {
  if (Math.abs(e.deltaX) <= Math.abs(e.deltaY)) return;
  e.preventDefault(); stage.classList.add('drag');
  pos += e.deltaX / (STEP * 1.6); render();
  clearTimeout(snapT);
  snapT = setTimeout(() => { stage.classList.remove('drag'); goTo(pos); }, 120);
}, {passive: false});
function openPage(url) {
  try {
    const doc = window.parent.document, a = doc.createElement('a');
    a.href = url; a.target = '_self'; doc.body.appendChild(a); a.click(); a.remove();
  } catch (err) { window.open(url, '_blank'); }
}
render();
</script></body></html>"""


def coverflow_html(people: pd.DataFrame, person_url: str = "Person",
                   company_url: str = "Company") -> str:
    """Self-contained page for st.iframe: the carousel turns in the browser (arrows, keyboard,
    drag, trackpad), a click on a side card brings it to the front, a click on the front card
    opens the person page. A switch shows the same carousel by company (logo cards, the
    company page on click). Order: alphabetical (surname or company name), never by V."""
    rows = [{
        "name": esc(r.person_name), "role": esc(r.role),
        "company": esc(r.company_name), "face": face_html(r.person_name, r.person_id),
        "logo": logo(getattr(r, "company_id", ""), r.company_name),
        "v": esc(f"V {_pct(r.v_pct)} · stock-level estimate"),
        "bench": esc(f"Benchmark (volatility only) {_pct(r.bench_pct)} · {int(r.year)}"),
        "open": "Open profile", "url": f"{person_url}?person={r.person_id}",
    } for r in people.itertuples()]
    companies = []
    for cid, grp in people.groupby("company_id", sort=False):
        top = grp.loc[grp["v_pct"].idxmax()] if grp["v_pct"].notna().any() else grp.iloc[0]
        uri = image_uri("logos", str(cid))
        face = (f'<div class="lg"><img src="{uri}" alt="{esc(top.company_name)}"></div>' if uri
                else f'<div class="lg"><span>{esc(str(cid))}</span></div>')
        leaders = ", ".join(sorted(grp["person_name"].astype(str)))
        sector = getattr(top, "sector", "")
        companies.append({
            "name": esc(top.company_name), "role": esc(leaders), "company": esc(sector or ""),
            "face": face, "logo": "",
            "v": esc(f"V {_pct(top.v_pct)} · stock-level estimate"),
            "bench": esc(f"Benchmark (volatility only) {_pct(top.bench_pct)} · "
                         f"{int(top.year)}"),
            "open": "Open company page", "url": f"{company_url}?company={cid}",
        })
    companies.sort(key=lambda c: html.unescape(c["name"]).lower())
    data = json.dumps(rows).replace("</", "<\\/")
    comp = json.dumps(companies).replace("</", "<\\/")
    return (_COVERFLOW.replace("__FONT__", FONT_URL).replace("__DATA__", data)
            .replace("__COMPANIES__", comp))
