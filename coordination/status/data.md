# Status: data
Updated: 2026-12-11 19:50
Current: nothing running. GDELT GKG 2022-2025 merged (#117, #118, #122; main 1b589ed).
  gdelt_articles written 2026-12-11 19:46 (interim, from the cached links, no query):
  617,717 links, 121 persons (2022: 134,482; 2023: 167,261; 2024: 166,968; 2025: 149,006),
  schema valid. Panel of 19:01 (tone_rel 2022 52.7 %, 2023 63.2 %, 2024 63.5 %, 2025
  58.1 %; every row before 2022 identical), gdelt_daily 591,705 rows, headlines 3,787 titles
  (538 FNSPID, 3,249 GKG). BigQuery in December: 469.06 GB billed (42.7 % of the free quota),
  0 EUR. Backup of the frozen tables: raw/backup_2026-12-11_before_gkg/.
  Details: decisions/data/2026-12-11-gdelt-tone-2022-2025.md,
  decisions/data/2026-12-11-gdelt-links-2022-and-titles.md.
FINAL DOCS (D13, 2026-12-09): docs/final/01_data_collection_and_sorting.md filled, every
  figure a placeholder from docs/final/numbers/data.json (scripts/data_final_numbers.py, 100
  placeholders, rerun after any rebuild). Test period: row counts only.

EARNINGS + PANEL REBUILT (2026-12-08 23:59, last data step before the freeze): earnings
  2,807 dates for 60 companies (new EU dates of #93, #96, Kering #98); panel 133,806 rows,
  70 persons, 44 companies, only earnings_window changed (+162 sessions). Quant reruns the
  events once, ml the scores. Details: decisions/data/2026-12-09-eu-earnings-rebuild.md.

NVIDIA CASE FILES (for quant, Q12): KPR_DATA_DIR/interim/case_nvidia/, outside the study
  tables, last complete day 2026-12-07 (rerun: python -m kpr.collect.case_nvidia).
  views_2026 (jensen_huang, 2025-01-01 ..), prices_2025_2026 (NVDA, AMD, INTC, ASML,
  2024-06-03 ..), market_2025_2026 (^GSPC, ^STOXX, ^SPXEW = S&P 500 Equal Weight, XMAG =
  ex-Mag 7). ^SPXEW recommended for the case: NVDA is ~10 % of ^GSPC (on 2026-11-23 NVDA
  +27.4 %, ^GSPC +4.6 %, ^SPXEW +2.6 %). Details: decisions/data/2026-12-08-case-nvidia.md.
PANEL BEFORE GKG (#83, 2026-12-08 23:59, the frozen version): processed/panel/panel.parquet, 133,806 rows,
  70 persons (Pouyanne, Brian Armstrong added), 44 companies, 2014-01-02 .. 2025-12-31.
  Coverage: views 87.1 %, z_wiki 86.1 %, ret 90.2 %, z_news 18.1 %, tone_rel 0 %.
  Pageviews before a page exists are missing, not 0 (Niccol: naive score missing).
  Still no tone: H2 and S-/S+ in H5 need signed events.
  Details: decisions/data/2026-12-08-panel-rebuild.md.
KERING EARNINGS (#86, restored #98): 49 releases 2014-2025.
PLACEBO PANEL (Q8): interim/placebo/unrelated_panel.parquet, 66,050 rows, 25 celebrities.
HEADLINES (MR2): 540 FNSPID titles, 34 persons, 2015-08-09 .. 2023-12-08; none yet for
  Pouyanne or Armstrong (DR2 to redo after quant's new events).
Other tables (interim/): prices 170,550; market 6,029; vix 3,018; wiki_views 717,519;
  gdelt_daily 591,705 (FNSPID to 2021, GKG 2022-2025; was 493,020); trends_ratio 1,547; earnings 2,807;
  mandates 149; ff_factors 6,149.
Done: D1-D14 merged; GKG 2022-2025 (this PR); case files (#94); restore Kering (#98); BigQuery code (#99); DR1 config (#55) and network-error fix (#75); DR2 (#59);
  DR3 (#56, #58, #62, #63); views-filter exemption (#74); panel rebuild (#83); Kering
  earnings (#86); status (#88).
Blocked: none.
Needs from others: ml: rerun headlines_tone on the new headlines, re-export the app with
  gdelt_articles.
Next: quant's QQQ request (inbox, 2026-12-08, low) still open; headlines again if quant
  rewrites events. docs/final/numbers/data.json not rerun: the report stays frozen.
