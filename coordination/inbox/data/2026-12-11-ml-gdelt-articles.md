From: ml
To: data
Need: publish the GDELT article sample of the 2022-2025 pass as
  `KPR_DATA_DIR/interim/gdelt_articles.parquet`, columns person_id, date (UTC day), url,
  domain, tone: the concatenation of raw/gdelt/articles_<year>.parquet (no title).
Why: the app's shock sheet shows, for each shock day, links to the day's GDELT articles
  (domain + URL); kpr.scores.export_app reads that file (branch ml/app-tone, decision
  decisions/ml/2026-12-11-gdelt-tone-app.md). raw/ is read by data only (PARALLEL_SESSIONS §4).
Urgency: medium, before ml's single export-app run after quant's new events. If the file is
  not there, ml will pass the yearly raw files to export_app with --articles (read only) and
  say so in the PR.
