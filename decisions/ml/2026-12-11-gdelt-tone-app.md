Date: 2026-12-11
Session: ml
Decision: how the app shows the GDELT tone of 2022-2025 (task MR3, user request of 2026-12-11)
and why S- and S+ stay "not estimable" once some events have a tone.

1. Shock context (Shock explorer, Person page). Each shock sheet gets a "What the news said"
   block: the sign (good / bad / neutral news), the relative tone (tone_rel of `events`: the
   day's GDELT tone minus the person's 90-day mean), the share of negative articles, the
   number of articles, and links to a sample of the GDELT articles of the spike's UTC day and
   the day before: domain and URL, with GDELT's own tone per article, never a title (the GKG
   has none). Before GDELT's coverage (meta.json `gdelt_from`, 1 January of the first year of
   data's article sample, i.e. 2022) the sheet says "no GDELT data". A shock signed by quant's
   FinBERT fallback (QR2, headlines up to 2023) names that source instead.
2. Export. Article links reach the app as app/data/headlines.parquet, through the optional
   `url` column that load_headlines already accepted: empty title, source = domain, url, and
   GDELT's tone of the article. Only the shown shocks' UTC day and the day before, at most 5
   links per person-day (one per outlet first, then URL order: tone-blind), http(s) only,
   nothing dated from the test boundary on. Source: the frozen table `gdelt_articles` only,
   once data's contract request (coordination/inbox/user/2026-12-11-contract-gdelt-articles.md)
   is merged and the table written; never data's raw files (coordination message of
   2026-12-11). Until then the export writes no links, and the sheet says the links are not in
   this version yet. Links exist for 2023-2025 only (2022 was queried before the sample
   existed), and 2024-2025 stay hidden until M12: today only 2023 shocks can show links.
   meta.json `gdelt_from` = 1 January of the first year with a GDELT tone (tone_rel has no
   other source) or a link.
3. S- and S+. The predictive model and the training split are 2015-2021, before any GDELT
   tone: the model learned no tone effect. Windows of 2022-2023 may hold 30 signed events
   (validation split), but a standard bad-news or good-news shock fed to that model would only
   return an attention sensitivity under another name. Rule added to
   `build_sensitivities`: fewer than `scores.min_signed_events` signed events in the training
   split -> no S- / S+ at all (logged). Retraining with the 2022-2023 tone would use the
   validation split for fitting, so it waits for a later pass with tone over the whole period.
4. Unchanged: V stays a stock-level estimate (no ranking, no "at risk"); the test years
   2024-2025 stay hidden until the M12 go; the Home headline comes from quant's final
   processed/validation/scar_robustness.csv.
Why: dossier §3.1-3.2 (S- and S+ need a tone effect learned on training data), §7.3, §9.5
(splits), §12.4 (honest display: say when data is missing rather than show a blank).
