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

Run of 2026-12-11 (single pass, on quant's events of PR #120, written 19:05):
- features rebuilt (2,271 events x 64 columns); sensitivity: train split has 0 events with
  tone_rel, so S- and S+ are not estimable (new rule); value: lambda 2.95 on 2 departures, V
  median 5.98 %, unchanged (same CARs); smoothing: 405 person-years, V only.
- export-app: 1,284 kept shocks shown (test years hidden: 439 events, 20,748 daily rows);
  with tone_rel: 106 of 161 in 2022 and 128 of 166 in 2023; signs 2022: 31 bad / 8 good,
  2023: 31 bad / 18 good; before 2022, 11 shocks keep a FinBERT sign (QR2). meta.json
  gdelt_from = 2022-01-01; no article link (contract #118 not merged).
- Home headline read from scar_robustness.csv: 0.85 vs 0.73, gap 0.12 [0.03, 0.21],
  p = 0.006 (43 companies). Signs of 2022-2023 are descriptive only: the app says the curves
  by type of news are not an estimated effect.

Update (2026-12-11, evening): data rewrote the frozen `headlines` table (3,787 titles: 538
FNSPID + 3,249 GKG page titles, 2022-2025). Coordination message: show them on the site.
- MR2 rerun: FinBERT scored the 3,248 new titles (cache kept the old ones); headlines_tone
  1,053 person-days. Features rebuilt: no train event changes (only finbert_net, for 163
  validation, 167 test and 3 reserved events; test features are inputs, no CAR read). One
  pre-2022 FinBERT day disappeared from data's table (Bob Chapek, 2020-02-25, 2 FNSPID
  titles), with no effect on any train feature. Sensitivity, value and smoothing rerun:
  scores, value and value_benchmark identical to the previous export (0 cells changed).
- export-app (once, frozen tables only): app/data/headlines.parquet now holds the titles of
  the shown shocks' UTC day and the day before, at most 5 per person-day (one per outlet first,
  headline_id order, tone-blind), source = domain or "FNSPID", no URL, nothing from 2024 on:
  1,055 titles on 388 person-days. The GDELT links (contract #118) will join the same file.
- The shock sheet lists the day's titles under the cards (FNSPID titles also before 2022),
  then "Links to the GDELT articles are not in this version of the app yet" until #118. The
  app decodes HTML entities of GDELT page titles before escaping them.

Update (2026-12-11, 19:47): contract #118 merged and data wrote `gdelt_articles` (617,717
links, 121 persons, 2022-2025, from main 1b589ed). One export-app run: app/data/headlines.parquet
now also holds 3,187 GDELT links on 738 person-days (2022: 1,561, 2023: 1,626; at most 5 per
person-day, one per outlet first; nothing from 2024 on), next to the 1,055 titles; file size
0.29 MB. The shock sheet shows the links where they exist; the "not in this version yet"
fallback is gone wherever a link exists. Scores, events and the other app files are unchanged.
