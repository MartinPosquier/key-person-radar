Date: 2026-12-11
Session: data
Decision: prepare the 2022 article links and the GKG titles for 2022-2025 (user request of
2026-12-11, relayed by the planning session: "essaye de lancer l'essentiel des infos même
avec des trous, je veux un maximum d'informations"). First prepared with free dry runs only;
run after the user's "go" in the data session (2026-12-11 19:20).

## Dry runs (free, 2026-12-11 19:1x, project kpr-gdelt)

| query | year | GB (10^9) |
| --- | --- | --- |
| links only (same query as 2023-2025: four columns) | 2022 | 23.66 |
| titles (four columns + Extras) | 2022 | 63.16 |
| titles | 2023 | 103.26 |
| titles | 2024 | 88.31 |
| titles | 2025 | 76.26 |
| titles, total | 2022-2025 | **331.00** (under the 400 GB line set by the planning session) |

December quota already billed: 114.40 GB (2022 test 23.66; 2023-2025 90.74). If both steps
run: 114.40 + 23.66 + 331.00 = 469.06 GB, i.e. 42.7 % of the 1 TiB (1,099.5 GB) monthly free
quota. 0 EUR either way (sandbox, no billing).

## Why it first waited

The re-query of 2022 is an exception to the rule "a cached year is never queried again"
(decisions/data/2026-12-08-gdelt-bigquery.md). Its approval first came through another
session, and this session's permission check refused the real query. The queries ran only
after the user's own "go" in this session.

## Results (real queries, 2026-12-11)

| query | billed (GB) | rows |
| --- | --- | --- |
| links 2022 | 23.66 | 134,482 links |
| titles 2022 | 63.16 | 134,482 |
| titles 2023 | 103.26 | 167,261 |
| titles 2024 | 88.31 | 166,968 |
| titles 2025 | 76.26 | 149,006 |
| today, total | 354.66 | |

- Every query billed exactly its dry run (caps 0.5 % + 100 MB above).
- December total: 469.06 GB billed (2022 test 23.66, 2023-2025 aggregates 90.74, links 2022
  23.66, titles 331.00), i.e. 42.7 % of the 1 TiB free quota. 0 EUR.
- 2022 links: the new 2022 aggregate (recheck_2022.parquet) is identical to the cached one
  row for row: 18,674 rows, 0 differences on n_articles, tone_mean, tone_neg_share and
  tone_std. Checksums confirm that 2022.parquet, gdelt_daily and the panel (19:01) did not
  change.
- Titles: they cover the sampled links exactly (2022: 134,482 of 134,482), with 203 empty
  titles in 2022. Cached in raw/gdelt/titles_<year>.parquet.
- `headlines`, rebuilt on quant's events of 19:05 (DR2 rerun):
  - 3,787 titles on 1,053 of 6,813 target days: 538 FNSPID (540 before; the 2 others are no
    longer target days of the new events) and 3,249 GKG (2022: 716, 2023: 990, 2024: 782,
    2025: 761; 44 persons).
  - GKG titles cover 190 / 240 / 231 / 222 target days of 2022 / 2023 / 2024 / 2025 (of 671,
    646, 663, 650).
  - The key is unique: no headline_id is shared by two different titles.
  - The name filter of §8.3 keeps 3,249 of the 29,273 sampled GKG articles of the target
    days. The others mention the person in the article body (GKG Persons) but not in the
    title. They stay available in titles_<year>.parquet.
  - The previous table is backed up in raw/backup_2026-12-11_before_gkg/headlines.parquet.
  - ml: headlines_tone (FinBERT) has to be rerun on this table.
- gdelt_articles is still not written: it waits for contract #118 on main. Then
  `--articles` writes 2022-2025 (now 617,717 links).

## Code (branch data/gdelt-more-2022-2025, on top of data/gdelt-articles)

1. `python -m kpr.collect.gdelt --links-only 2022`
   - Dry run first, then a query capped by `year_cap`.
   - Writes only raw/gdelt/articles_2022.parquet, plus the new aggregate to
     recheck_2022.parquet.
   - Compares that aggregate row for row with the cached 2022.parquet (`compare_aggregates`)
     and logs the result. It never overwrites 2022.parquet, gdelt_daily or the panel (tested).
   - Then `--articles` adds 2022 to gdelt_articles, once contract #118 is merged.
2. `python -m kpr.collect.gdelt --titles 2022 2023 2024 2025`
   - One year at a time, each with its own dry run and cap, cached in
     raw/gdelt/titles_<year>.parquet. Refuses any year before 2022.
   - Same tone-blind sample as the links (20 URLs per person-day by URL fingerprint), plus
     `<PAGE_TITLE>` read from Extras. So the titles cover only person-days already in our
     sample.
3. `python -m kpr.collect.headlines --no-gdelt` (after quant's new events)
   - Merges the GKG titles into the frozen `headlines` table, next to the FNSPID titles.
     No contract change.
   - Same rules as D12 (dossier §8.3): only the target days (shock day ± 1), and only titles
     that name the person.
   - `source` = "gkg:<domain>" (FNSPID rows say "fnspid:<publisher>").
   - `headline_id` = sha1(URL)[:16], as for FNSPID, so one article present in both sources is
     kept once (FNSPID first). The real GKG title also wins over the URL-slug title of the
     2024-2025 fallback. Uniqueness is checked by the table's key (tested).

Test period: titles and links of 2024-2025 are input data only; no return or CAR is read.
Why: dossier §5.3 (dry run, caps, cache), §8.3 (headlines on target days naming the person),
§12 (app shock context).
