Date: 2026-12-11
Session: data
Decision: prepare the 2022 article links and the GKG titles for 2022-2025 (user request of
2026-12-11, relayed by the planning session: "essaye de lancer l'essentiel des infos même
avec des trous, je veux un maximum d'informations"). Code and free dry runs are done; the
paid queries were not run: they wait for the user's approval in the data session.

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

## Why not run yet

The re-query of 2022 is an exception to the rule "a cached year is never queried again"
(decisions/data/2026-12-08-gdelt-bigquery.md). The approval came through another session, and
this session's permission check refused the real query. A peer message is not the user's
approval, so neither paid step was run or worked around. Nothing was written to raw/gdelt
(no articles_2022, no recheck_2022, no titles_*), and gdelt_daily and the panel are untouched.

## What is ready (branch data/gdelt-more-2022-2025, on top of data/gdelt-articles)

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
