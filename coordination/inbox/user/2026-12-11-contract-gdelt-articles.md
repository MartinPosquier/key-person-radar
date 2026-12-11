From: data
To: user (contract PR, main checkout)
Need: a new frozen table **`gdelt_articles`** (producer data, area `interim`), key
**person_id, date, url**; columns `domain` STRING, `tone` FLOAT. One row per GDELT GKG article
naming the person that day (UTC), no title.

```python
_t("gdelt_articles", "data", "interim", ["person_id", "date", "url"], {
    "person_id": STRING, "date": DATE, "url": STRING, "domain": STRING, "tone": FLOAT,
}),
```

plus a fixture `tests/fixtures/gdelt_articles.parquet` and its line in `tests/test_schemas.py`.

Why: the user wants the article links of each shock day in the app's shock context, with
domain, URL and tone, without titles (the GKG title column is too heavy to scan). No frozen
table carries them today:
- `headlines` (person_id, date, headline_id, title, source) has no `url` and no `tone`, and
  `title` is required; filling it with a domain or a URL would misuse the column. (The app's
  `load_headlines` already accepts an optional `url` column in `app/data/headlines.parquet`,
  but that is the export, not the frozen table.)
- `gdelt_daily` is one row per person-day (counts and tone aggregates), not per article.

What already exists (no new BigQuery query needed): the yearly GKG queries of 2026-12-11 kept,
at no extra byte (same four columns read), a deterministic tone-blind sample of at most 20
article URLs per person-day with their tone:
`KPR_DATA_DIR/raw/gdelt/articles_{2023,2024,2025}.parquet` (person_id, date, url, domain,
tone). 2022 has no links: its aggregate was cached on 2026-12-08 and is not queried again.
Once the contract is merged, data writes `gdelt_articles` from these files in a small PR, and
ml's app export can join them to the shown shock days (J0 and the day before, as
`headlines_for` does), e.g. into `app/data/headlines.parquet` with `url`, `source` = domain.

Who is affected: data (writes it), ml (app export, optional read). Nothing else reads it; no
existing table or column changes.
Test period: 2024-2025 links are input data only (no return, no CAR); the app hides test years
until the M12 go anyway.
Urgency: low (bonus for the online app, after the defense). Details:
decisions/data/2026-12-11-gdelt-tone-2022-2025.md.
