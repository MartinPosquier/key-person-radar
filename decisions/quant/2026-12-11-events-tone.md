Date: 2026-12-11
Session: quant
Decision: QR3, the single rerun of events, Q7, the Q8 placebos, Q9 and the SCAR robustness on data's panel with GDELT tone 2022-2025 (data PR #117, panel of 2026-12-11 19:01). Signs come from tone_rel (§7.3, ±1 standard deviation) where it exists, else from the FinBERT fallback (QR2). The main sample stays attention-only, with [0,2] as the main window. The news-confirmed rule of §7.2 is the robustness sample. The headline does not change: **0.85 vs 0.73 against random dates, gap 0.12, 95 % company-bootstrap CI [0.03, 0.21], two-sided Wilcoxon p = 0.006**. It still does not hold against the unrelated-celebrities placebo at [0,2] (p = 0.13). **S- / S+ and H2 remain not estimable on the training period 2015-2021**, because it has no tone.

## What the tone covers

- **tone_rel in the panel:**
  - 0 % of person-sessions for 2014-2021;
  - 52.7 % in 2022, 63.2 % in 2023, 63.5 % in 2024 and 58.1 % in 2025.
- **Tone is 2022-2025 only (user decision):**
  - Every training event (2015-2021) is neutral for lack of tone, except the 10 FinBERT signs of QR2 (6 negative, 4 positive).
  - The training windows of the scores contain **0 events signed by tone_rel**, against a minimum of 30 per 3-year window (`scores.min_signed_events` of ml.yaml).
  - So S- and S+ cannot be learned on 2015-2021, and H2 (S- > S+), which compares them, cannot be tested there.
  - The 2022 and 2023 windows reach the minimum (105 and 233 events with tone_rel). Those are validation years, so anything signed is descriptive only.
- **Funnel:** identical to the final run of 2026-12-09 (#109), because z_wiki and every row before 2022 are unchanged. Data's robot rule now stops at 2021-12-31, so the GKG articles erase no 2022-2025 shock.
  - 2,271 shocks;
  - 631 excluded: missing_returns 10, short_history 167, earnings 347, company_dominant 117, extreme_market 40 (one event can have several reasons);
  - 1,632 kept: train 956 / validation 325 / test 347 / reserved 4.
- **Events vs the 2026-12-09 table:** same event_id, exclusions, splits and CARs (largest difference 0 on the kept train + validation events). Only the signs change:
  - 59 neutral events become negative and 26 become positive;
  - 5 of the 14 FinBERT negatives become neutral, because tone_rel takes precedence and lies within ±1.

Kept events, `python -m kpr.validation.tone_coverage` (processed/validation/tone_coverage.csv, tone_estimability.csv):

| split | kept | with tone_rel | negative | neutral (tone measured) | positive | FinBERT neg. / pos. | neutral, no tone | news-confirmed (first day) |
|---|---|---|---|---|---|---|---|---|
| train | 956 | 0 | 0 | 0 | 0 | 6 / 4 | 946 | 9 |
| validation | 325 | 233 (72 %) | 61 | 146 | 26 | 1 / 0 | 91 | 99 |
| test (row counts only) | 347 | 239 | closed | closed | closed | closed | closed | closed |

The module keeps "neutral with a measured tone" apart from "neutral for lack of tone". Without that split, a "neutral" count mixes the two.

## Q7 (train + validation, `python -m kpr.validation.event_study`)

- Signed events: 68 negative (62 in validation), 30 positive.
- Mean CAR[0,2] by sign:
  - negative: -0.57 %, t-test p = 0.26;
  - positive: -0.72 %, p = 0.38;
  - neutral: +0.09 %, p = 0.42.
- No sign has a mean different from zero, and the positive events do not rise. This is descriptive: 2022-2023 only, a small n, and validation years.
- The SCAR by sign shows the same picture (p = 0.25 and 0.18).

## Q8 placebos (train + validation, seed 2026)

- No placebo mean CAR is different from zero by sign:
  - random dates: negative p = 0.12, positive p = 0.71;
  - wrong company: p = 0.72 and 0.78;
  - celebrities: neutral only (their panel has no tone), p = 0.76.
- Time reversal on neutral events gives p_t = 0.028 (n = 1,166). It was 0.048 before. It is read as noise among 13 tests, with the same reading as #109.

## SCAR robustness (`python -m kpr.validation.scar_robustness`, 43 companies)

| placebo | window | real | placebo | gap [95 % CI] | Wilcoxon p | vs #109 |
|---|---|---|---|---|---|---|
| random dates | [0,1] | 0.857 | 0.671 | 0.185 [0.099, 0.278] | <0.001 | was 0.133, p = 0.023 |
| random dates | **[0,2]** | **0.846** | **0.726** | **0.119 [0.032, 0.213]** | **0.006** | was 0.118 [0.043, 0.200], p = 0.005 |
| random dates | [0,5] | 0.839 | 0.785 | 0.054 [-0.042, 0.146] | 0.161 | was 0.116, p = 0.005 |
| celebrities | [0,1] | 0.857 | 0.716 | 0.140 [0.034, 0.247] | 0.022 | identical |
| celebrities | **[0,2]** | 0.846 | 0.775 | **0.071 [-0.040, 0.180]** | **0.128** | identical |
| celebrities | [0,5] | 0.839 | 0.800 | 0.039 [-0.054, 0.131] | 0.214 | identical |
| wrong company | [0,1] | 0.857 | 0.694 | 0.162 [0.080, 0.248] | 0.001 | identical |
| wrong company | [0,2] | 0.846 | 0.714 | 0.132 [0.057, 0.211] | 0.007 | identical |
| wrong company | [0,5] | 0.839 | 0.774 | 0.065 [0.009, 0.125] | 0.102 | identical |

- The real |SCAR| values do not move: same events, same CARs.
- **Only the random-date draw changed.** That placebo gives each fake date the sign of one of the person's real events, so the new signs change the random sequence.
- The [0,2] headline survives the new draw. The [0,5] gap against random dates does not (CI includes zero, p = 0.16): it was a draw effect, as the 20-seed range of 2026-12-08 already warned.
- **The celebrities placebo is unchanged and is still the weak point:**
  - the excess over unrelated celebrities holds only at [0,1];
  - at [0,2] and [0,5] the CI includes zero.
- Association, not causation.

## Q9 (61 persons, kept train + validation)

| score | Spearman with the reference across variants | upsets the ranking (< 0.5) |
|---|---|---|
| mean \|CAR\| | 0.74 (news-confirmed) to 0.99 | none |
| mean \|SCAR\| | 0.48 to 0.96; news-confirmed 0.59 | no earnings filter (0.48), as before |
| sensitivity (slope of CAR on tone_rel, ≥ 5 events with tone) | 0.18 to 0.98, 26 persons, all in 2022-2023 | earnings 0 (0.40) and no earnings filter (0.18) |

- The |CAR| and |SCAR| rankings are the same as in #109: same events and CARs.
- The news-confirmed variant becomes scorable for the first time (22 persons; it had 1 person before GDELT).
- The sensitivity score is the first event-level proxy for S. It rests on 2022-2023 only and is not stable across the earnings filter, so it is not used for any conclusion.
- The market-adjusted variant has no |SCAR| score: that model estimates no residual sigma. This was already the case before this run.

## News-confirmed sample (robustness, `processed/validation/news_confirmed/`)

- The §7.2 rule is applied on every peak day: z_news > 2 and at least 3 articles.
- 444 shocks, 281 kept: train 12, validation 132, test 135 (row counts), reserved 2.
- The sample is almost entirely 2022-2023, where the GKG gives article counts.
- Validation: 118 of 132 events have tone_rel (89 %), 38 negative and 19 positive.
- Mean CAR[0,2]:
  - negative: -0.57 %, p = 0.47;
  - positive: -0.94 %, p = 0.24.
- SCAR against the placebos at [0,2], about 34 companies with few events each:

  | placebo | gap [95 % CI] | Wilcoxon p | CI includes zero |
  |---|---|---|---|
  | random dates | 0.18 [-0.08, 0.47] | 0.25 | yes |
  | celebrities | 0.19 [-0.00, 0.42] | 0.30 | yes |
  | wrong company | 0.31 [0.07, 0.56] | 0.014 | no |

- The celebrities placebo here is the full unrelated panel (not news-conditioned, n = 928), so it is not matched to this sample.
- Reading: too few events to confirm or contradict the main sample.

## Test period

Closed until the user's written M12 go (§9.5). None of these runs reads a test-period CAR: Q7, the placebos, Q9 and the SCAR use train + validation only. The coverage table gives the test split as row counts only (kept, with tone). The shared events table still holds test-period CARs, as in every earlier version, and nobody reads them.

## Files

- Overwritten: processed/events/events.parquet and processed/validation/ (placebo_*, scar_robustness*, robustness*.csv, robustness_scar/, event_study_default.txt).
- New: tone_coverage.csv, tone_estimability.csv, robustness_sensitivity/, news_confirmed/.
- The no-tone outputs of 2026-12-09 (v0.4-fallback-sans-ton) are archived, unchanged, in processed/validation/archive_2026-12-09_no_tone/.
- docs/final/numbers/quant.json is **not** regenerated by this PR, so the defense documents keep the no-tone figures.

Why: QR3 of PARALLEL_SESSIONS.md §12 (user request of 2026-12-11, single rerun); dossier §6.4, §7.2, §7.3, §7.6, §9.5, §11.3, §11.4.
