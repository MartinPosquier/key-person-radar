# Status: quant
Updated: 2026-12-11 19:30
Current: QR3 events with GDELT tone 2022-2025 (branch quant/events-tone, PR open, merge after the defence only)
QR3 (decisions/quant/2026-12-11-events-tone.md), single rerun on data's tone panel (#117):
  - Funnel unchanged: 2,271 shocks, 1,632 kept (956 / 325 / 347 / 4), same CARs. Only signs change.
  - Signs: validation 61 negative / 26 positive from tone_rel (233 of 325 with tone); train 0 tone-signed.
  - Headline unchanged: SCAR[0,2] 0.85 vs 0.73 (random dates), gap 0.12, CI [0.03, 0.21], p = 0.006.
  - Celebrities placebo still not distinguishable at [0,2] (p = 0.13).
  - S- / S+ and H2 not estimable on train 2015-2021 (no tone). 2022-2023 signs are descriptive only.
  - No-tone outputs archived in processed/validation/archive_2026-12-09_no_tone/.
Done: Q1-Q13, QR1, QR2, QR4 and all earlier PRs, merged (see git log); QR3 PR open
Blocked: none
Needs from others: user: merge data #117 then this PR after the defence; M12 go for the test period
Next: rebase on origin/main once #117 is merged. After the M12 go only: Q12 verdict and the test-set numbers
