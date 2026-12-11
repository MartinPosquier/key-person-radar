# Status: ml
Updated: 2026-12-11 19:55
Current: GDELT article links in the app (branch ml/app-gdelt-links): one export-app run on
  data's gdelt_articles (contract #118): 3,187 links on 738 person-days, 2022-2023 only, next
  to 1,055 titles. PR open, waits for review.
Done: MR3 app with GDELT tone and headlines (#121), M1-M11, M13, MR1 (#57, #64, #67), MR2 (#68), app texts (#70), high-V check (#71),
  V + volatility benchmark (#77), app redesign (#79), test years hidden in the app (#80),
  clean names + carousel in surname order (#85), Leader grid page (#89), Streamlit Cloud deploy
  doc (#90), Home "What we found" (#92), Nvidia 2026 case page (#107), final scores and export
  on quant's last events (#111: 64 persons, 405 person-years, 1,284 shocks shown) merged.
  M14: docs/final/03 filled from docs/final/numbers/ml.json (scripts/ml_final_numbers.py,
  kpr.scores.final_numbers: final |CAR| Lasso of V, SHAP of the tuned HGB, M9 stability rerun
  on the final features, H3 raw vs volatility-controlled, placebos); Methodology renders
  docs/final/01-03 with their numbers ("to be completed" when a file or number is missing) and
  the three placebo results (random dates, wrong company: clear; celebrities: not
  distinguishable at J0 to J+2)
Blocked: nothing. The PR needs #119 merged first (then retarget to main) and #120 for its data.
Needs from others: user, the `gdelt_articles` contract (links reach the app only after it);
  quant, events with the GDELT tone; user, deploy the app (docs/deploy.md) and send the URL
Next: nothing scheduled. M12 (final test evaluation) only with the user's written go
