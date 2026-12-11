# Status: ml
Updated: 2026-12-11 19:20
Current: MR3 app with the GDELT tone 2022-2025 (branch ml/app-tone): shock sheet shows sign,
  tone and GDELT article links (domain + URL, no title), "no GDELT data" before 2022; code and
  tests done on fixtures. Waiting for quant's new events, then one scores rerun and one
  export-app (decisions/ml/2026-12-11-gdelt-tone-app.md)
Done: M1-M11, M13, MR1 (#57, #64, #67), MR2 (#68), app texts (#70), high-V check (#71),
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
Blocked: real run waits for quant's events with the GDELT tone. S-/S+ stay "not estimable":
  training 2015-2021 has no tone (new guard in build_sensitivities)
Needs from others: data, interim/gdelt_articles.parquet (inbox/data/2026-12-11-ml-gdelt-articles.md);
  quant, events with the GDELT tone; user, deploy the app (docs/deploy.md) and send the URL
Next: nothing scheduled. M12 (final test evaluation) only with the user's written go
