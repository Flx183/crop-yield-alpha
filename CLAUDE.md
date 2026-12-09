# crop-yield-alpha: hand-off note

CNN on free MODIS data to forecast US corn and soybean county yields (11 Corn Belt states, 2003-2025),
later tested against USDA crop report revisions and futures. Every validation is out-of-sample by year.

## Hard rules
- Repo: /Users/felixtanwira/Desktop/GitHub/crop-yield-alpha (NOT ~/Documents). macOS, zsh.
- Python: .venv/bin/python and .venv/bin/python -m pip only. Jupyter kernel: crop-yield-alpha.
- Never commit, push or stage. The user commits.
- Never print or log NASS_API_KEY (it is in .env; request URLs contain it, so never print them).
- Do not edit Phase 1 files (gee_export, load_yields, load_usda, load_futures, make_histograms,
  build_master, rolls, data/, notebooks 00-03). Found a bug there? Stop and tell the user.
- Simple code: plain functions, no classes or frameworks, short WHY comments. Result tables are CSV.
- Runs over 10 minutes: print an estimate and wait for OK. Report checks as Check | Expected | Got | PASS/FAIL.

## Data map
- data/processed/histograms.npz: X float32 (22356, 30 steps, 10 bands, 32 bins), shares sum to 1, all
  zeros = missing; keys "fips_year"; bands b01..b07, LST_Day_1km, LST_Night_1km, NDVI; pixels; missing.
  Bins: [i/32, (i+1)/32) on a 0-1 scale. Real units: refl = 0.7x, LST K = 260 + 70x, NDVI = x (clamped 0..1).
- data/processed/ndvi_steps.csv: fips, year, date, step, ndvi_mean. date = START of the 8-day window,
  day of year 65 + 8*step (step 0 = Mar 5/6). 2022 has no step 4 row (no image).
- data/processed/missing.csv: fips, year, missing_share (share of 300 step-band cells missing).
- data/processed/master.csv: fips, year, crop, yield, acres, trend (past-only line from 1990, 5+ years),
  anomaly = yield - trend (the target), anomaly_pct, ndvi_6..9 (all steps), missing_share, state_fips.
- data/processed/national_annual.csv: national annual yields 1990-2025 (QuickStats, REVISED values;
  trend only). Made by src/load_national.py (Phase 2).
- data/raw/usda_national.csv: USDA national forecasts AUG, SEP, OCT, NOV + LATEST per crop-year.
- data/manual/jan_yields.csv: January Annual Summary yield as first released = national truth.
- data/manual/report_dates.csv: release date per (year, report); no OCT in 2013 and 2025.
- data/raw/futures.csv, src/rolls.py: Phase 4 only.
- data/raw/gridmet/gridmet_<ST>.csv: gridMET Jun-Aug monthly mean tmmx, tmmn (K) per county, 2003-2025.

## Phase status
Phase 1 DONE, Gate 1 PASS (2026-12-09). County-demeaned Aug NDVI vs corn anomaly r = 0.508
(Spearman 0.436, n = 18,077; raw 0.257); soy 0.504; positive in 23/23 years; 0.391 without 2012.
Signal r >= 0.3 from Jul 4, peak 0.507 Jul 28. 98.85% county-years missing_share <= 0.2.
USDA cut -> futures up 95/137 (p = 3.5e-6). Gate 1 used all-year county means (EDA only).

Phase 2 (baselines + scoring harness): DONE, approved 2026-12-10. README "Phase 2 checkpoint" = PASS.
("Gate 2" = the CNN gate in Phase 3: does the CNN beat the baselines out of sample.)
- Code: src/load_national.py, src/features.py (python -m src.features: 20/20 PASS incl. leakage test
  112/112 fits under rule 3b and rule 3), src/evaluate.py (11/11 PASS), src/baselines.py.
- Steps per fold = usable at the TEST year's report (s + 7 + LAG_DAYS 5 < release), also for train rows;
  JAN = copies of NOV (same steps). Rows: features.fold_rows (3+ past years), same for every model.
- RULE 3b (B1/B1T, B2D; the CNN must use it): per fold Y, training rows only: x_dm = x - county mean,
  t_dm = year - county mean year, b = sum(t_dm*x_dm)/sum(t_dm^2) (one pooled slope per feature);
  feature = x - county mean - b*(year - county mean year), train and test. Why: raw NDVI rises
  ~0.003/yr; rule 3 (demean only) gave corn bias +6 bu/acre. Found AFTER seeing test results; the fix is
  a rule (features detrended like the target), not a tuned number.
- Models (results/predictions/<model>.csv, git-ignored, rebuilt by baselines.py): B0; B1, B1T (rule 3b);
  B1_v1, B1T_v1 (rule 3, for the record); B2 (XGBoost, raw histograms, all usable steps; 59 min);
  B2D (XGBoost, steps from Jun 1, every column rule 3b; 29 min). ORACLE, USDA: national only.
- CNN BAR (results/04_cnn_bar.csv; the CNN must beat BOTH columns): county = B2D everywhere, OOS R2
  AUG/SEP/OCT/NOV corn 0.404/0.505/0.548/0.498, soy 0.280/0.439/0.448/0.443; national = best of all
  models but ORACLE/USDA: corn 8.36 B2D/5.85 B1/4.88 B2D/5.06 B1, soy 1.83/1.96 B2D/1.90 B1T/2.00 B2D.
  USDA corn NOV 1.87; ORACLE corn ~2.05, soy 0.60.
- B1T corn still drifts: error slope -0.59..-0.80 bu/acre/yr without 2012, from LST_Day (rule-3b test
  features rise ~0.05 C/yr). Notebook notebooks/04_baselines.ipynb (scratchpad builder; ~10 s).
Pre-Phase 3 sensor check (2026-12-10, src/sensor_check.py, results/sensor_*): B1T's LST_Day drift is
NOT orbit drift. Day gap (LST_Day - tmmx): flat 2003-21, no 2022-25 step (p 0.28) -> weather, but swings
(low 2010-13). Night gap: slope +0.023 C/yr (p 0.011), no step -> slow drift, linear (rule 3b removes it).
NIR 2025 is 2.7 SD above the crop line (NDVI 0.8 SD): sensor suspect, 2025 only. Awaiting user review.

## Open questions for the user
- (none)

## Later (outside Phase 2)
- Before Phase 4: rebuild master WITHOUT build_master's 10-year series filter (look-ahead in sample
  selection; the trend's 5-past-year rule is enough), then re-score all models. Noted in README.
- Phase 3: CNN input must follow rule 3b. Check it is not fingerprinting years from spring steps (B2
  did: Mar-May LST_Night = 2012). Report its error slope without 2012 (evaluate.bias_table).
- Target trend: actual corn anomaly rises +0.41 bu/acre/yr over 2008-2025, so the linear 1990+ county
  trend may lag recent yield growth. Revisit in Phase 4 (past-only fixes only).
- ORACLE floor (corn ~2.0 vs USDA NOV 1.87): try a past-only calibration from belt anomaly to national
  anomaly in Phase 4.
- Terra stopped new observations on 2026-12-01: MOD09A1 has no 2027 season. A live version needs VIIRS
  (e.g. VNP09H1) + a cross-sensor check. The 2003-2025 backtest is unaffected. In README future work.
- Phase 4: B0 got the JAN revision direction right 13/17. Also: roll-date fix, production revisions,
  hyperparameter search, CDL crop mask, past-only county means for XGBoost.
