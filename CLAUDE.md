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
- Phase 4: data/raw/etf.csv (CORN from 2010-06-09, SOYB from 2011-09-19; src/load_etf.py);
  data/raw/usda_production.csv (national production + harvested acres AUG..NOV as released, 2012-2025 ONLY:
  QuickStats has no monthly forecasts before 2012; no JAN first release; src/load_production.py);
  data/raw/crop_condition.csv (weekly national % G+E, release = Monday after week_ending, Tuesday if a
  federal holiday; src/load_condition.py). QuickStats ignores year__LE: filter years in code.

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
  features rise ~0.05 C/yr). Notebook notebooks/04_baselines.ipynb (builder: scripts/build_04.py; ~10 s).
Pre-Phase 3 sensor check (2026-12-10, src/sensor_check.py, results/sensor_*): B1T's LST_Day drift is
NOT orbit drift. Day gap (LST_Day - tmmx): flat 2003-21, no 2022-25 step (p 0.28) -> weather, but swings
(low 2010-13). Night gap: slope +0.023 C/yr (p 0.011), no step -> slow drift, linear (rule 3b removes it).
NIR 2025 is 2.7 SD above the crop line (NDVI 0.8 SD): sensor suspect, 2025 only. Closed (user, Phase 3 prompt).

Phase 3 (histogram CNN, Gate 2): DONE 2026-12-10. Gate 2 = FAIL for the CNN alone (user, after STOP 2: the
stricter row decides; holdout 2014-25 = 2/8 cells, all years 3/8 would be GREY). Dev overstated it (7/8).
PHASE 4 MODELS (user decision): B2D = primary. ENS = secondary, clearly labelled (plain CNN + B2D average,
defined before the holdout; beat B2D in 8/8 cells on the holdout). B0, B1 = benchmarks. No best-per-cell
picking; CNN alone and CNN_L are not Phase 4 models.
- Step 0: README sensor result + "Phase 3 notes" (report 2025 separately). B1G (src/b1g.py, INFO, not in
  the bar; results/predictions/B1G.csv): B1 + rule-3b gridMET tmmx/tmmn months (last day + 2 < release).
  County OOS R2 AUG/SEP/OCT/NOV corn B1G 0.352/0.424/0.439/0.428 vs B1T 0.347/0.446/0.449/0.434 (B1
  0.284/0.438/0.468/0.454); soy B1G 0.104/0.323/0.359/0.352 vs B1T 0.148/0.392/0.405/0.396 (B1 0.197/
  0.329/0.355/0.348). Air temp explains LST's corn AUG gain, not its soy gain. B1G corn drifts like B1T
  (slope no-2012 -0.33..-0.71) and has bias +3.0..+3.8, mostly early folds (2008, 2010, 2014-15).
- Step 1: src/cnn.py (python -m src.cnn test: 13/13 PASS). Leakage 22/22 identical (2012/2018/2025, 2
  crops x reports), planted leak (rule 3b + scaling fitted on years <= Y) caught 22/22; rows = B2D in all
  140 folds; overfit 256 rows MSE 0.0044; 16,113 params; 0.98 s/epoch at corn NOV 2025 (17,478 rows, MPS);
  NaN fills 0.4-0.7% of cells.
- Step 2 (python -m src.cnn dev; results/05_dev_epoch_curve.csv, 05_dev_table.csv): E = 14 (mean val MSE
  0.633; the curve is noisy, near-ties at 45, 31, 11). Corn SEP 2008-13: CNN OOS R2 0.615 / RMSE 18.00 vs
  B2D 0.588 / 18.63, B1 0.519; beats B2D 3/6 yrs. Seed spread: single-seed OOS R2 0.413-0.637 (std 0.124).
  The spread is in each year's LEVEL (2012 mean error -27 vs +12 across seeds); within-year r is stable
  across seeds and above B2D in 5/6 years. No fix (pre-set rule: > 0.03 below B2D).
- Deviations (README, decided after dev, before holdout): 5 seeds (0-4); INFO model CNN_L = CNN - m(CNN)
  + m(B1) per crop x report x year (m = acre-weighted mean). Frozen: 32 bins, 16/32/32, Dropout 0.25, E = 14.
- Step 3 (python -m src.cnn full / finish): CNN.csv, ENS.csv (CNN+B2D)/2, CNN_L.csv; parts in
  results/predictions/CNN_parts, corn SEP weights in results/models/cnn_corn_SEP (*.pt). 595 min (laptop
  slept; ~75 min awake). Checks PASS: same rows as all 11 models, no NaN, CNN_L hand test, CNN_L r = CNN r
  (4e-16 in memory; CSVs keep 10 digits). Seed-level SD (label-free) NOT smaller in holdout in 5/8 cells.
- Step 4: notebooks/05_cnn.ipynb (~40 s; builder scripts/build_05.py), results/05_*.csv, figures/05_*.png.
  Gate 2: CNN RMSE < B2D in 3/8 cells all years (corn AUG, SEP, NOV), 2/8 holdout (corn SEP, NOV); soy
  never. Leakage 22/22 + leak caught. -> FAIL (see above).
  CNN OOS R2 corn .418/.564/.542/.531, soy .219/.430/.424/.431. ENS beats CNN and B2D in 8/8 cells (all
  years and holdout): corn .461/.574/.581/.557, soy .325/.488/.492/.483; national below bar 6/8.
  Dev overstated the CNN (7/8 cells on 2008-13). Ablation corn SEP: Jul/Aug 0.20/0.21 R2, b02 .065,
  LST_Day .056, NDVI .046, LST_Night 0. CNN drift slope no-2012 -0.17..+0.04. 2025: corn 0.88x typical,
  soy 1.1-1.2x (B2D similar).
- ENS tests (results/05_ens_tests.csv): beats B2D per year, holdout: corn 8/12, 12/12, 10/11, 11/12; soy
  8/12, 6/12, 7/11, 10/12 (soy SEP/OCT weak). CNN-B2D county error corr 0.80-0.86, similar error SDs ->
  averaging gains 0.7-7.3% RMSE. National: ENS loses only corn OCT (5.05 vs B2D 4.88) and NOV (5.61 vs B1 5.06).

Phase 4 (trading test): Step 3 DONE 2026-12-10, at STOP 2 (user reviews README "Phase 4 result"). VERDICT WEAK.
- STOP 1 decisions (user): no master rebuild (README limitation + knife-edge bound: 0/133 events, max shift
  0.08 bu/acre); roll rule approved; SEP-only futures vs ETF rows added; B_COND trade counts everywhere.
- Primary B2D_bc: 70/133 = 52.6%, bar 77, p 0.302; gross +29.0 / net +19.0 bp. Year-clustered: +31.1 bp,
  t 1.14, p 0.135 (12/18 yrs > 0); 2014-25 +10.0 bp p 0.379. ETF same sign (64/119 53.8%, net +8.2).
- Link 1 is the break: B2D_bc revision h 54.9% (73/133, p 0.149); 0.31 + 0.38 h predicts its return hit
  (52.4% vs 52.6%). B_COND h 69.6% (48/69) but returns 52.9% (n 68): public info is priced.
  ENS_bc 59.4% p 0.019 net +57.9 = INFO only (not pre-registered, ~10 signals). ORACLE_bc 63.9%.
  B0_bc 51.9% net +24.1. Production revisions change nothing (market link 69.7% vs 69.4% yield).
- Notebook notebooks/06_trading.ipynb (builder scripts/build_06.py; ~4 s); tables results/06_*.csv.
- Phase 4b (post-release drift, notebook 06 section 8, README subsection, results/06b_*.csv): signal =
  -sign(revision), entry release close. PRIMARY +5 futures: 26/66 = 39.4%, p 0.968, net -31.5 bp -> NO
  DRIFT (report day same events 71%, +144 bp; gives back -21 bp by +5, -111 by +10; ETF n 112 same way).
  Holding-window roll filter drops 71/140 at +5/+10 (all corn SEP, soy SEP/NOV, 17/18 soy JAN).
- Step 1-2 (STOP 1):
- Primary (pre-registered): B2D_bc return hit rate, futures, new roll rule, pooled corn+soy SEP/OCT/NOV/JAN
  2008-2025, one-sided binomial. n = 133 of 140 (7 dropped by the roll rule) -> bar 77 hits (57.9%).
  Hit = gross P&L > 0 (zero return = miss); net = gross - 10 bp. d_hat = 0 -> no trade.
- Step 0: Check 6 re-run = 95/137 (p 3.5e-6), identical.
- Step 1b roll timing (src/roll_timing.py, results/06_roll_*.csv): last trading day = last futures date
  before the 15th. |fut - ETF| spikes at +1 trading day (corn 68% of 75 expiries, soy 63% of 98) and at 0
  (28% / 17%); -10..-1 and +2..+3 at noise (1-12%). RULE: roll days = last trading day + 0, +1; drop an
  event iff its release day is a roll day. Drops 2008-2025: new 11 (traded 7: corn SEP 2, soy SEP 2,
  NOV 1, JAN 2) vs old 31 (corn SEP 9, soy SEP 9, AUG 6, JAN 6, NOV 1). Median |fut - ETF| on report
  day: new-rule drops 149 bp, old-rule-only drops 45, others 30.5. (Pitfall: np.busday_offset(15th, -1,
  roll="backward") is off by one when the 15th is a weekend.)
- Step 1 checks all PASS: ETF vs futures same sign 97.3% (142/146), r 0.92; yield x acres = production
  within 0.13%; 2012 = lowest G+E (corn 77 -> 22%, soy 65 -> 29%) and AUG -> SEP production cuts.
- Step 2: src/signals.py (python -m src.signals: 11 data checks + 12 tests PASS, incl. 1,124 look-ahead
  assertions on 176 rows and a planted leak caught). results/06_events.csv: 176 rows (140 traded + 36
  AUG INFO). B_COND: zero G+E change -> no trade (corn OCT 7/16, NOV 6/18; soy OCT 5, NOV 10): G+E is
  flat late season and Crop Progress stopped after 2025-09-28 (shutdown).

South America Gate 0 (2026-12-10, at STOP: user reviews README "South America Gate 0"). Code src/sa/.
- Q1 GO: data/raw/sa/wasde_vintages.csv = 200 WASDEs 2010-01..2026-11 (first print; ESMIS txt/xls since
  usda.gov CSVs give 403; xlrd added). Missing only never-published Oct 2013, Jan 2019, Oct 2025. 12/12 checks
  PASS (Jan 2026 Brazil soy 178.0, Dec 2025 175.0, Jan 2025 169.0 = Dec 2024; in-report last-month 1092/1092).
  Run: python -m src.sa.load_wasde [list|download|parse] (download ~10 min), python -m src.sa.gate0 (~5 s).
- Season year = crop in ground/harvest (Oct-Dec Y -> Y/Y+1, Jan-Sep -> (Y-1)/Y). Main sample DEC, FEB-JUL.
- Q2 (futures decide, Phase 4 roll rule): soy 46/80 = 57.5% p 0.109 GREY; corn 40/74 = 54.1% STOP; ETF
  51-52%. Link only when US ending stocks also changed (61%/60%); unchanged 48%/37%. Mean "against" return
  +30 bp (t p 0.013 soy). By the pre-set rule the idea closes (no crop GO); soy GREY = user's call.
- Q3: smoothing calls the SA revision sign 69% soy / 77% corn; Brazil up 66-67%; betting on them = 51% on
  report day (priced). Conab (c) skipped: no vintage series (PDF bulletins only).

## Open questions for the user
- South America Gate 0: soy is GREY (57.5%, p 0.11), corn STOP. Close the idea, or not?

## Later (outside Phase 2)
- Later (not Phase 4, user 2026-12-10; bound in README): rebuild master WITHOUT build_master's 10-year series filter (look-ahead in sample
  selection; the trend's 5-past-year rule is enough), then re-score all models. Noted in README.
- Phase 3: CNN input must follow rule 3b. Check it is not fingerprinting years from spring steps (B2
  did: Mar-May LST_Night = 2012). Report its error slope without 2012 (evaluate.bias_table).
- Target trend: actual corn anomaly rises +0.41 bu/acre/yr over 2008-2025, so the linear 1990+ county
  trend may lag recent yield growth. Revisit in Phase 4 (past-only fixes only).
- ORACLE floor (corn ~2.0 vs USDA NOV 1.87): try a past-only calibration from belt anomaly to national
  anomaly in Phase 4.
- Terra stopped new observations on 2026-12-01: MOD09A1 has no 2027 season. A live version needs VIIRS
  (e.g. VNP09H1) + a cross-sensor check. The 2003-2025 backtest is unaffected. In README future work.
- CNN level instability: the seed spread of the year level did not shrink in the holdout (5/8 cells larger).
  Idea: train the CNN on within-year demeaned targets (ranking only) and take the year level from another
  model (B1 or B2D), past-only.
- Long runs: caffeinate -i does NOT prevent sleep when the lid is closed (Phase 3 run: 595 min instead of
  ~75). Keep the lid open and the Mac on power.
- Phase 4: B0 got the JAN revision direction right 13/17. Also: roll-date fix, production revisions,
  hyperparameter search, CDL crop mask, past-only county means for XGBoost.
