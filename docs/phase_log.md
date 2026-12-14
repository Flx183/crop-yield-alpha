# crop-yield-alpha: phase-by-phase log

> Moved here unchanged from README.md on 2026-12-14 (the README is now a short summary). Paths are relative to the repo root.


Forecast US corn and soybean yields from free satellite imagery with a CNN, then test whether the forecast carries information before USDA crop reports and in grain futures.

> Status: Phases 1-4 done. Gate 2: FAIL for the CNN alone. Phase 4 (trading test, B2D primary): WEAK, a hit rate above 50% that is not significant. Phase 4b, South America Gate 0, Ideas 2 and 3: null or fail.
>
> **Trading search closed. Every trading test was null or weak.**

## Question

Can a satellite-based yield forecast, built only from public data, anticipate USDA yield estimates and their revisions, and does that edge show up in corn (ZC) and soybean (ZS) futures around report days?

## Plan

1. **Data**
   - Satellite: MODIS surface reflectance / NDVI and temperature (free, via Google Earth Engine), Sentinel-2 if finer detail is needed
   - Labels: county-level yields from USDA NASS Quick Stats
   - Masks: USDA Cropland Data Layer, so only corn/soy pixels are used
   - Reports: USDA WASDE / Crop Production yield estimates by release date
   - Prices: corn and soybean futures daily closes
2. **EDA**: how vegetation index curves line up with final yields, by state and year
3. **Baseline**: simple regression on season-to-date NDVI features
4. **CNN**: per-county image histograms (bands x time) into a small CNN, compared to baseline. Bands are converted to real units before binning (reflectance x0.0001, temperature x0.02 to Kelvin)
5. **Backtest**: forecast vs USDA estimate before each report, then futures returns around report days

All validation is out-of-sample by year, so no future season leaks into training.

## Repo layout

```
data/raw/         downloaded data (not committed)
data/processed/   cleaned tables and image arrays (not committed)
notebooks/        EDA and experiments
src/              reusable code
results/          figures and tables worth keeping
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
earthengine authenticate   # one time, needs a Google account
```

Put API keys (e.g. NASS Quick Stats) in a `.env` file. It is git-ignored.

## Known data issues

- **MCD12Q1 2025 land cover** in Earth Engine does not cover North America (its grid starts near 20°W; found Dec 2026). Satellite year 2025 uses the 2024 crop mask (`LAST_GOOD_MASK_YEAR` in `src/gee_export.py`).
- **MYD11A2 has no 2022-04-07 image**, so 2022 has 29 paired images instead of 30 and time step 4 of 2022 is missing for every band. Accepted, no fix.
- **MOD09A1 2022-10-16 has no data over the study area**: the image exists in Earth Engine, but every reflectance and StateQA pixel is masked (no data, not cloud: 0 pixels over Iowa vs about 580,000 on 2022-10-08 and 2022-10-24). All 11 state exports show 0 clear pixels that date, so time step 28 of 2022 is missing for the 7 reflectance bands and NDVI; temperature is fine. Accepted, no fix.
- **NASS county yield coverage shrinks over time**: across the 11 states, counties with a corn yield fall from 917 (2003) to 604 (2025); soy from 848 to 585. Dropouts are likely small producers, because NASS publishes a county only when enough farms respond.
- **QuickStats keeps only the latest national "YEAR" yield**: NASS revises it in later reports and with each 5-year census, so it is not the January Annual Summary value. It is stored as `LATEST` in `data/raw/usda_national.csv`; the January value as released is hand-entered in `data/manual/jan_yields.csv`.
- **Yahoo continuous futures (ZC=F, ZS=F) are not roll-adjusted**: the price jumps when Yahoo switches contracts around the 15th of a delivery month. Report events whose 1-day window touches a roll day (`is_near_roll` in `src/rolls.py`) are dropped in EDA. Phase 4 replaces that rule with measured roll days (`src/roll_timing.py`): a contract's last trading day and the next trading day; see Phase 4 result.
- **No October Crop Production report in 2013 and 2025** (government shutdowns), so those years have no OCT forecast and no OCT row in `data/manual/report_dates.csv`.
- **Sample selection looks ahead (accepted for Phase 2):** `src/build_master.py` keeps only county-crop series with at least 10 yield years in 2003-2025, so whether a county is in the sample depends on future years (not its values). It drops 132 of 1,869 series, 418 rows in the 2008-2025 test years (about 1.6%). Not rebuilt for Phase 4 (decided 2026-12-10): the bound in the Phase 4 result shows it cannot flip any primary trade. To fix later: rebuild master without this filter (the trend's 5-past-year rule is enough) and re-score all models.
- **`missing_share` covers the whole season:** the `missing_share <= 0.2` row filter also sees cloudy steps after a report's cutoff. It drops 4 master rows in total, so this is noted only.

## Gate 1 result (2026-12-09)

From the Phase 1 EDA notebooks (`notebooks/01_eda_yields.ipynb`, `02_eda_satellite.ipynb`, `03_eda_usda_revisions.ipynb`); the tables behind every number are in `results/`. Satellite checks use only master rows with `missing_share <= 0.2`, which drops 4 of 35,178 rows. Correlations are Pearson r, with Spearman r in brackets.

| Test | Pass | Fail | Got | Verdict |
|---|---|---|---|---|
| ndvi_8 vs corn anomaly, pooled r (better of raw / demeaned, say which) | r >= 0.3 and p < 0.05 | r < 0.15 | **County-demeaned** (`ndvi_8_anom`): r = 0.508 (0.436), p < 1e-300, n = 18,077 county-years. Raw `ndvi_8`: 0.257 (0.264) | PASS |
| same, within single years | positive in most years | positive in half or fewer | Positive in 23 of 23 years (Pearson and Spearman). Lowest: 2017, 0.14 (0.17) | PASS |
| within-year r, median (context) | – | – | 0.45 (0.45) | context |
| 2012 stands out | clear on map and histograms | not visible | **Map:** 91% of 836 corn counties below trend, mean −27.9%, the worst year. **Histograms, 2012 vs 2014:** July–August NDVI 0.72 vs 0.76 (Polk) and 0.77 vs 0.85 (Iroquois); 3.7–5.0 °C hotter by day | PASS |
| usable data | >= 80% county-years with missing_share <= 0.2 | < 60% | 98.85% of all 22,356 county-years; 99.98% of the 18,973 with a yield | PASS |
| market link (context only) | agreement > 50% | <= 50% | 95 of 137 report events (69.3%), one-sided binomial p = 3.5e-6. Corn 72%, soy 66%. 32 events near a contract roll and 7 with a zero revision dropped | PASS (context) |

Decision rule:
- First 4 pass -> PASS, go to Phase 2.
- Pooled r between 0.15 and 0.3 -> GREY ZONE.
- r < 0.15 or 2012 invisible -> STOP and look for a bug first.

**Decision: PASS.** All four tests pass, so the project goes to Phase 2.

Notes:
- **Future years in the county means:** the means used for demeaning (`ndvi_m_anom`) include future years, since they use every filtered year 2003-2025. That is fine for EDA only. Phase 2 must use past-only means (years before the forecast year).
- **Robustness of the pooled r:** it stays above 0.3 without 2012 (0.391 (0.382)), in the 233 counties present in all 23 years (0.560 (0.469)), and with `anomaly_pct` as the target (0.496 (0.426)). Within states it runs from 0.38 (ND) to 0.66 (IA).
- **Signal timing:** the per-step r first passes 0.3 on Jul 4 (step 15) and peaks on Jul 28 (step 18) at 0.507.

## Phase 2 result (2026-12-10)

Baselines and the scoring harness, from `notebooks/04_baselines.ipynb` (code: `src/features.py`, `src/evaluate.py`, `src/baselines.py`; tables in `results/04_*.csv`). Test years 2008-2025, expanding window: fold Y trains only on years before Y. A satellite step is used only if its 8-day window ended at least 5 days before the report's release, and the test year's step set is also applied to the training rows. Every model is scored on the same 130,233 county rows (a county needs 3+ past years). National forecasts weight counties by their latest acres before Y and are scored against the January Annual Summary as first released. JAN predictions are copies of NOV, since every step is usable at both in every year. OCT has 16 test years (no October report in 2013 and 2025).

| Model | What it is |
|---|---|
| B0 | anomaly 0: the past-only trend line |
| B1 | linear regression on monthly NDVI (Jun-Sep, usable steps only), rule 3b |
| B1T | B1 plus monthly LST day and night, rule 3b |
| B2 | XGBoost on flattened histograms (10 bands x 16 bins per step), all usable steps, raw values |
| B2D | the same XGBoost settings on steps from Jun 1 only, every column rule 3b |
| B1_v1, B1T_v1 | B1 and B1T under rule 3 (county demeaning only); kept for the record |
| ORACLE | actual county anomalies through the same national formula: the aggregation error floor |
| USDA | USDA's own national forecast in that report |

XGBoost settings are fixed, not tuned: 400 trees, depth 4, learning rate 0.03, subsample 0.8, colsample_bytree 0.3, min_child_weight 20.

**Rule 3b (features detrended like the target).** For fold Y, using training rows only, each feature gets a county mean and one pooled slope against year, b = sum(t_dm * x_dm) / sum(t_dm^2), where x_dm = x - county mean and t_dm = year - county mean year. The feature becomes x - county mean - b * (year - county mean year), for train and test rows. Why: raw NDVI rises about 0.003 per year, so under rule 3 (demeaning only) test-year NDVI sat above its past mean in 17 of 18 years, and B1 over-predicted corn by about 6 bu/acre (mean error +6.38 at SEP). **The v1 models stay in the tables because this bias was found after seeing test results. The fix is a rule (features detrended like the target), not a tuned number.**

### Phase 2 checkpoint

| Check | Pass | Fail | Got | Verdict |
|---|---|---|---|---|
| B1 county OOS R2, corn SEP/OCT/NOV/JAN | > 0 at all 4 | <= 0 at any | 0.438 / 0.468 / 0.454 / 0.454 | PASS |
| B1 beats B0, corn SEP+ | most years, binomial p < 0.05 | half or fewer | SEP 17/18 (p = 7e-5), OCT 15/16 (p = 3e-4), NOV 17/18 (p = 7e-5), JAN = NOV | PASS |
| B1 county OOS R2, soy SEP/OCT/NOV/JAN | > 0 at all 4 | <= 0 at any | 0.329 / 0.355 / 0.348 / 0.348 | PASS |
| Leakage test | exact match | any mismatch | 112 of 112 fits identical on full data vs data with every year >= Y deleted (B1, B1T, B1_v1, B1T_v1; 2 crops; every report of 2012, 2018, 2025). A planted leak is caught in 20 of 20 under both rules | PASS |
| B1T vs B1, B2 vs B1 | info | info | **B1T** (county OOS R2, AUG/SEP/OCT/NOV): corn 0.347 / 0.446 / 0.449 / 0.434 vs B1 0.284 / 0.438 / 0.468 / 0.454; soy 0.148 / 0.392 / 0.405 / 0.396 vs 0.197 / 0.329 / 0.355 / 0.348. LST helps corn early and soy from SEP. **B2** is below B1 everywhere (corn 0.133-0.173, soy 0.159-0.286) and beats B1 in only 2-8 of 16-18 years. **B2D** is best everywhere (corn 0.404 / 0.505 / 0.548 / 0.498, soy 0.280 / 0.439 / 0.448 / 0.443) and beats B1 in 11-14 of 16-18 years | info |
| National: best model vs USDA, per month | info | info | National RMSE (bu/acre), best model vs USDA. Corn: AUG 8.36 (B2D) vs 4.92, SEP 5.85 (B1) vs 3.84, OCT 4.88 (B2D) vs 3.04, NOV 5.06 (B1) vs 1.87. Soy: AUG 1.83 (B2D) vs 1.85, SEP 1.96 (B2D) vs 1.59, OCT 1.90 (B1T) vs 1.14, NOV 2.00 (B2D) vs 0.48. No model is closer than USDA in most years; the best is soy AUG, B2 and B2D in 9/18. JAN is n/a (USDA's January number is the truth) | info |
| ORACLE national RMSE | info | info | corn 2.03-2.08, soy 0.60-0.61 bu/acre. That is above USDA's NOV for corn (1.87): perfect county anomalies, aggregated our way, still miss by about 2 bu/acre | info |

Decision rule: the first 4 pass -> PASS, go to Phase 3 (CNN). B1 OOS R2 <= 0 everywhere -> STOP and look for a bug (cutoff alignment, sign, join keys) first.

**Decision: PASS.** All four tests pass, so the project goes to Phase 3.

**Post-hoc fix (2026-12-14):** build_04 lists Phase 2 models only, so re-runs no longer pick up later models. Tracked results unchanged.

### CNN bar (`results/04_cnn_bar.csv`)

Two columns per crop x report, and the CNN must beat both (Gate 2, Phase 3). County: the best baseline by county RMSE among B0, B1, B1T, B2 and B2D (the v1 models are left out as biased); B2D wins every cell. National: the model with the lowest national RMSE among all models except ORACLE and USDA.

| Crop | Report | Best county model | County RMSE (bu/acre) | County OOS R2 | Best national model | National RMSE (bu/acre) |
|---|---|---|---|---|---|---|
| corn | AUG | B2D | 18.70 | 0.404 | B2D | 8.36 |
| corn | SEP | B2D | 17.05 | 0.505 | B1 | 5.85 |
| corn | OCT | B2D | 16.58 | 0.548 | B2D | 4.88 |
| corn | NOV | B2D | 17.17 | 0.498 | B1 | 5.06 |
| corn | JAN | B2D | 17.17 | 0.498 | B1 | 5.06 |
| soy | AUG | B2D | 5.68 | 0.280 | B2D | 1.83 |
| soy | SEP | B2D | 5.01 | 0.439 | B2D | 1.96 |
| soy | OCT | B2D | 4.98 | 0.448 | B1T | 1.90 |
| soy | NOV | B2D | 4.99 | 0.443 | B2D | 2.00 |
| soy | JAN | B2D | 4.99 | 0.443 | B2D | 2.00 |

### Bias, rule 3 vs rule 3b

Mean county error, pred - actual (bu/acre):

| Crop | Report | B0 | B1_v1 | B1T_v1 | B1 | B1T | B2 | B2D |
|---|---|---|---|---|---|---|---|---|
| corn | AUG | -0.18 | +4.59 | +3.44 | +1.59 | +2.50 | +4.10 | -0.62 |
| corn | SEP | -0.18 | +6.38 | +4.67 | +0.34 | +1.54 | +5.19 | -0.96 |
| corn | OCT | +0.31 | +6.55 | +5.11 | +0.10 | +1.37 | +6.03 | -0.65 |
| corn | NOV | -0.18 | +6.24 | +5.30 | +0.26 | +2.06 | +4.89 | -1.29 |
| soy | AUG | -1.13 | +0.07 | +0.44 | -0.18 | -0.37 | +0.52 | +0.18 |
| soy | SEP | -1.13 | +0.94 | +1.22 | -0.69 | -0.77 | +1.06 | -0.13 |
| soy | OCT | -1.14 | +0.85 | +1.34 | -0.89 | -0.75 | +1.24 | -0.04 |
| soy | NOV | -1.13 | +0.90 | +1.20 | -0.71 | -0.75 | +1.07 | +0.02 |

Rule 3b moves county OOS R2 for corn B1 from 0.230 / 0.342 / 0.378 / 0.364 (v1) to 0.284 / 0.438 / 0.468 / 0.454, and B1 beats B1_v1 in 12-14 years of 16-18 for corn. For B1T it changes little (corn 0.353 / 0.415 / 0.412 / 0.402 for v1; B1T beats B1T_v1 in 9-10 years). `results/04_bias.csv` also has the slope of each year's mean error against the test year, with and without 2012.

Notes:
- **B1T still drifts in corn.** Its yearly mean error falls 0.59-0.80 bu/acre per year without 2012 (B1: -0.04 to -0.33; B2D: -0.03 to +0.19). The cause is LST_Day. Under rule 3b, the Jun-Aug LST_Day features of the test year still rise about 0.05 °C per year. With negative coefficients, that lowers the mean corn prediction by about 0.34 bu/acre per year (corn SEP folds). The NDVI features no longer drift (test-year means move 0.0014 per year or less). It is left as is: B1T is in neither the checkpoint nor the CNN bar, and it is not tuned after seeing results.
  **Sensor check (2026-12-10, `src/sensor_check.py`, `results/sensor_*`): weather, not orbit drift.** Raw Jun-Aug LST_Day minus gridMET air temperature (tmmx) has no slope over 2003-2021 (p = 0.52) and no step after Aqua's 2021 orbit change (p = 0.28). It does move in a U-shape (high 2003-07, low 2010-13, high again 2020-23), which a linear past-only detrend cannot follow: that is B1T's drift. The night gap rises slowly (+0.023 °C/yr, p = 0.011) with no step, a linear drift that rule 3b removes. B1G (B1 plus gridMET air temperature, Phase 3 Step 0) drifts about as much as B1T for corn (slope without 2012 -0.33 to -0.71 vs -0.59 to -0.80 bu/acre/yr), so a drift this size comes with temperature that has no sensor in it. Separately, 2025 NIR (b02) is +2.75 SD off its usual relation with the corn anomaly while NDVI is normal: possibly a Terra sun-angle effect, not proven.
- **B2 fingerprints 2012.** Its top corn SEP features are March-May LST_Night bins that are used only in folds 2013 and later, so the trees learn "a spring like 2012" and not crop condition. B2D drops the spring steps. Its top corn SEP features are late-July to August red, near-infrared and shortwave-infrared reflectance and NDVI, used in all 18 folds. B2D beats B2 in 13-17 years of 16-18 at every crop x report. B2D's 140 fits took 29 minutes.
- **NOV below OCT is mostly a year-set effect.** On the same 16 years, B2D corn NOV OOS R2 is 0.539 vs OCT 0.548 (pooled NOV 0.498 includes 2013 and 2025). B1 is 0.469 vs 0.468.
- **Without 2012**, every satellite model stays above 0: corn B1 0.310 / 0.345 / 0.336 at SEP / OCT / NOV, B2D 0.363 / 0.412 / 0.357 (`results/04_county_scoreboard_no2012.csv`).
- **Direction preview (info, the trading test is Phase 4).** This compares sign(national forecast - USDA's previous report) with the sign of USDA's next revision. B1 is right in 11/18 (corn SEP) and 11/17 (soy SEP); ORACLE in 15/18 and 12/17. B0 (the trend line) gets the JAN revision right in 13 of 17 years for both crops. The counts include the NOV 2013 and 2025 events, which are compared with SEP because there was no October report; they are marked in `results/04_direction_events.csv`.
- The leakage test covers the linear models. B2 and B2D use the same `fold_rows` and `detrend_past`, so they get the same past-only rows and county statistics.

### Known weak spots, carried to Phase 4

1. **Roll filter.** Yahoo's continuous futures are not roll-adjusted, so Gate 1 dropped 32 of 176 report events near a contract roll. Phase 4 needs the roll-date fix, using prices of one contract across each event, so that it doesn't have to drop events.
2. **Production vs yield.** Markets trade production (yield x harvested area), and USDA reports revise area too. Everything so far uses yield only.
3. **Revision as consensus proxy.** Gate 1 used USDA's revision from its previous report as a stand-in for the market's surprise. The trade's expectation just before a report is not in the data.
4. **National accuracy: addressed.** The county models, aggregated, land at 4.9-8.4 bu/acre national RMSE for corn (best per month) vs USDA's 1.9-4.9. For soy they land at 1.8-2.0 vs 0.5-1.9, matching USDA only at AUG. ORACLE (perfect county anomalies) sets an aggregation floor of about 2.0-2.1 (corn) and 0.6 (soy) bu/acre, which is above USDA's corn NOV error.

## Phase 3 notes

- The CNN uses B2D's inputs (steps from June 1, rule 3b on every histogram cell, 32 bins) with the same folds, rows and predictions format, so the Phase 2 scoring applies unchanged.
- Check that it is not fingerprinting years (B2 did, from spring night LST), and report its error slope without 2012 (`evaluate.bias_table`).
- **Report 2025 separately.** Its NIR is off its usual relation with yield (sensor suspect), so a good or bad 2025 may say more about the input than about the model.

## Deviations from the Phase 3 plan (2026-12-10)

Both were decided after the dev run (corn SEP, 2008-2013) and before any holdout (2014-2025) run.

1. **Seeds: 5 instead of 3 (seeds 0-4).** On dev, single-seed OOS R2 ranged from 0.413 to 0.637 (std 0.124), and the noise sits in each year's level (2012 mean error -27 vs +12 bu/acre across seeds), not in the county ranking. More seeds only reduce averaging noise; they cannot be tuned to the holdout. Everything else stays frozen: E = 14, the architecture, the preprocessing.
2. **New INFO model CNN_L, defined before the holdout (no fitting, no training).** Per crop x report x test year, with m(model) = the acre-weighted mean prediction over that year's rows (`weight_acres`, past-only): CNN_L = CNN - m(CNN) + m(B1). It keeps the CNN's county ranking and takes the year level from B1 (the best national model at corn SEP and NOV). Gate 2's verdict stays on CNN; CNN_L and ENS are Phase 4 candidates only.

## Gate 2 result (2026-12-10)

From `notebooks/05_cnn.ipynb` (code: `src/cnn.py`; tables in `results/05_*.csv`). The CNN uses the design frozen after the dev run (E = 14, 5 seeds, see Deviations). Every model is scored on the same 130,233 county rows. Holdout = 2014-2025, run once.

| Check | Pass | Fail | Got |
|---|---|---|---|
| CNN county RMSE below B2D, 8 cells (corn, soy x AUG, SEP, OCT, NOV), all years | >= 6 of 8, incl. corn SEP and OCT | <= 2 of 8 | **3 of 8** (corn AUG, SEP, NOV); corn OCT 16.68 vs 16.58; every soy cell above B2D |
| Same, holdout 2014-2025 | >= 6 of 8 | <= 2 of 8 | **2 of 8** (corn SEP, NOV) |
| Leakage test (CNN tensors) + planted-leak control | exact match, leak caught | any mismatch | 22/22 identical (2012, 2018, 2025; 2 crops x reports); planted leak caught 22/22 |
| CNN beats B2D in k of n years, corn SEP (binomial p) | info | info | 12/18 (p = 0.12); holdout 8/12 (p = 0.19) |
| National: CNN vs the bar's national column, per cell | info | info | CNN below the bar in 2 of 8 (corn AUG 7.51 vs 8.36, corn SEP 5.26 vs 5.85) |
| ENS vs CNN and B2D | info | info | ENS has a lower county RMSE than both CNN and B2D in **all 8 cells**, all years and holdout (it is the lowest of all models in 8/8 on all years and 7/8 on the holdout, where CNN_L is lower at corn OCT). County OOS R2 corn 0.461 / 0.574 / 0.581 / 0.557, soy 0.325 / 0.488 / 0.492 / 0.483; beats B2D in 11-17 of 16-18 years (corn SEP 17/18). Nationally ENS is below the bar in 6 of 8 (not corn OCT and NOV, see below) |
| CNN 2025 error vs its typical year | info | info | corn 0.87-0.89x its median year (one of its best years); soy 1.09-1.17x, with B2D just as high in soy 2025 |

**Gate 2: FAIL (holdout 2/8; all years 3/8 would be GREY). The CNN alone did not beat XGBoost on detrended histograms. Dev years overstated it (7/8 on 2008-2013).** The verdict rule did not say which cell-count row counts, so the stricter one decides (decided 2026-12-10, after STOP 2): the 2014-2025 holdout was the untouched test. On the holdout the CNN's gain is limited to corn SEP and NOV; it lost to B2D at every soy report, all years and holdout.

**Phase 4 models (decided 2026-12-10).** Following the FAIL rule, Phase 4 uses the baselines: **B2D is the primary model.** **ENS** (the plain CNN + B2D average, defined before the holdout run) goes in as a **secondary model**, clearly labelled, because it beat B2D in 8 of 8 cells on the holdout. **B0 and B1** stay as benchmarks. No best-per-cell picking. The CNN alone and CNN_L are not Phase 4 models.

### ENS: the tests it needs as a Phase 4 model

ENS beats B2D in k of n years (per-year county RMSE, one-sided binomial p), and the correlation between CNN and B2D county errors (pooled per cell). Source: `results/05_ens_tests.csv`.

| Crop | Report | ENS vs B2D, all years | ENS vs B2D, holdout | Error corr. CNN vs B2D, all / holdout | County RMSE ENS vs B2D, holdout |
|---|---|---|---|---|---|
| corn | AUG | 12/18 (p = 0.12) | 8/12 (p = 0.19) | 0.84 / 0.82 | 16.50 vs 17.05 |
| corn | SEP | 17/18 (p < 0.001) | 12/12 (p < 0.001) | 0.83 / 0.84 | 15.21 vs 16.10 |
| corn | OCT | 14/16 (p = 0.002) | 10/11 (p = 0.006) | 0.84 / 0.81 | 15.59 vs 16.24 |
| corn | NOV | 14/18 (p = 0.015) | 11/12 (p = 0.003) | 0.83 / 0.85 | 15.47 vs 16.28 |
| soy | AUG | 12/18 (p = 0.12) | 8/12 (p = 0.19) | 0.80 / 0.85 | 5.42 vs 5.49 |
| soy | SEP | 11/18 (p = 0.24) | 6/12 (p = 0.61) | 0.81 / 0.85 | 4.77 vs 4.87 |
| soy | OCT | 11/16 (p = 0.11) | 7/11 (p = 0.27) | 0.81 / 0.86 | 4.69 vs 4.72 |
| soy | NOV | 15/18 (p = 0.004) | 10/12 (p = 0.019) | 0.85 / 0.86 | 4.61 vs 4.75 |

- **Why ENS wins:** CNN and B2D errors have about the same size (pooled SDs within 1.0 bu/acre of each other for corn and 0.3 for soy, per cell) and correlate 0.80-0.86, not 1. Averaging two equally good forecasts with correlation r cuts the error SD by the factor sqrt((1 + r) / 2), about 0.96 at r = 0.83. ENS's RMSE gain over B2D is 0.7-7.3% per cell (smallest for soy on the holdout, largest for corn SEP).
- **The year-by-year wins are strong for corn SEP, OCT and NOV and for soy NOV, and weak elsewhere.** On the holdout, soy SEP is 6/12 and soy OCT 7/11, so the pooled soy gain there is small and not consistent across years.
- **National cells ENS does not win (all years, national RMSE in bu/acre):** corn OCT, ENS 5.05 vs the bar's 4.88 (B2D); corn NOV, ENS 5.61 vs the bar's 5.06 (B1). USDA is at 3.04 and 1.87 in those cells.

County scoreboard (OOS R2, AUG / SEP / OCT / NOV):

| | CNN | ENS | CNN_L | B2D | B1 |
|---|---|---|---|---|---|
| corn, all years | 0.418 / 0.564 / 0.542 / 0.531 | 0.461 / 0.574 / 0.581 / 0.557 | 0.325 / 0.542 / 0.571 / 0.551 | 0.404 / 0.505 / 0.548 / 0.498 | 0.284 / 0.438 / 0.468 / 0.454 |
| corn, holdout | 0.307 / 0.451 / 0.405 / 0.433 | 0.388 / 0.480 / 0.468 / 0.462 | 0.298 / 0.454 / 0.477 / 0.461 | 0.346 / 0.417 / 0.422 / 0.404 | 0.234 / 0.352 / 0.379 / 0.368 |
| soy, all years | 0.219 / 0.430 / 0.424 / 0.431 | 0.325 / 0.488 / 0.492 / 0.483 | 0.181 / 0.424 / 0.431 / 0.444 | 0.280 / 0.439 / 0.448 / 0.443 | 0.197 / 0.329 / 0.355 / 0.348 |
| soy, holdout | 0.231 / 0.413 / 0.415 / 0.456 | 0.333 / 0.483 / 0.500 / 0.517 | 0.228 / 0.400 / 0.412 / 0.428 | 0.316 / 0.461 / 0.493 / 0.488 | 0.229 / 0.321 / 0.341 / 0.345 |

Notes:
- **Dev did not carry over to the holdout.** On dev (2008-2013) the CNN beat B2D in 7 of 8 cells. On the holdout it beat B2D in 2. Dev results were used only to pick E and the seed count, and they overstated the CNN.
- **The CNN ranks counties better than it sets each year's level.** Its median within-year r is above B2D's in 6 of 8 cells, all but the AUG ones (corn SEP 0.633 vs 0.573). Its county RMSE is not, because each year's level is noisy. Seed agreement on the level (label-free, SD across 5 seeds of the acre-weighted mean prediction) did **not** shrink in the holdout as expected: the median SD was smaller only in corn SEP (8.8 to 7.4), corn NOV (12.5 to 8.3) and soy NOV, and larger in the other 5 cells (`results/05_seed_level_sd.csv`).
- **CNN_L** (the CNN's ranking with B1's year level; INFO) helps corn OCT and NOV (holdout OOS R2 0.477 and 0.461 vs the CNN's 0.405 and 0.433). By construction its national forecast is identical to B1's.
- **Bias and drift:** the CNN's mean county error is +2.1 bu/acre for corn AUG and between -1.0 and +0.3 elsewhere. Its error slope without 2012 is between -0.17 and +0.04 bu/acre per year, so it does not drift the way B1T does.
- **What the CNN uses (corn SEP, inputs set to "on trend"):** July and August steps carry the signal (OOS R2 lost 0.20 and 0.21; June 0.03). By band: NIR b02 0.065, LST_Day 0.056, NDVI 0.046, the other reflectance bands 0.006-0.028, LST_Night 0.000. That is the expected pattern: no odd band dominates, and SEP has no September steps.
- **Direction preview (INFO, multiple comparisons):** the CNN gets corn SEP right in 14/18 (p = 0.015) and soy JAN in 14/17 (p = 0.006); elsewhere it is not significant.
- The full run took 595 minutes instead of about 75, because the laptop slept during the run (the results are not affected).

## Phase 4 result (2026-12-10)

From `notebooks/06_trading.ipynb` (code: `src/signals.py`, `src/roll_timing.py`, loaders `src/load_etf.py`, `src/load_production.py`, `src/load_condition.py`; tables in `results/06_*.csv`, figures `results/figures/06_*.png`). Can the national forecast predict the **direction** of USDA's next yield revision, and does that make money on report day?

**Signal:** d_hat = sign(nat_pred - F_prev), where F_prev is USDA's previous report (JAN uses NOV; NOV 2013 and 2025 use SEP). **Trade** against the predicted yield move: d_hat = +1 (USDA will raise yield) means short, from the close the day before the release to the release-day close. A trade is a hit if gross P&L > 0. Net = gross - 10 bp round trip. **Past-only bias correction (bc):** subtract the model's mean national error (vs the January final) over earlier test years, same crop and report, with 3+ years needed (else 0). **Pre-registered primary test (the only test, everything else is INFO):** B2D_bc, futures returns with the new roll rule, pooled over corn + soy and SEP/OCT/NOV/JAN 2008-2025, one-sided binomial test of the return hit rate vs 50%.

| Test | Pass | Fail | Got |
|---|---|---|---|
| Primary: B2D_bc return hit rate, pooled (binomial, one-sided) | p < 0.05 | hit rate <= 50% | **70 / 133 = 52.6%** (bar 77 = 57.9%), p = 0.302 |
| Year-clustered mean net P&L > 0 (t-test across years) | p < 0.05 | mean <= 0 | mean of 18 year means +31.1 bp (SD 115.7), t = 1.14, p = 0.135; 12 of 18 years positive |
| Net P&L per trade after 0.10% cost | > 0 | <= 0 | +19.0 bp (gross +29.0 bp) |
| Same sign with ETF returns | yes | no | yes: ETF (2010+) 64 / 119 = 53.8%, net +8.2 bp |
| Beats B0 and B_COND hit rate | info | info | barely: B2D_bc 52.6% (n 133) vs B0_bc 51.9% (n 133), B_COND 52.9% (n 68 trades) |
| ENS_bc (secondary) | info | info | 79 / 133 = 59.4%, p = 0.019, net +57.9 bp |

**Verdict: WEAK.** The hit rate is above 50% but far from significant (70 hits against a bar of 77), and the year-clustered test is not significant either (p = 0.135; holdout years 2014-2025 alone: +10.0 bp, p = 0.379). Net P&L per trade is positive, but it comes with no significant edge. It rests on a few large report days, and B0 (the trend line alone) earns about as much. **This is not a tradable signal.**

**The revision is only a proxy for the market surprise.** What the trade expected just before each report (analyst consensus) is not in our data, so "USDA will raise its number" is not the same as "USDA will beat expectations".

### Section 1: the primary test, alone

| n | hits | hit rate | bar (p < 0.05) | one-sided p | mean gross P&L | mean net P&L |
|---|---|---|---|---|---|---|
| 133 | 70 | 52.6% | 77 (57.9%) | 0.302 | +29.0 bp | +19.0 bp |

There are 140 traded events (2 crops x 18 years x 4 reports, minus no October report in 2013 and 2025). The new roll rule drops 7, leaving 133. In 2008-2010 bc is 0 (fewer than 3 past years), so the primary signal equals the raw one there.

### Where the chain breaks: link 1

| Signal | Revision hit rate h (n) | Expected return hit 0.31 + 0.38 h | Actual return hit rate (n trades) |
|---|---|---|---|
| B2D_bc (primary) | 56.3% (126) | 52.4% | 52.6% (133) |
| ENS_bc | 62.7% (126) | 54.8% | 59.4% (133) |
| B1_bc | 58.7% (126) | 53.3% | 55.6% (133) |
| B0_bc | 49.2% (126) | 49.7% | 51.9% (133) |
| B_COND | 67.2% (64) | 56.5% | 52.9% (68) |
| ORACLE_bc (ceiling, not tradable) | 75.4% (126) | 59.7% | 63.9% (133) |

h is computed on the primary sample, excluding zero revisions. Over every traded event with a nonzero revision (`results/06_link1.csv`), B2D_bc calls USDA's revision direction in 73 of 133 (54.9%, p = 0.149): SEP 63%, OCT 47%, NOV 44%, JAN 65%. The market link still holds in this sample (futures move against the yield revision in 69.4% of events, 2012-2025), and B2D's return hit rate is just what its h predicts. So the weak link is link 1: **B2D does not call USDA's revision well enough.** Even ORACLE (perfect county anomalies) reaches only 75% on link 1 and 64% on returns.

Per report (return hit rate, mean net bp): B2D_bc SEP 17/32 (+15), OCT 14/32 (+16), NOV 18/35 (-7), JAN 21/34 (+52); corn 36/68 (+7), soy 34/65 (+31). See `results/06_link2.csv`.

### Notes

- **Public crop conditions call the revision better but are already priced.** B_COND calls USDA's revision direction in 48 of 69 events (69.6%, p = 0.001), better than any satellite model, but wins only 52.9% of its 68 trades. On the 68 primary events where both B_COND and B2D_bc trade, they agree on 41 (both 22/41 on returns). On the 27 where they disagree, B_COND is right about the revision 17 times and B2D_bc 10 times; on returns it is 14 vs 13. B_COND makes no trade when the % Good + Excellent rating is unchanged, which is common late in the season (corn OCT 7 of 16 events, soy NOV 10 of 18). Its trade count is next to every hit rate in the tables.
- **ENS_bc is the best tradable signal (59.4%, p = 0.019), but it is INFO.** It was not the pre-registered test, it is one of about ten signals compared, and the result was seen before any rule chose it. Treat it as a hypothesis that needs a new out-of-sample test, not as a finding.
- **Bias correction barely matters for B2D** (raw and bc both 70/133). For B1 and ENS it slightly lowers the return hit rate (B1 58.6% raw vs 55.6% bc; ENS 60.9% vs 59.4%).
- **Cumulative net P&L** (`results/figures/06_cumulative_pnl.png`, simple sum of per-trade returns): B2D_bc +25.3%, B0_bc +32.0%, B_COND +16.4% over 2008-2025. The big steps are a few large report days (2008, 2010-2011, 2020).

### Robustness (`results/06_robustness_*.csv`)

| Variant | B2D_bc hits / n | hit rate | mean net bp |
|---|---|---|---|
| Primary: futures, new roll rule | 70 / 133 | 52.6% | +19.0 |
| Futures, ETF years, new roll rule | 61 / 114 | 53.5% | +8.4 |
| ETF, same 114 events | 62 / 114 | 54.4% | +10.4 |
| ETF, every event with ETF data | 64 / 119 | 53.8% | +8.2 |
| Futures, old roll rule (+-2 days of the 15th) | 61 / 115 | 53.0% | +21.3 |
| Futures, no roll filter | 73 / 140 | 52.1% | +6.6 |
| SEP only: futures, ETF years, new roll rule | 16 / 28 | 57.1% | +26.3 |
| SEP only: ETF, same 28 events | 16 / 28 | 57.1% | +24.3 |
| SEP only: ETF, every SEP with ETF data | 16 / 30 | 53.3% | +13.1 |

- **Roll rule (new, approved at STOP 1).** Yahoo's continuous contract switches on a contract's last trading day or the next trading day. Measured against the ETFs (2011-2025 corn, 2012-2025 soy), |futures return - ETF return| spikes at +1 trading day in 68% of corn and 63% of soy expiries, and on the last trading day in 28% / 17%. Every other day from -10 to +3 is at the noise level (1-12%). An event is dropped only if its release day is one of those two days: 7 of 140 traded events (corn SEP 2, soy SEP 2, NOV 1, JAN 2), vs 25 under the old rule. **ETF evidence:** on the report days the new rule drops, the median futures-ETF gap is 149 bp, vs 45 bp on events only the old rule dropped and 30 bp on untouched events.
- **ETF vs futures:** same report-day sign in 97.3% of events (142/146), r = 0.92. The result does not depend on the price series.
- **SEP events trade the expiring September contract**, which a real trader would not hold, since new-crop news trades in Dec corn and Nov soy. The ETF holds later contracts and gives the same SEP hit rate on the same 28 events (57.1%), so this does not change the picture.
- **Production instead of yield (weak spot 2), SEP/OCT/NOV 2012-2025.** QuickStats has monthly production forecasts only from 2012, and no first-release JAN value, so JAN is left out. The production revision points the other way from the yield revision in only 5 of 73 events. The market moves against the production revision about as often as against the yield revision (53/76 = 69.7% vs 50/72 = 69.4%). B2D_bc calls the production revision direction in 45/77 (58.4%) vs the yield revision in 42/73 (57.5%). Weak spot 2 does not explain the weak result.
- **Limitation: master's 10-year series filter (not rebuilt, decided at STOP 1).** In the test years the filter drops 418 county-years. Their acre share is at most 0.83% per crop and year (soy 2021; corn at most 0.14%), so the worst-case national shift (share x 10 bu/acre) is at most 0.08 bu/acre. A primary event is "knife-edge" if |nat_pred_bc - F_prev| is below its crop-year's shift. **0 of 133 events are knife-edge (under 5%), so this limitation cannot change the verdict** (`results/06_knife_edge.csv`).

### Phase 4b: trading public USDA news after release (2026-12-10)

Does the price keep drifting the way USDA's revision points once the number is public, an under-reaction a trader could follow? Notebook 06, section 8 (`src/signals.py`; `results/06b_*.csv`, `results/figures/06b_event_path.png`). **Signal** = -sign(F_r - F_prev): USDA cut yield means buy, raised means sell, zero revision means no trade. **Entry** = release-day close. **Primary (pre-registered):** exit 5 trading days later, futures, pooled corn + soy, SEP/OCT/NOV/JAN 2008-2025, one-sided binomial. Futures events are dropped if the release day is a roll day or a roll day falls inside the holding window.

| Test | n | Hit rate | One-sided p | Mean gross / net (bp) | Year-clustered t (p) |
|---|---|---|---|---|---|
| **Primary: futures, release close -> +5** | 66 | **39.4%** (26; bar 41) | 0.968 | -21.5 / -31.5 | -1.41 (0.912) |
| Report day, same 66 events (previous close -> release close) | 66 | 71.2% | < 0.001 | +143.8 / +133.8 | 5.78 (< 0.001) |
| INFO: futures, +1 | 109 | 48.6% | 0.649 | -11.7 / -21.7 | -1.40 (0.911) |
| INFO: futures, +10 | 66 | 34.8% | 0.995 | -110.6 / -120.6 | -2.33 (0.984) |
| INFO: futures +5, corn / soy | 50 / 16 | 44.0% / 25.0% | 0.839 / 0.989 | -8.6 / -103.2 net | |
| INFO: ETF, every event with ETF data, +1 / +5 / +10 | 112 | 50.9% / 45.5% / 35.7% | 0.46 / 0.85 / 0.999 | net -16.1 / -42.7 / -102.8 | -1.43 / -3.06 / -2.75 |

**Result: no post-release drift.** The primary hit rate is below 50%, so the drift hypothesis fails (p = 0.968). The whole move happens at release: on the same events the report-day return goes USDA's way 71% of the time, +144 bp on average. After that the price gives some of it back: -21 bp by day +5 and -111 bp by day +10 (futures). The ETF shows the same thing on 112 events. Public USDA numbers are priced on release day, and holding them for a week loses money after costs. The reversal (a hit rate below 50%) was not the pre-registered hypothesis, so it is not claimed as a finding. As a two-sided INFO number, 26 of 66 has a lower-tail p of 0.054.

- **The holding-window roll filter removes half the futures events at +5 and +10** (71 of 140: every corn SEP, soy SEP and soy NOV event and 17 of 18 soy JAN, since those releases fall within a week of a contract expiry). The futures primary is therefore mostly corn OCT/NOV/JAN and soy OCT. The ETF rows have no roll jumps and cover all 112 events with ETF data (2010+), and they point the same way.
- **Event path** (`06b_event_path.png`, 66 futures events with no roll day from day -1 to +10): USDA cuts average +1.31% at the release close, peak near +1.6% at days 2 and 5, and end at +0.44% at day +10. Raises average -1.58% at release and are back to -0.24% by day +10.

## South America Gate 0 (2026-12-10)

New idea after Phase 4: in the US our signal cannot call USDA's revisions because USDA has field surveys. In South America USDA is weaker (Irwin, Isengildina Massa, Karali, *Food Policy*: WASDE Brazil/Argentina forecasts beat last year's crop only from about Jan-Feb, Brazil is underestimated, and revisions are positively correlated). This gate is a market check with free data, done before any satellite work. Code: `src/sa/load_wasde.py` (vintages) and `src/sa/gate0.py` (Q1-Q3). Tables: `results/sa0_*.csv`. Figure: `results/figures/sa0_scatter.png`.

| Question | Go | Stop | Got |
|---|---|---|---|
| Q1 data | 2010+ vintages for both countries and crops | large gaps | **GO.** All 200 WASDEs Jan 2010 - Nov 2026, Brazil + Argentina, corn + soy, first print. Missing: only the 3 releases that were never published (Oct 2013, Jan 2019, Oct 2025 shutdowns). |
| Q2 market link, soy | price moves against the revision > 60%, p < 0.05 | <= 55% | **GREY.** Futures 46/80 = 57.5%, p 0.109. ETF 37/72 = 51.4%, p 0.453. |
| Q2 market link, corn | same | same | **STOP.** Futures 40/74 = 54.1%, p 0.281. ETF 38/73 = 52.1%, p 0.408. |
| Q3 public predictability | info | info | Smoothing calls the sign of the next South America revision in 69% (soy) and 77% (corn) of cases. Brazil is revised up 66-67% of the time. Betting on those predicted revisions wins on report day only 51% of the time. |

**Verdict: STOP (closed by the user, 2026-12-10).** Even perfect foresight of USDA's South America revisions would win at most 57.5% (the soy futures follow rate), below the bar; ETF 51.4%; the link appears only on reports that also change US numbers. Soy was GREY by the table (57.5% is between 55% and 60%), corn STOP; no crop reached Go, so the idea closes. On report days with US ending stocks unchanged the soy link is 11/23 = 47.8%.

### Q1: vintage table (`data/raw/sa/wasde_vintages.csv`; checks `results/sa0_q1_checks.csv`, 12/12 PASS)

- **Source.** USDA ESMIS release files (txt where available, otherwise the xls of 2010-2016): the reports as published on release day. usda.gov's "historical WASDE data" CSVs refuse automated downloads (HTTP 403).
- **User checks.** Jan 2026 Brazil soy 2025/26 = 178.0, and Dec 2025 = 175.0. Jan 2025 Brazil soy 2024/25 = 169.0, unchanged from Dec 2024 (revision 0). All PASS.
- **Internal check.** Each report repeats last month's projection-year number next to this month's. That number equals our previous-release vintage in 1092/1092 rows, for production and for ending stocks. Spot check from the raw text: Argentina soy 2022/23 went 41 -> 33 -> 27 -> 27 (Feb-May 2023).
- **Reissues dropped.** Dec 2018 (reissued Dec 14) and Nov 2019 (listed 3 times): the numbers are identical. Two listing entries are press notices, not WASDEs (2010-12-15, 2014-01-23). WASDE numbers 478-677 have no gap (200 releases).
- **Zero revisions, season year** (revisions counted from Feb 2010):

| Series | All months: zero / revisions | Up / down | Main sample: zero / 118 |
|---|---|---|---|
| Brazil soy | 119 / 199 (59.8%) | 53 / 27 | 59 (50.0%) |
| Argentina soy | 114 / 199 (57.3%) | 26 / 59 | 61 (51.7%) |
| Brazil corn | 115 / 199 (57.8%) | 56 / 28 | 66 (55.9%) |
| Argentina corn | 129 / 199 (64.8%) | 35 / 35 | 68 (57.6%) |
| Brazil + Argentina, soy / corn (main) | | | 36 / 42 (no event) |

### Q2: does the market care? (`results/sa0_q2.csv`, `sa0_q2_sample.csv`, `sa0_q2_us.csv`, `sa0_events.csv`)

**Event:** a release in the main sample (DEC, FEB-JUL: no new US corn/soy Crop Production numbers). **Signal:** the sign of the Brazil + Argentina production revision for the same crop. **Return:** previous close -> release-day close. **Hit:** the price moved against the revision; a zero return counts as a miss. Futures use the Phase 4 roll rule, which dropped 2 events per crop. The ETFs start in 2010-06 (CORN) and 2012-02 (SOYB, first event).

| Sample (futures unless noted) | Soy: against / n | Soy p | Corn: against / n | Corn p |
|---|---|---|---|---|
| **Main, futures** | **46 / 80 = 57.5%** | 0.109 | **40 / 74 = 54.1%** | 0.281 |
| Main, ETF | 37 / 72 = 51.4% | 0.453 | 38 / 73 = 52.1% | 0.408 |
| Main, US ending stocks unchanged | 11 / 23 = 47.8% | 0.661 | 7 / 19 = 36.8% | 0.916 |
| Main, US ending stocks changed | 35 / 57 = 61.4% | 0.056 | 33 / 55 = 60.0% | 0.089 |
| ETF, US unchanged / changed | 47.6% / 52.9% | | 36.8% / 57.4% | |
| Mean return, revision up / down (bp) | -14.6 / +44.3 | | -13.3 / +54.8 | |
| Mean return in the "against" direction (bp, t-test p) | +29.8 (0.013) | | +30.1 (0.066) | |
| By month, futures: DEC FEB MAR APR MAY JUN JUL | 1/5, 6/12, 5/14, 8/13, 9/13, **11/13**, 6/10 | | 0/4, 8/13, 6/10, 4/14, 8/12, 7/11, 7/10 | |
| INFO: all months (adds JAN, AUG-NOV) | 65 / 116 = 56.0% | 0.114 | 59 / 113 = 52.2% | 0.353 |
| INFO: projection year instead of season year | 21 / 47 = 44.7% | 0.809 | 19 / 45 = 42.2% | 0.884 |
| INFO: soy + corn pooled, futures / ETF | 86 / 154 = 55.8% (p 0.085) / 51.7% | | | |

- **The US-stocks split.** On release days when US stocks also changed (72-75% of events), trading against the *US* change alone hits only 54% (soy 31/57, corn 30/55), and the US and South America changes have the same sign only 53-63% of the time. So the US change does not simply stand in for the South America revision. The unchanged subset is small (19-23 events) and goes the wrong way. My reading: the market responds on busy reports, not to the South America number alone.
- **Size vs sign.** The hit rate is weak, but the average return leans the right way: about +30 bp in the "against" direction (t-test p 0.013 soy, 0.066 corn; ETF 0.017 / 0.034). Rank correlation of revision % vs return: soy -0.18, corn -0.27. A few big revisions move the price; most small ones do not. This is INFO; the gate is the hit rate.
- **Soy June, 11/13 (p 0.011),** is 1 of 14 month cells. It is not a finding.

### Q3: how predictable are the revisions from public information? (`results/sa0_q3.csv`)

Nonzero season-year revisions, 2010-2026. Smoothing = the same sign as the last nonzero revision of the same marketing year, from earlier releases only (look-ahead test 0/300).

| Rule | Brazil soy | Argentina soy | SA soy | Brazil corn | Argentina corn | SA corn |
|---|---|---|---|---|---|---|
| (a) Smoothing, all months | 59/71 = 83% | 54/71 = 76% | 76/110 = 69% | 63/73 = 86% | 45/60 = 75% | 84/109 = 77% |
| (a) Smoothing, main sample | 46/56 = 82% | 40/51 = 78% | 54/78 = 69% | 40/47 = 85% | 37/46 = 80% | 56/73 = 77% |
| (b) Revised up, all months | 53/80 = 66% (p 0.002) | 26/85 = 31% | 59/120 = 49% | 56/84 = 67% (p 0.001) | 35/70 = 50% | 70/116 = 60% |
| (b) Revised up, main sample | 36/59 = 61% (p 0.059) | 20/57 = 35% | 40/82 = 49% | 36/52 = 69% (p 0.004) | 24/50 = 48% | 45/76 = 59% |
| INFO: report-day futures hit when betting on the predicted SA revision (all main releases) | | | smoothing 56/110 = 51% | | | smoothing 55/107 = 51% |

- **The paper's findings reproduce.** USDA's revisions are strongly serially correlated, and Brazil is revised up about two times in three. Argentina soy is revised *down* two times in three, so "always up" fails for the soy total.
- **Public predictability is high, and it is priced.** Trading the smoothing forecast wins on 51% of report days for both crops. "Always up" (bet the price falls) wins 46% (soy) and 54% (corn). To be worth anything, a satellite signal would have to beat 69-77% on the revision sign and then also find a market that has not priced it. Phase 4 showed the second step is where the US version failed.
- **(c) Conab gap: skipped.** There is no vintage Conab series to download. The open-data portal (portaldeinformacoes.conab.gov.br) is a JavaScript app with an undocumented API, and its tables are the latest revised series. Survey-by-survey numbers are only in the monthly PDF bulletins (12 a year, about 200 since 2010), and the release dates would also have to be collected by hand. Doing it would mean transcribing about 400 numbers by hand.

### Choices I made

1. **ESMIS release files instead of the usda.gov CSVs** (403 for automated requests). They are the reports themselves, which is exactly "as first published". Text parser for 2010 and 2016+, Excel (`xlrd`, added to requirements.txt) for 2010-2016. Both go through one parser.
2. **"Current marketing year" = season year:** the crop in the ground or being harvested (Oct-Dec of Y -> Y/Y+1; Jan-Sep of Y -> (Y-1)/Y). It is the same as USDA's projection year from Dec to Apr. In May-Jul it is the year just harvested, not the brand-new projection that nothing has been planted for. The projection-year version is reported as INFO and is weaker (45% / 42%).
3. **One signal per release and crop:** Brazil + Argentina revisions summed in million t. Zero sum -> no event. The scatter uses % of the previous combined estimate.
4. **Futures decide the gate row and the ETF confirms**, as in Phase 4. Zero return = miss; one-sided binomial.
5. **"US ending stocks changed"** = any US marketing year shown in both releases changed, read from the world table's US row (million t). One million bushels is 0.025-0.027 Mt, so every change of 1 million bushels or more shows at 2 decimals.
6. **Smoothing history** uses every earlier release of the same marketing year, including the months before it became the season year. It is scored only on nonzero season-year revisions.
7. **Main sample per the prompt.** JAN and AUG-NOV are INFO only. JAN coincides with the US Annual Crop Production report.

## Ideas 2 and 3 (2026-12-10)

Two quick tests on data we already had or could get for free. Each has one pre-registered primary; the rest is INFO. Code: `src/ideas/` (`load_data.py`, `idea2.py`, `idea3.py`). Notebook: `notebooks/07_ideas.ipynb` (builder `scripts/build_07.py`, about 4 s). Tables: `results/07_*.csv`. Figures: `results/figures/07_idea2_terciles.png`, `07_idea3_fade.png`.

| Test | Pass | Fail | Got |
|---|---|---|---|
| Idea 2: b > 0 on S_model (clustered, one-sided) | p < 0.05 | b <= 0 | **NOT PASSED.** b = +0.087, SE 0.060, t 1.44, p 0.084 (n 133, 18 year clusters): between the pass and fail lines, so no edge claimed |
| Idea 3: fade hit rate, NASS 1985-2007 (binomial, one-sided) | p < 0.05 | <= 50% | **FAIL as pre-registered.** 73/209 = 34.9% (bar 117 hits = 56.0%), p 1.000 |
| Idea 3: year-clustered mean net P&L | > 0, p < 0.05 | <= 0 | **FAIL.** -83.2 bp a year, t -3.15, p 0.998; 4/21 years > 0 (n 183 with price levels) |
| Idea 3: futures 2000-2007, same sign | yes | no | **Yes** (both lose). Futures 12/39 = 30.8%, mean net -115.1 bp |

**Verdicts (closed by the user, 2026-12-14).**
- **Idea 2: NOT PASSED.** b > 0 but p = 0.084 (bar 0.05). That is between the pass and fail lines, so no edge is claimed. RV20 (the market's own recent volatility) explains move size; S_model adds little on top. No real-money test (option prices around reports) is written up.
- **Idea 3: FAIL as pre-registered** (fade hit 34.9%, bar above 50%). INFO, not a finding: in 1985-2007 the release-day move *continued* for a week about 2 times in 3, in cash and in futures. That was not the tested hypothesis, so it is not claimed as a signal. After 2008 it is gone, not reversed: NASS 48.5%, futures 47.7%. It is a history note on market speed, not a strategy.
- **NASS 2008-2025 check vs Phase 4b: NO.** Cash fade 48.5% (+3.2 bp, p 0.41), futures fade 47.7%. Cash and futures agree, so the price source is not the cause. Phase 4b's give-back only appears when the trade is signed by USDA's revision, not by the release-day price move. Prices do not simply overreact on report day.

### Idea 2: surprise size (`results/07_idea2_*.csv`, tests 7/7 PASS)

S_model = |nat_pred_bc - F_prev| / F_prev in % (B2D_bc). RV20 = SD of the 20 daily futures returns up to the close before the release, roll days skipped, %/day. Target = |report-day futures return| in %. Events = the Phase 4 primary sample (133). OLS with report dummies (SEP = base), CR1 SEs clustered by crop year, t with G - 1 = 17 df.

| Model (coefficient on the size signal) | b | SE | one-sided p | Notes |
|---|---|---|---|---|
| **PRIMARY: S_B2D + RV20 + reports** | **+0.087** | 0.060 | **0.084** | RV20 +0.99 (p 0.015), JAN +1.21 (p 0.018), R2 0.18 |
| INFO: S_ENS instead | +0.036 | 0.066 | 0.298 | |
| INFO: + S_cond + \|last nonzero revision\| | +0.089 | 0.065 | 0.095 | S_cond -0.014, last revision -0.011 (both p > 0.5) |
| INFO: target \|F_r - F_prev\| / F_prev | +0.024 | 0.032 | 0.234 | the model gap does not predict the size of USDA's revision either |
| INFO: no RV20 | +0.091 | 0.062 | 0.079 | |
| INFO: without 2012 | +0.100 | 0.060 | 0.058 | n 125, so the result does not rest on the drought year |

- **Terciles of S_B2D** (low 0.02-1.34%, mid 1.35-3.48%, high 3.49-13.79%): mean |return| 2.23% / 1.50% / 2.46%. That is U-shaped, not a ramp. ENS: 2.23 / 1.83 / 2.14%.
- **Spearman:** S_B2D vs |revision| 0.10 (p 0.24), vs |return| 0.05. The public signals do predict the *size of USDA's revision*: |change in G+E| 0.28 (p 0.001), |last nonzero revision| 0.24 (p 0.007). Neither predicts the size of the *return* (0.02, 0.03), which is the same "public information is priced" pattern as Phase 4.
- The few biggest model gaps (corn JAN 2013, soy JAN 2008, soy OCT 2010) did come before big moves, which is what pulls b above 0. The rank relation is flat.

### Idea 3: fade the release-day move (`results/07_idea3_*.csv`, tests 8/8 PASS)

**Data.** NASS *Price Reactions After USDA Crop Reports*, March 2026 issue (ESMIS, text version: `data/raw/ideas/prrcan26.txt`). It parses cleanly: 410 rows = 41 years x 5 reports x 2 crops, and the price levels agree with the printed cent changes in 376/376 rows. **These are AMS cash prices for sales from producers to first buyers, not futures:** corn = Southern Iowa #2 yellow closing cash, soybeans = average paid by Southern Iowa processors.
- **Timing (from the issue).** Before May 1994 the reports came out at 3 pm ET, after the close, so "prior close" is the release-day close. From May 1994 they came out at 8:30 ET (noon from Jan 2013), so "prior" is the day before. Either way "day after" is the first close after the release and "week after" is one calendar week after the release.
- **Gaps.** Price levels are "(NA)" for corn 1985-86 and soybeans 1985-88, but the cent changes are printed. The hit uses only the sign of the cent move after entry, so all 209 trades count. P&L in % needs a level: 183 trades. 21 of 230 fresh rows have no day move (no trade), and Oct 2013 and Oct 2025 were cancelled.

| Sample | Fade hits / n | Hit rate | Mean net (bp) | Notes |
|---|---|---|---|---|
| **PRIMARY: NASS cash 1985-2007, pooled** | **73 / 209** | **34.9%** | -95.4 | bar 117; only 5 ties (zero move after entry); without them 73/204 = 35.8% |
| corn / soy | 26/98 / 47/111 | 26.5% / 42.3% | -129.0 / -61.4 | |
| AUG / SEP / OCT / NOV / JAN | 19/38, 12/42, 17/42, 14/42, 11/45 | 50%, 29%, 40%, 33%, 24% | | |
| 1985-1993 (3 pm release) / 1994-2007 (8:30) | 29/79 / 44/130 | 36.7% / 33.8% | -38.4 / -118.6 | both timing regimes |
| INFO: NASS cash 2000-2007 | 23 / 75 | 30.7% | -162.7 | same years as futures |
| INFO: futures 2000-2007, +5 trading days | 12 / 39 | 30.8% | -115.1 | 80 events: 2 no price (soy AUG/SEP 2000), 2 no Yahoo close on the release day (JAN 2001), 37 roll day in window |
| INFO in-sample: NASS cash 2008-2025 | 83 / 171 | 48.5% | +3.2 | year-clustered +5.4 bp, p 0.41 |
| INFO in-sample: futures 2008-2025, +5 | 41 / 86 | 47.7% | -54.6 | |

- **The cash data tracks futures.** On 2000-2007 events the NASS day move has the same sign as the futures release-day move in 33/35 = 94% of cases (r 0.90).
- **The opposite of the hypothesis is strong.** Continuation has a lower-tail p of 8e-6 (cash 1985-2007) and 0.012 (futures 2000-2007). It was not pre-registered, it disappears in 2008-2025 (48.5%), and it is not claimed as a finding.
- **Phase 4b, reconciled** (`results/07_idea3_phase4b.csv`). Phase 4b's give-back used USDA's *revision* as the signal, not the price move. On Phase 4b's own 66 clean +5 events, the price-only fade wins 30/66 = 45.5% (-40 bp). Split by whether the release day moved USDA's way: 25/47 = 53.2% when it did, and 5/19 = 26.3% when it did not (those kept going). Our futures returns equal Phase 4b's on 65/66 events; the 66th (corn OCT 2022) had a zero release-day move, so no fade trade. The in-sample "give-back" was a revision effect, not a price overreaction you can fade from prices alone.

### Choices I made

1. **NASS text issue instead of the PDFs.** ESMIS also publishes the issue as text, with the same tables, and it parses exactly, so NASS stays the primary.
2. **Cut-off by crop year.** 1985-2007 includes the January 2008 Annual Summary (crop year 2007), the same convention as `report_dates.csv` and Phase 4.
3. **Hit from cents, P&L from levels.** The hit's sign needs no price level, so years without levels stay in the primary. Net P&L and the year-clustered test use the 183 trades with levels (corn from 1987, soy from 1989). A zero move after entry is a miss (5 cases).
4. **Futures INFO.** Entry = the release-day close; the 2 events with no Yahoo close on the release day (JAN 2001, corn and soy) are dropped. The signal is the previous close -> entry move, and the exit is 5 trading days later. Events are dropped if a roll day (Phase 4 rule, `roll_days` on the 2000+ series) falls anywhere from the day after the prior close to the exit. Release dates 2000-2002 come from the ESMIS Crop Production / Annual Summary lists; they match `report_dates.csv` on all 25 overlapping events from 2003-2007. Futures since 2000 come from a new download (`data/raw/ideas/futures_2000.csv`); on the overlap it equals `futures.csv` except on its last day (2026-12-08, a partial-day close in the old file).
5. **Idea 2 regression.** S_cond is undefined only in JAN (no crop ratings in winter), so it is set to 0 there. The "JAN dummy" is the JAN report dummy that is already in the model. |last nonzero revision| counts AUG as a revision from the trend line, so SEP looks back to AUG - trend. Clustered SEs are hand-coded (CR1, as Stata) and checked against HC1 with one observation per cluster. statsmodels is not installed and was not added.
6. **"Same sign" (table row 4)** = futures 2000-2007 mean net P&L has the same sign as the NASS primary's year-clustered mean.

## Master v2 rebuild (2026-12-14)

**Why we rebuilt it.** `build_master` kept a county-crop series only if it had at least 10 yield years in 2003-2025. That filter looks ahead, because it uses future years to decide which counties enter the sample. v2 drops the filter at run time (the trend's own past-only rule of 5+ years stays) and rebuilds `data/processed/master_v2.csv`. The Phase 1 code is unchanged.
- **Rows:** 35,804 vs 35,178 (+626). The 35,178 old rows are identical (max difference 0.0).
- **Test rows 2008-2025:** +285 county-years (corn 131, soy 154). That is about 0.6% more per cell.

**Re-run.** B0, B1, B1T, B2D, the CNN and ENS were re-run with the same code, settings and seeds. Nothing was tuned.
- **Run times:** B2D 28 min; CNN 5 seeds 119 min.
- **Output:** `results/predictions_v2/`. The v1 files are untouched.
- **Code:** `python -m src.rebuild_v2 master|linear|b2d|cnn|compare`.
- **Tables:** `results/v2/compare_*.csv`.

| Check | Old | New | Verdict changed? |
|---|---|---|---|
| Gate 1: county-demeaned Aug NDVI vs corn anomaly r | 0.508 (n 18,077; 23/23 yrs > 0) | 0.500 (n 18,274; 23/23) | No (PASS) |
| Gate 2: CNN RMSE < B2D, holdout 2014-25 | 2/8 (corn SEP, NOV) | 2/8 (corn OCT, NOV) | No (FAIL): PASS needs both rows >= 6/8 |
| Gate 2: CNN RMSE < B2D, all years 2008-25 | 3/8 (corn AUG, SEP, NOV) | 6/8 (corn AUG, SEP, OCT, NOV; soy SEP, NOV), incl. corn SEP and OCT | No (FAIL): this row now meets its part of the PASS rule, the holdout row does not |
| ENS RMSE < B2D | 8/8 all years, 8/8 holdout | 8/8, 8/8 | No |
| Phase 4 primary: B2D_bc return hit rate (n 133, bar 77) | 70 = 52.6%, p 0.302, WEAK | 74 = 55.6%, p 0.112, WEAK | No (still below the bar) |
| Largest county OOS R2 change (info) | CNN soy OCT 0.424 | 0.387 (-0.037) | n/a |

**Gate 2.** The pre-registered rule needs BOTH rows (all years AND holdout) >= 6/8 for PASS. Holdout is 2/8 in v1 and v2, so FAIL stands. The cells the CNN wins changed between v1 and v2 (corn SEP, NOV -> corn OCT, NOV), and the all-years row moved 3/8 -> 6/8 on retraining. CNN vs B2D is within seed noise. ENS beat B2D in 8/8 cells in both versions: that is the stable result. (The v2 all-years 6/8 does include corn SEP and OCT, so that row alone would meet its part of the rule.)

**Survivorship.** v1's 10-year series filter used future years to pick counties (survivorship). The counties it dropped are harder (corn anomaly SD 32 vs 24 bu/acre), so v1 county scores are slightly flattered. v2 removes this. No verdict changes.

**Phase 4 power.** n = 133 events, bar 77 hits (57.9%). The test has 80% power only if the true hit rate is about 61%. If the true rate were 55.6% (the v2 estimate), the test would pass about 1 time in 3; confirming it would need about 494 events, roughly 4 times all the history we have. WEAK means: no edge confirmed, a small one not ruled out. (Exact binomial, `results/08_power.csv`.)

**How to read these numbers.**
- **Linear models barely move.** For B0, B1 and B1T, \|change in OOS R2\| is at most 0.005.
- **B2D moves a little.** It ranges from -0.022 (soy NOV) to +0.016.
- **The CNN moves the most** (-0.037 to +0.016). Almost all of that comes from retraining, not from the added rows. CNN soy OCT scored only on the old rows falls to 0.391, and a single-seed OOS R2 already spread by 0.12 in Phase 3.
- **So the cells where the CNN beats B2D change** (corn SEP out, corn OCT in), but the count on the holdout stays at 2/8.
- **The added county-years are harder.** Corn anomaly SD is 32 vs 24 bu/acre, and every model scores lower on them (B2D corn SEP OOS R2 0.31 vs 0.51 on the old rows).
- **National RMSE:** the CNN and ENS on corn SEP/NOV get worse by 0.8-1.2 bu/acre. B0, B1 and B1T change by at most 0.03, B2D by at most 0.12.
- **Phase 4 INFO signal:** ENS_bc goes from 59.4% to 60.2% (p 0.012). It was not pre-registered, as before.

**Which master the write-up uses.** The write-up keeps v1 as the headline, because every pre-registered test was run and reviewed on v1. v2 is reported as the robustness check: it removes the look-ahead, and no verdict changes.

## Future work

- **Terra stopped new observations on 2026-12-01**, so MOD09A1 (our reflectance and NDVI) has no 2027 season. A live version would need VIIRS (e.g. VNP09H1) plus a cross-sensor check against MODIS on the overlap years. The 2003-2025 backtest is unaffected.
