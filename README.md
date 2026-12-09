# crop-yield-alpha

Forecast US corn and soybean yields from free satellite imagery with a CNN, then test whether the forecast carries information before USDA crop reports and in grain futures.

> Status: Phase 1 (data, EDA) and Phase 2 (baselines) done; Phase 3 (CNN) next.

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
- **Yahoo continuous futures (ZC=F, ZS=F) are not roll-adjusted**: the price jumps when Yahoo switches contracts around the 15th of a delivery month. Report events whose 1-day window touches a roll day (`is_near_roll` in `src/rolls.py`) are dropped in EDA.
- **No October Crop Production report in 2013 and 2025** (government shutdowns), so those years have no OCT forecast and no OCT row in `data/manual/report_dates.csv`.
- **Sample selection looks ahead (accepted for Phase 2):** `src/build_master.py` keeps only county-crop series with at least 10 yield years in 2003-2025, so whether a county is in the sample depends on future years (not its values). It drops 132 of 1,869 series, 418 rows in the 2008-2025 test years (about 1.6%). To fix before Phase 4: rebuild master without this filter (the trend's 5-past-year rule is enough) and re-score all models.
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
- **B1T still drifts in corn.** Its yearly mean error falls 0.59-0.80 bu/acre per year without 2012 (B1: -0.04 to -0.33; B2D: -0.03 to +0.19). The cause is LST_Day. Under rule 3b, the Jun-Aug LST_Day features of the test year still rise about 0.05 °C per year. With negative coefficients, that lowers the mean corn prediction by about 0.34 bu/acre per year (corn SEP folds). The NDVI features no longer drift (test-year means move 0.0014 per year or less). It is left as is: B1T is in neither the checkpoint nor the CNN bar, and it is not tuned after seeing results. Open question for Phase 3.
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

## Future work

- **Terra stopped new observations on 2026-12-01**, so MOD09A1 (our reflectance and NDVI) has no 2027 season. A live version would need VIIRS (e.g. VNP09H1) plus a cross-sensor check against MODIS on the overlap years. The 2003-2025 backtest is unaffected.
