# crop-yield-alpha

Forecast US corn and soybean yields from free satellite imagery with a CNN, then test whether the forecast carries information before USDA crop reports and in grain futures.

> Status: early. Data collection and EDA first, model second.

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
