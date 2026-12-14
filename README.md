# crop-yield-alpha

This project forecasts US corn and soybean county yields (11 Corn Belt states, 2003-2025) from free MODIS satellite data. It then tests whether those forecasts give a trading edge around USDA crop reports.

**Forecasting works.** Out of sample, the average of a small histogram CNN and XGBoost (ENS: a plain average, no fitted weights) explains 57% of the county yield anomaly for corn and 49% for soy at the September report. It beats XGBoost alone in 8 of 8 crop x report cells. Nationally it is still behind USDA's own forecast, except for soy in August. USDA's forecasts use farmer surveys and field measurements; ours use satellite data only.

**Trading does not work.** The pre-registered primary test hit 70 of 133 report days (52.6%, p 0.30), short of its bar of 77. No trading test beat chance. One pattern did show up: in 1985-2007, prices kept moving the release-day way for a week about 2 times in 3. It was not the tested idea, and it is gone after 2008.

> Status: finished. Trading search closed (2026-12-14). Full phase-by-phase log: [docs/phase_log.md](docs/phase_log.md).

## Headline results

**v1** is the headline: every pre-registered test was run and reviewed on it. **v2** is the robustness check: the master is rebuilt without a 10-year series filter that looked ahead (see Limitations). The table is `results/08_headline.csv`, made by `notebooks/08_summary.ipynb`.

| Test | Bar | v1 (headline) | v2 (robustness) | Verdict |
|---|---|---|---|---|
| Gate 1: county-demeaned Aug NDVI vs corn yield anomaly | r >= 0.3, p < 0.05 (set before the run: "Gate 1 result" in [docs/phase_log.md](docs/phase_log.md)) | r 0.508 (n 18,077) | r 0.500 (n 18,274) | PASS |
| Phase 2 checkpoint: linear NDVI model (B1) county OOS R2 at SEP / OCT / NOV / JAN; B1 beats the trend line (B0) by year; leakage test | OOS R2 > 0 at all 4, both crops; beats B0, binomial p < 0.05 (corn SEP+); leakage exact match | OOS R2 corn 0.438 / 0.468 / 0.454 / 0.454; soy 0.329 / 0.355 / 0.348 / 0.348. Beats B0, corn SEP / OCT / NOV: 17/18, 15/16, 17/18 (max p 3e-4). Leakage 112/112 identical | corn 0.434 / 0.464 / 0.450 / 0.450; soy 0.331 / 0.355 / 0.349 / 0.349. Beats B0 17/18, 15/16, 17/18. Leakage 112/112 | PASS |
| Gate 2: CNN county RMSE below XGBoost (B2D), 8 cells | >= 6/8 incl. corn SEP and OCT, all years AND holdout 2014-25 | all years 3/8, holdout 2/8 | all years 6/8, holdout 2/8 | FAIL |
| INFO: ENS = (CNN + B2D) / 2, county RMSE below B2D | info | 8/8 all years, 8/8 holdout | 8/8, 8/8 | stable |
| INFO: national RMSE, best model vs USDA | below USDA | 1/8 cells; corn NOV 5.06 vs USDA 1.87 bu/acre | same | worse than USDA in 7/8 |
| Phase 4: model calls USDA's revision, trade report-day futures (B2D_bc) | one-sided p < 0.05 (77/133) | 70/133 = 52.6%, p 0.302 | 74/133 = 55.6%, p 0.112 | WEAK |
| Phase 4b: follow USDA's revision for 5 days after release | one-sided p < 0.05 (41/66) | 26/66 = 39.4%, p 0.968 | n/a (no model) | FAIL |
| South America Gate 0: futures move against USDA's Brazil + Argentina revision | > 60% and p < 0.05 | soy 46/80 = 57.5% (p 0.109); corn 40/74 = 54.1% (p 0.281) | n/a (no model) | STOP |
| Idea 2: the model gap predicts the size of the report-day move | b > 0, one-sided p < 0.05 | b +0.087, p 0.084 (n 133) | b +0.098, p 0.075 (n 133) | NOT PASSED |
| Idea 3: fade the release-day move, NASS cash prices 1985-2007 | one-sided p < 0.05 (117/209) | 73/209 = 34.9%, p 1.000 | n/a (no model) | FAIL |

**County forecast skill by report month (v1).** OOS R2 is measured against the past-only trend line (B0 = 0). ENS is the thick line.

![County OOS R2 by report](results/figures/08_oos_r2_by_report.png)

**US corn yield: August forecasts vs the January final (v1).** National RMSE at the August report: USDA 4.92, ENS 7.10, B2D 8.36 bu/acre (`results/08_national.csv`).

![National corn yield](results/figures/08_national_corn.png)

**Every trading test as one hit rate.** The bars are two-sided 95% Wilson intervals; the tests themselves were one-sided. Idea 2 tests a slope, not a hit rate, so it has no dot.

![Trading tests](results/figures/08_trading_tests.png)

## Method in brief

- **Data:**
  - MODIS 8-day reflectance, land surface temperature and NDVI, as per-county histograms (Google Earth Engine).
  - NASS county yields.
  - USDA Crop Production reports as first released (AUG-NOV, January final).
  - Corn and soybean futures (Yahoo) and the CORN/SOYB ETFs.
  - NASS crop condition ratings, WASDE South America estimates, and the NASS *Price Reactions* cash-price series (1985-2025).
- **Target:** county yield minus a past-only linear trend (1990+, 5+ past years).
- **No-leakage rules:**
  - Every test is out of sample by year: fold Y trains only on years before Y.
  - A satellite step is used only if it ended 5+ days before that report's release.
  - Features are detrended with training years only ("rule 3b").
  - Leakage tests compare each fit with and without future years, and a planted leak must be caught.
- **Models:**
  - B0: the trend line.
  - B1 and B1T: linear models on NDVI, plus land surface temperature for B1T.
  - B2D: XGBoost on detrended histograms.
  - CNN: a small histogram CNN, 5 seeds.
  - ENS: the CNN + B2D average.
  - National forecasts weight county forecasts by past acres.
- **Process:**
  - Every gate had pass/fail bars written before its run.
  - Dev years (2008-2013) were used only to pick the CNN's epoch count and seed count; the 2014-2025 holdout was run once.
  - Each idea had one pre-registered primary test; everything else is labelled INFO.

## What we learned

- **Free satellite data forecasts county yields well, and averaging helps most.** The CNN alone did not beat XGBoost (Gate 2 FAIL). Their average (ENS) beats XGBoost in every cell, in both master versions.
- **Nationally, USDA is still better** (7 of 8 crop x report cells). USDA's forecasts use farmer surveys and field measurements; ours use satellite data only.
- **The market already prices public information.** Futures move against USDA's revision on report day (Gate 1 context: 69% of events). Public crop ratings call the revision direction 70% of the time, but trading on them wins only about 53%.
- **No tested signal beats chance:**
  - our model's revision call (52.6%)
  - following USDA after the release (39.4%)
  - South America revisions (57.5% soy)
  - the size of the move (p 0.084)
  - fading the move (34.9%)

## Limitations

- **The revision is a proxy for the surprise.** There is no analyst consensus in the data, so "USDA raises its number" is not "USDA beats expectations".
- **Daily closes only.** There is no intraday data, so the report-day return includes the rest of the day.
- **Idea 3 uses cash prices, not futures** (AMS Southern Iowa). On 2000-2007 the two agree in sign in 94% of events.
- **Low power.** The Phase 4 test (n 133, bar 77 = 57.9%) has 80% power only if the true hit rate is about 61%. At 55.6% (the v2 estimate) it would pass about 1 time in 3. Confirming that rate would need about 494 events, roughly 4 times all our history. WEAK means no edge confirmed, and a small one not ruled out (`results/08_power.csv`).
- **v1 survivorship.** v1's 10-year series filter used future years to pick counties. The counties it dropped are harder (corn anomaly SD 32 vs 24 bu/acre), so v1 county scores are slightly flattered. v2 removes this, and no verdict changes.
- **LAG_DAYS = 5 is a guess.** It is the delay before a MODIS 8-day composite is treated as available. It was not measured from real-time archives.
- **2025 NIR concern.** 2025 near-infrared sits 2.7 SD off its usual relation with corn yield while NDVI looks normal. A sensor effect is suspected but not proven.
- **Terra stopped new observations on 2026-12-01.** MOD09A1 has no 2027 season, so a live version needs VIIRS (e.g. VNP09H1) plus a cross-sensor check.

## Reproduce

**Setup** (macOS, Python 3.12):

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt     # pinned versions
.venv/bin/python -m ipykernel install --user --name crop-yield-alpha
earthengine authenticate                                 # one time, needs a Google account + GEE project
echo "NASS_API_KEY=..." > .env                           # free key from quickstats.nass.usda.gov; .env is git-ignored
```

**Data sources.** Most are downloaded by the code. Some need manual steps:
- **Earth Engine exports** (MODIS histograms; gridMET air temperature) go to Google Drive. Download them by hand into `data/raw/gee/` and `data/raw/gridmet/`. `src.gee_gridmet.fetch_local` can skip Drive for gridMET.
- **Hand-entered files** are versioned in `data/manual/`:
  - `jan_yields.csv`: the January yield as first released.
  - `report_dates.csv`: release dates.
- **Automatic:**
  - NASS QuickStats (API key)
  - Yahoo futures and ETFs
  - USDA ESMIS (WASDE files, the NASS *Price Reactions* text)

**Run order** (from the repo root; `py` = `.venv/bin/python`). Times are on the hardware below. **LONG** marks runs over 10 minutes.

| Step | Command | Time |
|---|---|---|
| 1. MODIS histograms | `py src/gee_export.py`, then download from Drive; `py -m src.check_exports` | **LONG**, depends on the Earth Engine queue (not recorded) |
| 2. Yields, USDA, futures | `py -m src.load_yields`, `py -m src.load_usda`, `py -m src.load_national`, `py -m src.load_futures` | not recorded (NASS API, 1 request/s) |
| 3. Arrays and master | `py -m src.make_histograms`, `py -m src.build_master` | not recorded |
| 4. EDA notebooks 01-03 | `jupyter nbconvert --execute` (as for all notebooks) | 5 s, 5 s, 2 s |
| 5. Harness tests | `py -m src.features`, `py -m src.evaluate` | seconds |
| 6. Linear baselines | `py -m src.baselines linear` | about 11 s |
| 7. XGBoost | `py -m src.baselines xgb B2` / `xgb B2D`, then `report` | **LONG**: 59 min / 29 min |
| 8. gridMET sensor check, B1G | `py -m src.gee_gridmet`, `py -m src.sensor_check`, `py -m src.b1g` | not recorded |
| 9. CNN | `py -m src.cnn test`, `dev`, `full` (runs `finish`) | **LONG**: full about 75 min awake (MPS) |
| 10. Notebooks 04, 05 | builders `scripts/build_04.py`, `build_05.py` | 8 s, 39 s |
| 11. Phase 4 data and signals | `py -m src.load_etf`, `load_production`, `load_condition`, `roll_timing`, `signals` | not recorded |
| 12. Notebook 06 | `scripts/build_06.py` | 4 s |
| 13. South America | `py -m src.sa.load_wasde`, `py -m src.sa.gate0` | download about 10 min; gate 5 s |
| 14. Ideas 2 and 3 | `py -m src.ideas.load_data`, notebook 07 (`scripts/build_07.py`) | 3 s (notebook) |
| 15. Master v2 | `py -m src.rebuild_v2 master`, `linear`, `b2d`, `cnn`, `compare`, `extras` | **LONG**: b2d 28 min, cnn 119 min; others under 15 s |
| 16. Summary | `py -m src.summary leakage`, `py -m src.summary`, notebook 08 (`scripts/build_08.py`) | 3 s, 1 s, 3 s |

**Re-run note:** re-running notebook 01 rewrites `results/figures/01_corn_anomaly_map_2012_vs_2014.html` with a new random plotly div id only (no content change), so it can be restored with `git checkout`.

**Hardware:** Apple M5, 24 GB RAM, macOS 26.6, Python 3.12.1, PyTorch on MPS. Keep the lid open and the Mac on power for long runs. `caffeinate -i` does not stop lid-closed sleep, which is how one CNN run took 595 minutes instead of about 75.

## Future work

Not planned now. The trading search is closed, and no new trading tests are planned.

- **CNN within-year ranking.** Train on within-year demeaned targets, so the CNN only ranks counties. Take the year level from B1 or B2D, past-only. Why: the CNN's year level is unstable across seeds.
- **VIIRS live version** (Terra has ended), with a cross-sensor check on the overlap years.
- **Target trend.** The corn anomaly rises about +0.41 bu/acre/yr over 2008-2025, so the linear 1990+ trend may lag. Only past-only fixes are allowed.
- **ORACLE floor.** Perfect county anomalies still miss the corn national number by about 2.0 bu/acre. A past-only belt-to-national calibration could narrow that.
- **Other options:**
  - a CDL crop mask
  - past-only county means for XGBoost
  - a hyperparameter search, with a fresh holdout
