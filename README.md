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
4. **CNN**: per-county image histograms (bands x time) into a small CNN, compared to baseline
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

Copy `.env.example` to `.env` and fill in your API keys. `.env` is git-ignored.
