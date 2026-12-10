"""Phase 4 Step 1c: USDA national production and harvested-acres forecasts (AUG, SEP, OCT, NOV), 2003-2025.

Markets trade production (yield x harvested acres), and USDA's monthly reports can revise acres too
(weak spot 2). QuickStats stores each monthly forecast as released ("YEAR - AUG FORECAST" etc. keep the
load_time of their release day), so these are the numbers the market saw.

QuickStats has these monthly forecasts only from 2012 (yield forecasts go back to 2003), so the
production rows cover 2012-2025.

JAN is left out: QuickStats keeps only the latest "YEAR" production, revised after January (for 2012 it
was reloaded in November 2014), and the January Annual Summary production as first released is not in
the data. The production test therefore covers SEP, OCT and NOV only.

Output: data/raw/usda_production.csv with columns
  year, crop, report (AUG..NOV), production (bushels), harvested_acres (acres), load_date (YYYY-MM-DD)
Needs NASS_API_KEY in .env at the repo root. The key is never printed.
Run from the repo root:  .venv/bin/python -m src.load_production
"""
import time

import pandas as pd
import requests

from src.load_usda import FIRST_YEAR, LAST_YEAR, REPORT_LABELS
from src.load_yields import API_URL, MAX_TRIES, get_api_key

OUTPUT = "data/raw/usda_production.csv"
ITEMS = {
    "CORN, GRAIN - PRODUCTION, MEASURED IN BU": ("corn", "production"),
    "CORN, GRAIN - ACRES HARVESTED": ("corn", "harvested_acres"),
    "SOYBEANS - PRODUCTION, MEASURED IN BU": ("soy", "production"),
    "SOYBEANS - ACRES HARVESTED": ("soy", "harvested_acres"),
}
FORECASTS = ["AUG", "SEP", "OCT", "NOV"]


def fetch_national(params, key):
    """National SURVEY records matching params, as a list of dicts ([] if none). Retries server errors.
    Shared with src/load_condition.py."""
    params = {"key": key, "format": "JSON", "source_desc": "SURVEY", "agg_level_desc": "NATIONAL", **params}
    response = None
    for attempt in range(1, MAX_TRIES + 1):
        try:
            response = requests.get(API_URL, params=params, timeout=120)
        except requests.exceptions.RequestException as err:
            # The request URL contains the key: print only the error type, never its message
            print(f"  try {attempt} for {params['short_desc']} failed: {type(err).__name__}")
            response = None
        if response is not None and response.status_code < 500:
            break
        if attempt < MAX_TRIES:
            time.sleep(10)
    if response is None:
        raise RuntimeError(f"NASS request failed {MAX_TRIES} times for {params['short_desc']}")
    if response.status_code == 400:
        print(f"  HTTP 400 for {params['short_desc']}: {response.text[:200]}")
        return []
    if response.status_code != 200:
        # Not raise_for_status(): its message includes the URL, and the URL includes the key
        raise RuntimeError(f"NASS request failed for {params['short_desc']}: HTTP {response.status_code}")
    return response.json()["data"]


def download_all(key):
    """One request per item. Returns year, crop, report, production, harvested_acres, load_date."""
    frames = []
    for short_desc, (crop, column) in ITEMS.items():
        records = fetch_national({"short_desc": short_desc, "year__GE": FIRST_YEAR, "year__LE": LAST_YEAR}, key)
        table = pd.DataFrame(records)
        table["report"] = table["reference_period_desc"].map(REPORT_LABELS)
        table = table[table["report"].isin(FORECASTS)]   # drops YEAR (revised) and JUN ACREAGE
        table = table[table["year"].astype(int) <= LAST_YEAR]   # QuickStats ignores year__LE
        frames.append(pd.DataFrame({
            "year": table["year"].astype(int), "crop": crop, "report": table["report"], "item": column,
            "value": table["Value"].str.replace(",", "").astype(float),
            "load_date": table["load_time"].str[:10]}))
        print(f"{short_desc}: {len(table)} forecast rows")
        time.sleep(1)
    long = pd.concat(frames, ignore_index=True)
    if long.duplicated(["year", "crop", "report", "item"]).any():
        raise ValueError("duplicate (year, crop, report, item) rows from QuickStats")
    wide = long.pivot(index=["year", "crop", "report"], columns="item", values="value").reset_index()
    # Both items of one report are loaded together; keep the production row's date
    dates = long[long["item"] == "production"].set_index(["year", "crop", "report"])["load_date"]
    wide["load_date"] = [dates.get(key) for key in zip(wide["year"], wide["crop"], wide["report"])]
    wide["report"] = pd.Categorical(wide["report"], categories=FORECASTS, ordered=True)
    return wide.sort_values(["crop", "year", "report"]).reset_index(drop=True)[
        ["year", "crop", "report", "production", "harvested_acres", "load_date"]]


def main():
    """Download and save; checks are in src/signals.py (Step 1 checks)."""
    table = download_all(get_api_key())
    table.to_csv(OUTPUT, index=False)
    print(f"saved {len(table)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
