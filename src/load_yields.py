"""Step 3: county corn and soybean yields and harvested acres from USDA NASS QuickStats.

One API request per (item, state), 1 second apart, years 1990 onward.
Output: data/raw/county_yields.csv with columns
  fips   5-digit county FIPS as TEXT, e.g. "19153" (read it back with dtype={"fips": str})
  year   crop year
  crop   "corn" or "soy"
  yield  bushels per acre
  acres  harvested acres (empty when NASS withheld it)
Rows with yield 0 are dropped: they come without acres (a NASS placeholder, not a harvest).

Needs NASS_API_KEY in .env at the repo root. The key is never printed.
Run from the repo root:  .venv/bin/python -m src.load_yields
"""
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv

from src.gee_export import STATES

API_URL = "https://quickstats.nass.usda.gov/api/api_GET/"
FIRST_YEAR = 1990   # early years only feed the trend in Step 7
MAX_TRIES = 3       # tries per request before giving up
OUTPUT = "data/raw/county_yields.csv"
# QuickStats item name -> (crop, column in our table)
ITEMS = {
    "CORN, GRAIN - YIELD, MEASURED IN BU / ACRE": ("corn", "yield"),
    "CORN, GRAIN - ACRES HARVESTED": ("corn", "acres"),
    "SOYBEANS - YIELD, MEASURED IN BU / ACRE": ("soy", "yield"),
    "SOYBEANS - ACRES HARVESTED": ("soy", "acres"),
}


def get_api_key():
    """NASS key from .env. Stops with a clear message if it is missing."""
    load_dotenv()
    key = os.getenv("NASS_API_KEY")
    if not key:
        raise RuntimeError("NASS_API_KEY not found: add it to .env in the repo root")
    return key


def fetch(short_desc, state, key):
    """All county records of one item in one state, as a list of dicts. Empty list if NASS has no data."""
    params = {
        "key": key,
        "format": "JSON",
        "source_desc": "SURVEY",
        "agg_level_desc": "COUNTY",
        "freq_desc": "ANNUAL",
        "reference_period_desc": "YEAR",
        "state_alpha": state,
        "year__GE": FIRST_YEAR,
        "short_desc": short_desc,
    }
    # NASS sometimes answers very slowly: try up to MAX_TRIES times before giving up
    response = None
    for attempt in range(1, MAX_TRIES + 1):
        try:
            response = requests.get(API_URL, params=params, timeout=120)
        except requests.exceptions.RequestException as err:
            # The request URL contains the key: print only the error type, never its message
            print(f"  try {attempt} for {short_desc}, {state} failed: {type(err).__name__}")
            response = None
        # A server error (5xx) is worth another try too; anything else is a real answer
        if response is not None and response.status_code < 500:
            break
        if attempt < MAX_TRIES:
            time.sleep(10)
    if response is None:
        # Our own message only: the original error text can contain the URL, and the URL contains the key
        raise RuntimeError(f"NASS request failed {MAX_TRIES} times for {short_desc}, {state}")
    if response.status_code == 400:
        # NASS answers 400 when no record matches the filters. Print its message in case it is something else.
        print(f"  HTTP 400 for {short_desc}, {state}: {response.text[:200]}")
        return []
    if response.status_code != 200:
        # Not raise_for_status(): its message includes the URL, and the URL includes the key
        raise RuntimeError(f"NASS request failed for {short_desc}, {state}: HTTP {response.status_code}")
    return response.json()["data"]


def download_all(key):
    """One request per (item, state), 1 s apart. Returns all raw records as one DataFrame."""
    frames = []
    for short_desc, (crop, column) in ITEMS.items():
        for state in STATES:
            records = fetch(short_desc, state, key)
            print(f"{state}  {short_desc}: {len(records)} records")
            if records:
                frame = pd.DataFrame(records)
                frame["crop"] = crop
                frame["column"] = column
                frames.append(frame)
            time.sleep(1)   # one request per second, to be polite to the API
    return pd.concat(frames, ignore_index=True)


def clean(raw):
    """Raw records -> fips, year, crop, column, value. Drops combined counties and withheld values."""
    # County code "998" = "OTHER (COMBINED) COUNTIES", not a real county
    df = raw[raw["county_code"] != "998"].copy()
    # NASS's county_code should equal the FIPS (ANSI) county code. Print any exceptions instead of assuming.
    print("rows where county_code != county_ansi:", (df["county_code"] != df["county_ansi"]).sum())
    df["fips"] = df["state_fips_code"] + df["county_code"]   # text: "19" + "153" -> "19153"
    df["year"] = df["year"].astype(int)
    # Values are text like "1,234" or "(D)" (withheld). Remove commas; codes like "(D)" become NaN.
    text = df["Value"].str.replace(",", "").str.strip()
    df["value"] = pd.to_numeric(text, errors="coerce")
    print("non-numeric values dropped:", text[df["value"].isna()].value_counts().to_dict())
    df = df.dropna(subset=["value"])
    return df[["fips", "year", "crop", "column", "value"]]


def combine(long_table):
    """One row per (fips, year, crop) with yield and acres side by side."""
    yields = long_table[long_table["column"] == "yield"].rename(columns={"value": "yield"})
    acres = long_table[long_table["column"] == "acres"].rename(columns={"value": "acres"})
    # Left merge: every row needs a yield (it is the target); acres may be withheld and stay empty
    table = yields.drop(columns="column").merge(acres.drop(columns="column"),
                                                on=["fips", "year", "crop"], how="left")
    return table.sort_values(["fips", "crop", "year"]).reset_index(drop=True)


def drop_zero_yields(table):
    """Keep only rows with yield > 0. A yield of 0 comes with no harvested acres: a placeholder, not a harvest."""
    zero = table[table["yield"] <= 0]
    print(f"rows with yield <= 0 dropped: {len(zero)}")
    print(zero[["fips", "year", "crop", "acres"]].to_string(index=False))
    return table[table["yield"] > 0].reset_index(drop=True)


def check_yields(table):
    """Step 3 checks, printed for the report."""
    for crop, low, high in [("corn", 80, 230), ("soy", 25, 70)]:
        crop_yields = table.loc[table["crop"] == crop, "yield"]
        inside = crop_yields.between(low, high).mean()
        print(f"{crop}: {len(crop_yields)} rows, {inside:.1%} within {low}-{high} bu/acre, "
              f"1st-99th percentile {crop_yields.quantile(0.01):.0f}-{crop_yields.quantile(0.99):.0f}")

    polk = table[(table["fips"] == "19153") & (table["crop"] == "corn")].set_index("year")["yield"]
    print("Polk 19153 corn yield 2011, 2012, 2014:", polk.get(2011), polk.get(2012), polk.get(2014))

    print("duplicates on (fips, year, crop):", table.duplicated(["fips", "year", "crop"]).sum())
    print("fips all 5 characters:", (table["fips"].str.len() == 5).all())
    print("yield rows without acres:", table["acres"].isna().sum())

    # Counties with a yield, per state per year (state code from the first 2 FIPS digits)
    fips_to_state = {state_fips: state for state, state_fips in STATES.items()}
    state = table["fips"].str[:2].map(fips_to_state)
    for crop in ["corn", "soy"]:
        is_crop = table["crop"] == crop
        counts = pd.crosstab(table.loc[is_crop, "year"], state[is_crop])
        print(f"\n{crop}: counties with a yield, per state (columns) and year (rows)")
        print(counts.to_string())


def main():
    """Download, clean, save, then run the checks."""
    key = get_api_key()
    raw = download_all(key)
    table = drop_zero_yields(combine(clean(raw)))
    table.to_csv(OUTPUT, index=False)
    print(f"\nsaved {len(table)} rows to {OUTPUT}")
    check_yields(table)


if __name__ == "__main__":
    main()
