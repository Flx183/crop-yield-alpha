"""Phase 2: US national annual corn and soybean yields from QuickStats, for the national trend line.

The county trend (src/build_master.py) is fitted on yields from 1990 on, so the national trend needs
national yields from 1990 too. usda_national.csv and jan_yields.csv only start in 2003.

Output: data/processed/national_annual.csv with columns
  year        crop year, 1990-2025
  crop        "corn" or "soy"
  nat_yield   bushels per acre
These are QuickStats' CURRENT "YEAR" values, i.e. after NASS revisions (later reports, census years),
not the values as first released. Fine for a trend line; never use them as the truth to score against
(that is jan_yields.csv).

Needs NASS_API_KEY in .env at the repo root. The key is never printed.
Run from the repo root:  .venv/bin/python -m src.load_national
"""
import time

import pandas as pd
import requests

# CROPS = QuickStats item name per crop; LAST_YEAR = 2025, which also keeps out the unfinished crop year
from src.load_usda import CROPS, LAST_YEAR
from src.load_yields import API_URL, FIRST_YEAR, get_api_key

OUTPUT = "data/processed/national_annual.csv"


def fetch(short_desc, key):
    """National annual 'YEAR' records of one item from FIRST_YEAR on, as a list of dicts."""
    params = {
        "key": key,
        "format": "JSON",
        "source_desc": "SURVEY",
        "agg_level_desc": "NATIONAL",
        "freq_desc": "ANNUAL",
        "reference_period_desc": "YEAR",
        "year__GE": FIRST_YEAR,
        "short_desc": short_desc,
    }
    try:
        response = requests.get(API_URL, params=params, timeout=120)
    except requests.exceptions.RequestException as err:
        # The request URL contains the key: raise a new error without it ("from None")
        raise RuntimeError(f"NASS request failed for {short_desc}: {type(err).__name__}") from None
    if response.status_code != 200:
        # Not raise_for_status(): its message includes the URL, and the URL includes the key
        raise RuntimeError(f"NASS request failed for {short_desc}: HTTP {response.status_code}")
    return response.json()["data"]


def to_table(records, crop):
    """Raw records -> year, crop, nat_yield for FIRST_YEAR..LAST_YEAR."""
    df = pd.DataFrame(records)
    df["year"] = df["year"].astype(int)
    df["nat_yield"] = pd.to_numeric(df["Value"].str.replace(",", "").str.strip(), errors="coerce")
    df = df[(df["year"] <= LAST_YEAR) & df["nat_yield"].notna()]
    df["crop"] = crop
    return df[["year", "crop", "nat_yield"]]


def check(table):
    """Printed checks: one row per crop-year, every year present, a few known values."""
    print("duplicates on (year, crop):", table.duplicated(["year", "crop"]).sum())
    for crop in CROPS:
        years = set(table.loc[table["crop"] == crop, "year"])
        missing = [y for y in range(FIRST_YEAR, LAST_YEAR + 1) if y not in years]
        print(f"{crop}: {len(years)} years, missing {missing}")
    wide = table.pivot(index="year", columns="crop", values="nat_yield")
    print(wide.loc[[1990, 2003, 2012, 2025]].to_string())


def main():
    """Download both crops, save, check."""
    key = get_api_key()
    frames = []
    for crop, short_desc in CROPS.items():
        records = fetch(short_desc, key)
        print(f"{crop}: {len(records)} records")
        frames.append(to_table(records, crop))
        time.sleep(1)   # one request per second, to be polite to the API
    table = pd.concat(frames).sort_values(["crop", "year"]).reset_index(drop=True)
    table.to_csv(OUTPUT, index=False)
    print(f"saved {len(table)} rows to {OUTPUT}")
    check(table)


if __name__ == "__main__":
    main()
