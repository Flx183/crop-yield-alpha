"""Phase 4 Step 1d: weekly national crop condition, % Good + % Excellent, corn and soybeans, 2003-2025.

From QuickStats Crop Progress (weekly). B_COND, a public-information benchmark in src/signals.py, uses
the change in this rating between two USDA reports.

Release day: Crop Progress comes out on the Monday after week_ending (a Sunday) at 4 pm ET, or on the
Tuesday when that Monday is a federal holiday (e.g. Labor Day). A rating counts for a report only if
its release_date is a calendar day BEFORE the report's release day (Crop Production is out at noon, so
a same-day rating would come after it).

Output: data/raw/crop_condition.csv with columns
  crop, year, week_ending, release_date, good, excellent, ge (= good + excellent), all in percent
Needs NASS_API_KEY in .env at the repo root. The key is never printed.
Run from the repo root:  .venv/bin/python -m src.load_condition
"""
import time

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from src.load_production import fetch_national
from src.load_usda import FIRST_YEAR, LAST_YEAR
from src.load_yields import get_api_key

OUTPUT = "data/raw/crop_condition.csv"
ITEMS = {
    ("corn", "good"): "CORN - CONDITION, MEASURED IN PCT GOOD",
    ("corn", "excellent"): "CORN - CONDITION, MEASURED IN PCT EXCELLENT",
    ("soy", "good"): "SOYBEANS - CONDITION, MEASURED IN PCT GOOD",
    ("soy", "excellent"): "SOYBEANS - CONDITION, MEASURED IN PCT EXCELLENT",
}


def release_dates(week_ending):
    """The Monday after each week_ending, or the Tuesday if that Monday is a federal holiday."""
    week_ending = pd.to_datetime(week_ending)
    holidays = set(USFederalHolidayCalendar().holidays("2003-01-01", "2026-12-31"))
    monday = week_ending + pd.to_timedelta((7 - week_ending.dt.day_of_week) % 7, unit="D")   # Sunday -> +1 day
    monday = monday.where(monday != week_ending, week_ending + pd.Timedelta(days=7))      # a Monday week_ending
    return pd.Series([day + pd.Timedelta(days=1) if day in holidays else day for day in monday], index=week_ending.index)


def download_all(key):
    """One request per (crop, category). Returns one row per crop x week_ending."""
    frames = []
    for (crop, column), short_desc in ITEMS.items():
        records = fetch_national({"short_desc": short_desc, "year__GE": FIRST_YEAR, "year__LE": LAST_YEAR,
                                  "freq_desc": "WEEKLY"}, key)
        table = pd.DataFrame(records)
        table = table[table["year"].astype(int) <= LAST_YEAR]   # QuickStats ignores year__LE
        frames.append(pd.DataFrame({"crop": crop, "year": table["year"].astype(int), "item": column,
                                    "week_ending": table["week_ending"],
                                    "value": table["Value"].str.replace(",", "").astype(float)}))
        print(f"{short_desc}: {len(table)} weeks")
        time.sleep(1)
    long = pd.concat(frames, ignore_index=True)
    if long.duplicated(["crop", "week_ending", "item"]).any():
        raise ValueError("duplicate (crop, week_ending, item) rows from QuickStats")
    wide = long.pivot(index=["crop", "year", "week_ending"], columns="item", values="value").reset_index()
    wide["ge"] = wide["good"] + wide["excellent"]
    wide["release_date"] = release_dates(wide["week_ending"]).dt.strftime("%Y-%m-%d")
    wide = wide.sort_values(["crop", "week_ending"]).reset_index(drop=True)
    return wide[["crop", "year", "week_ending", "release_date", "good", "excellent", "ge"]]


def main():
    """Download and save; checks are in src/signals.py (Step 1 checks)."""
    table = download_all(get_api_key())
    table.to_csv(OUTPUT, index=False)
    print(f"saved {len(table)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
