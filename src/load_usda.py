"""Step 4: USDA national corn and soybean yields: monthly forecasts (Aug, Sep, Oct, Nov) and the latest value.

Output: data/raw/usda_national.csv with columns
  year        crop year
  crop        "corn" or "soy"
  report      AUG, SEP, OCT, NOV or LATEST
  usda_yield  bushels per acre
LATEST is QuickStats' current "YEAR" value. NASS revises it (later reports, 5-year census revisions),
so it is NOT the January Annual Summary value the market saw. That one is entered by hand.

Also makes two hand-entered files in data/manual/ (versioned; never overwritten once they exist):
  report_dates.csv  year, report (AUG/SEP/OCT/NOV/JAN), release_date, source.
                    year = crop year; JAN is released in January of year + 1.
                    Forecast dates for 2012 on are pre-filled from QuickStats load_time.
  jan_yields.csv    year, crop, jan_yield, source: January Annual Summary yield as released. Empty.

Needs NASS_API_KEY in .env at the repo root. The key is never printed.
Run from the repo root:  .venv/bin/python -m src.load_usda
"""
import os
import time

import pandas as pd
import requests

from src.load_yields import API_URL, get_api_key

FIRST_YEAR = 2003
# Satellite years end in 2025. Also keeps out the current crop year, whose "YEAR" value
# only repeats the latest forecast until the January Annual Summary comes out.
LAST_YEAR = 2025
OUTPUT = "data/raw/usda_national.csv"
CROPS = {
    "corn": "CORN, GRAIN - YIELD, MEASURED IN BU / ACRE",
    "soy": "SOYBEANS - YIELD, MEASURED IN BU / ACRE",
}
REPORTS = ["AUG", "SEP", "OCT", "NOV", "LATEST"]
# QuickStats reference_period_desc -> our report name. Every other label is dropped (and printed).
# Labels checked against the API on 2026-12-09: these five are the only ones it returns.
REPORT_LABELS = {
    "YEAR - AUG FORECAST": "AUG",
    "YEAR - SEP FORECAST": "SEP",
    "YEAR - OCT FORECAST": "OCT",
    "YEAR - NOV FORECAST": "NOV",
    "YEAR": "LATEST",
}
# No October Crop Production report in these years (government shutdowns)
NO_REPORT = [(2013, "OCT"), (2025, "OCT")]

# Hand-entered files
MANUAL_FOLDER = "data/manual"
DATES_FILE = "data/manual/report_dates.csv"
JAN_FILE = "data/manual/jan_yields.csv"
DATE_REPORTS = ["AUG", "SEP", "OCT", "NOV", "JAN"]   # reports with a release day
FORECAST_MONTHS = {"AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11}


def fetch_national(short_desc, key):
    """All national survey records of one item from FIRST_YEAR on, as a list of dicts."""
    params = {
        "key": key,
        "format": "JSON",
        "source_desc": "SURVEY",
        "agg_level_desc": "NATIONAL",
        "year__GE": FIRST_YEAR,
        "short_desc": short_desc,
    }
    try:
        response = requests.get(API_URL, params=params, timeout=120)
    except requests.exceptions.RequestException as err:
        # The request URL contains the key: raise a new error without it ("from None")
        raise RuntimeError(f"NASS request failed for {short_desc}: {type(err).__name__}") from None
    if response.status_code == 400:
        # NASS answers 400 when no record matches the filters
        print(f"  HTTP 400 for {short_desc}: {response.text[:200]}")
        return []
    if response.status_code != 200:
        # Not raise_for_status(): its message includes the URL, and the URL includes the key
        raise RuntimeError(f"NASS request failed for {short_desc}: HTTP {response.status_code}")
    return response.json()["data"]


def download(key):
    """One request per crop, 1 s apart. Returns the raw records of both crops as one DataFrame."""
    frames = []
    for crop, short_desc in CROPS.items():
        records = fetch_national(short_desc, key)
        print(f"{crop}: {len(records)} records")
        frame = pd.DataFrame(records)
        frame["crop"] = crop
        frames.append(frame)
        time.sleep(1)   # one request per second, to be polite to the API
    return pd.concat(frames, ignore_index=True)


def print_labels(raw):
    """What NASS calls each period, with row counts per crop, before anything is mapped."""
    print("\nunique reference_period_desc (rows per crop):")
    print(pd.crosstab(raw["reference_period_desc"], raw["crop"]).to_string())
    print("\nfreq_desc values:", sorted(raw["freq_desc"].unique()))
    print("years:", raw["year"].min(), "to", raw["year"].max())


def to_reports(raw):
    """Raw records -> year, crop, report, usda_yield, keeping only the labels in REPORT_LABELS."""
    dropped = sorted(set(raw["reference_period_desc"]) - set(REPORT_LABELS))
    print("labels not used:", dropped)
    df = raw[raw["reference_period_desc"].isin(REPORT_LABELS)].copy()
    df["report"] = df["reference_period_desc"].map(REPORT_LABELS)
    df["year"] = df["year"].astype(int)
    df = df[df["year"] <= LAST_YEAR]
    # Values are text; remove commas, and codes like "(D)" become NaN and are dropped
    text = df["Value"].str.replace(",", "").str.strip()
    df["usda_yield"] = pd.to_numeric(text, errors="coerce")
    print("non-numeric values dropped:", text[df["usda_yield"].isna()].value_counts().to_dict())
    df = df.dropna(subset=["usda_yield"])
    # Sort reports in release order (AUG..LATEST), not alphabetically
    df["report"] = pd.Categorical(df["report"], categories=REPORTS, ordered=True)
    df = df.sort_values(["crop", "year", "report"])
    df["report"] = df["report"].astype(str)
    return df[["year", "crop", "report", "usda_yield"]].reset_index(drop=True)


def check_usda(table):
    """Step 4 checks, printed for the report."""
    print("\nmapping used:")
    for label, report in REPORT_LABELS.items():
        print(f"  {label!r:<24} -> {report}")

    rows_per_crop_year = table.groupby(["crop", "year"]).size()
    print("\nrows per crop-year: max", rows_per_crop_year.max(),
          "| counts:", rows_per_crop_year.value_counts().sort_index().to_dict())
    print("duplicates on (year, crop, report):", table.duplicated(["year", "crop", "report"]).sum())

    # Every (crop, year, report) should exist, except the known cancelled reports
    for crop in CROPS:
        is_crop = table["crop"] == crop
        have = set(zip(table.loc[is_crop, "year"], table.loc[is_crop, "report"]))
        unexpected_missing = []
        for year in range(FIRST_YEAR, LAST_YEAR + 1):
            for report in REPORTS:
                if (year, report) not in have and (year, report) not in NO_REPORT:
                    unexpected_missing.append((year, report))
        no_report_absent = all(item not in have for item in NO_REPORT)
        print(f"{crop}: unexpected missing {unexpected_missing} | NO_REPORT rows absent: {no_report_absent}")

    wide = table.pivot_table(index=["crop", "year"], columns="report", values="usda_yield")[REPORTS]
    print("\ncorn 2011, 2012, 2014:")
    print(wide.loc[("corn", [2011, 2012, 2014]), :].to_string())


def release_dates_from_load_time(raw):
    """Release dates of the monthly forecasts from QuickStats load_time, as {(year, report): "YYYY-MM-DD"}.

    Kept only when load_time falls in the report's own month of the crop year, which holds from 2012 on.
    2003-2011 were all reloaded on 2012-01-01, so their load_time is not a release date.
    """
    df = raw[raw["reference_period_desc"].isin(REPORT_LABELS)].copy()
    df["report"] = df["reference_period_desc"].map(REPORT_LABELS)
    df = df[df["report"].isin(FORECAST_MONTHS)].copy()
    df["year"] = df["year"].astype(int)
    load = pd.to_datetime(df["load_time"])
    in_report_month = (load.dt.month == df["report"].map(FORECAST_MONTHS)) & (load.dt.year == df["year"])
    df["release_date"] = load.dt.strftime("%Y-%m-%d")
    df = df[in_report_month & (df["year"] <= LAST_YEAR)]
    # Corn and soy come from the same Crop Production report, so their dates must agree
    dates_per_report = df.groupby(["year", "report"])["release_date"].nunique()
    if (dates_per_report > 1).any():
        print("WARNING: corn and soy load dates differ for", list(dates_per_report[dates_per_report > 1].index))
    df = df.drop_duplicates(["year", "report"])
    return dict(zip(zip(df["year"], df["report"]), df["release_date"]))


def make_report_dates_file(raw):
    """Write data/manual/report_dates.csv with known forecast dates filled in. Never overwrite: it is hand-edited."""
    if os.path.exists(DATES_FILE):
        print(f"{DATES_FILE} already exists: left as is")
        return
    known = release_dates_from_load_time(raw)
    rows = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        for report in DATE_REPORTS:
            if (year, report) in NO_REPORT:
                continue
            date = known.get((year, report), "")
            source = "quickstats_load_time" if date else ""
            rows.append({"year": year, "report": report, "release_date": date, "source": source})
    os.makedirs(MANUAL_FOLDER, exist_ok=True)
    pd.DataFrame(rows).to_csv(DATES_FILE, index=False)
    print(f"wrote {DATES_FILE}: {len(rows)} rows, {len(known)} dates pre-filled")


def make_jan_yields_file():
    """Write data/manual/jan_yields.csv with empty values. Never overwrite: it is hand-edited."""
    if os.path.exists(JAN_FILE):
        print(f"{JAN_FILE} already exists: left as is")
        return
    rows = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        for crop in CROPS:
            rows.append({"year": year, "crop": crop, "jan_yield": "", "source": ""})
    os.makedirs(MANUAL_FOLDER, exist_ok=True)
    pd.DataFrame(rows).to_csv(JAN_FILE, index=False)
    print(f"wrote {JAN_FILE}: {len(rows)} rows, jan_yield empty")


def main():
    """Download, show the labels, map them, check, save; then make the hand-entered files if missing."""
    key = get_api_key()
    raw = download(key)
    print_labels(raw)
    table = to_reports(raw)
    check_usda(table)
    table.to_csv(OUTPUT, index=False)
    print(f"\nsaved {len(table)} rows to {OUTPUT}")
    make_report_dates_file(raw)
    make_jan_yields_file()


if __name__ == "__main__":
    main()
