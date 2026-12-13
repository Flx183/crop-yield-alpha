"""Ideas 2 and 3: data that Phases 1-4 did not download. Everything goes to data/raw/ideas/.

  nass()     NASS "Price Reactions After USDA Crop Reports" (March 2026 issue, text version, ESMIS):
             corn and soybean prices around each Crop Production report (Aug-Nov) and the January Annual
             Summary, 1985-2025 -> nass_price_reactions.csv. Prices are AMS cash prices from producers
             to first buyers (corn: Southern Iowa #2 yellow closing cash; soybeans: average paid by
             Southern Iowa processors), NOT futures.
  futures()  ZC=F / ZS=F daily closes from 2000 (Phase 1's futures.csv starts in 2003) -> futures_2000.csv
  dates()    Crop Production (AUG-NOV) and Annual Summary (JAN) release dates for crop years 2000-2007,
             from the ESMIS release lists -> report_dates_2000_2007.csv (checked against
             data/manual/report_dates.csv on 2003-2007).

Run from the repo root:  .venv/bin/python -m src.ideas.load_data [nass|futures|dates]  (no arg = all)
"""
import os
import re
import sys
import time

import pandas as pd
import requests

OUT_DIR = "data/raw/ideas"
NASS_URL = "https://esmis.nal.usda.gov/sites/default/release-files/795816/prrcan26.txt"
NASS_TEXT = f"{OUT_DIR}/prrcan26.txt"
NASS_FILE = f"{OUT_DIR}/nass_price_reactions.csv"
FUTURES_FILE = f"{OUT_DIR}/futures_2000.csv"
DATES_FILE = f"{OUT_DIR}/report_dates_2000_2007.csv"
ESMIS = "https://esmis.nal.usda.gov/publication/"
REPORT_ROWS = {"August": "AUG", "September": "SEP", "October": "OCT", "November": "NOV", "Annual": "JAN"}
PAUSE = 0.5


# ---------------------------------------------------------------- NASS price reactions
def parse_value(token):
    """'1.48' -> 1.48, '+5' -> 5.0, '(NA)' -> None."""
    return None if token == "(NA)" else float(token)


def parse_nass(path=NASS_TEXT):
    """Rows of the corn and soybean Crop Production tables. 'Annual' = the January Annual Summary of the
    NEXT calendar year, but the table files it under the crop year, as does report_dates.csv."""
    rows, crop, year = [], None, None
    with open(path, encoding="latin-1") as f:
        for line in f:
            title = re.search(r"^(Corn|Soybeans?) Price Changes Following (Crop Production|Grain Stocks)", line)
            if title:
                crop = ("corn" if title.group(1) == "Corn" else "soy") if title.group(2) == "Crop Production" else None
                continue
            if re.match(r"^\S.*Price Changes Following", line):   # wheat / cotton tables
                crop = None
            if crop is None:
                continue
            found = re.match(r"^(\d{4})\s+:", line)
            if found:
                year = int(found.group(1))
                continue
            found = re.match(r"^(August|September|October|November|Annual)\s*\.+:(.*)$", line)
            if found and year is not None:
                tokens = found.group(2).split()
                if len(tokens) != 5:
                    raise ValueError(f"unexpected row: {line!r}")
                values = [parse_value(t) for t in tokens]
                rows.append({"crop": crop, "year": year, "report": REPORT_ROWS[found.group(1)],
                             "prior": values[0], "day_after": values[1], "week_after": values[2],
                             "day_change_c": values[3], "week_change_c": values[4]})
    return pd.DataFrame(rows)


def nass():
    os.makedirs(OUT_DIR, exist_ok=True)
    if not os.path.exists(NASS_TEXT):
        response = requests.get(NASS_URL, timeout=120)
        response.raise_for_status()
        with open(NASS_TEXT, "wb") as f:
            f.write(response.content)
    table = parse_nass()
    table.to_csv(NASS_FILE, index=False)
    print(f"{len(table)} rows -> {NASS_FILE}")
    return table


# ---------------------------------------------------------------- futures from 2000
def futures():
    import yfinance as yf
    columns = {}
    for crop, ticker in {"corn": "ZC=F", "soy": "ZS=F"}.items():
        close = yf.Ticker(ticker).history(start="2000-01-01", end="2026-12-09", auto_adjust=False)["Close"]
        close.index = close.index.tz_localize(None).normalize()   # one row = one trading day
        columns[crop] = close
    table = pd.DataFrame(columns)
    table.index.name = "date"
    table.reset_index().to_csv(FUTURES_FILE, index=False, date_format="%Y-%m-%d")
    print(f"{len(table)} days {table.index.min().date()} .. {table.index.max().date()} -> {FUTURES_FILE}")
    return table


# ---------------------------------------------------------------- release dates 2000-2007
def list_dates(slug, first="2000-01-01"):
    """Every release date on an ESMIS publication list, newest first, until dates before `first`."""
    dates, page = [], 0
    while True:
        html = requests.get(ESMIS + slug, params={"page": page}, timeout=60).text
        new = re.findall(r'<td headers="view-release-date-table-column"[^>]*><time datetime="(\d{4}-\d{2}-\d{2})', html)
        dates += new
        if not new or min(new) < first:
            return sorted(set(dates))
        page += 1
        time.sleep(PAUSE)


def dates():
    """Earliest release in each month: AUG-NOV from Crop Production, JAN from the Annual Summary.
    Crop year Y: AUG-NOV of Y, JAN of Y+1."""
    monthly = pd.Series(pd.to_datetime(list_dates("crop-production")))
    annual = pd.Series(pd.to_datetime(list_dates("crop-production-annual-summary")))
    rows = []
    for year in range(2000, 2008):
        for report, month in [("AUG", 8), ("SEP", 9), ("OCT", 10), ("NOV", 11)]:
            hits = monthly[(monthly.dt.year == year) & (monthly.dt.month == month)]
            rows.append({"year": year, "report": report, "release_date": hits.min()})
        hits = annual[(annual.dt.year == year + 1) & (annual.dt.month == 1)]
        rows.append({"year": year, "report": "JAN", "release_date": hits.min()})
    table = pd.DataFrame(rows)
    table["source"] = "ESMIS Crop Production / Annual Summary listing"
    table.to_csv(DATES_FILE, index=False, date_format="%Y-%m-%d")
    print(f"{table.release_date.notna().sum()}/{len(table)} dates -> {DATES_FILE}")
    return table


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, function in [("nass", nass), ("futures", futures), ("dates", dates)]:
        if step in (name, "all"):
            function()
