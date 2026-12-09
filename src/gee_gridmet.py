"""Pre-Phase 3 sensor check: gridMET daily max / min air temperature as monthly means per county
(June, July, August, 2003-2025, our 11 states), exported from Earth Engine to Google Drive.

gridMET is built from weather stations and reanalysis, not from MODIS, so it is an independent temperature.
It tests whether MODIS LST moved after 2021 for sensor reasons (Aqua's drifting overpass time) or because
the weather changed: LST minus air temperature should stay flat if only the weather changed.

One CSV per state, columns GEOID, NAME, year, month, tmmx, tmmn:
  tmmx, tmmn  monthly mean of the daily max / min air temperature, Kelvin. A plain county mean (every
              gridMET cell in the county, no crop mask).
Download them into data/raw/gridmet/ (or write them there directly with fetch_local).

Run from the repo root:
  Test only (no export):  .venv/bin/python -c "from src.gee_gridmet import test_one; test_one()"
  Start the export:       .venv/bin/python -m src.gee_gridmet
  Or skip Drive, straight to data/raw/gridmet/:
                          .venv/bin/python -c "from src.gee_gridmet import fetch_local; fetch_local()"
  Check progress:         .venv/bin/python -c "from src.gee_gridmet import print_progress; print_progress()"
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import ee
import pandas as pd

from src.gee_export import DRIVE_FOLDER, PROJECT, STATES, YEARS, counties_in_state

COLLECTION = "IDAHO_EPSCOR/GRIDMET"
BANDS = ["tmmx", "tmmn"]        # daily max / min air temperature, Kelvin
MONTHS = [6, 7, 8]              # June to August: the months of the B1T LST features in question
SCALE = 4638.3                  # metres, the gridMET grid (1/24 degree)
GRIDMET_FOLDER = "data/raw/gridmet"   # where the CSVs land after downloading them from Drive
EXPORT_COLUMNS = ["GEOID", "NAME", "year", "month"] + BANDS
MAX_FEATURES = 5000             # getInfo() limit on the features one call returns
FETCH_WORKERS = 4               # states fetched at the same time by fetch_local


def month_image(year, month):
    """Mean of one month's daily gridMET images: one band per variable."""
    start = ee.Date.fromYMD(year, month, 1)
    return ee.ImageCollection(COLLECTION).filterDate(start, start.advance(1, "month")).select(BANDS).mean()


def month_rows(counties, year, month):
    """One row per county for one month: the county mean of each band (named tmmx, tmmn)."""
    rows = month_image(year, month).reduceRegions(collection=counties, reducer=ee.Reducer.mean(), scale=SCALE)
    return rows.map(lambda row: row.set({"year": year, "month": month}))


def state_table(state_fips):
    """All counties x all (year, month) of one state, as one flat table."""
    counties = counties_in_state(state_fips)
    tables = [month_rows(counties, year, month) for year in YEARS for month in MONTHS]
    return ee.FeatureCollection(tables).flatten()


def fetch_state(state_fips):
    """The same table as the Drive export of one state, pulled straight to a DataFrame with getInfo().
    getInfo returns at most 5,000 features, so the years are fetched in chunks that stay under it."""
    counties = counties_in_state(state_fips)
    rows_per_year = counties.size().getInfo() * len(MONTHS)
    years_per_call = max(1, MAX_FEATURES // rows_per_year)
    rows = []
    for i in range(0, len(YEARS), years_per_call):
        chunk = [month_rows(counties, year, month) for year in YEARS[i:i + years_per_call] for month in MONTHS]
        # no geometry: the county polygons would blow the response size limit (the Drive export drops them too)
        table = ee.FeatureCollection(chunk).flatten().select(EXPORT_COLUMNS, retainGeometry=False)
        features = table.getInfo()["features"]
        rows += [{col: f["properties"].get(col) for col in EXPORT_COLUMNS} for f in features]
    return pd.DataFrame(rows, columns=EXPORT_COLUMNS)


def fetch_and_write(state):
    """Fetch one state and write its CSV; a state whose file already exists is skipped (resume)."""
    path = os.path.join(GRIDMET_FOLDER, f"{task_name(state)}.csv")
    if os.path.exists(path):
        return f"skip {path}: already on disk"
    start = time.time()
    table = fetch_state(STATES[state])
    table.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)   # a crash mid-write leaves no half file under the real name
    return f"{path}: {len(table):,} rows, {time.time() - start:.0f} s"


def fetch_local():
    """Write data/raw/gridmet/gridmet_<ST>.csv for every state, the files the Drive export would give.
    The data is small (about 67,000 county-months), so no Drive round trip. Four states at a time:
    one state takes about a minute of Earth Engine time, so in sequence the 11 would take ~20 minutes."""
    ee.Initialize(project=PROJECT)
    os.makedirs(GRIDMET_FOLDER, exist_ok=True)
    with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool:
        for message in pool.map(fetch_and_write, STATES):
            print(message, flush=True)


def task_name(state):
    """Task name = Drive file name, e.g. gridmet_IA."""
    return f"gridmet_{state}"


def test_one():
    """Polk County, Iowa, July 2012 (the drought): expect a hot month, tmmx well above 30 C."""
    ee.Initialize(project=PROJECT)
    polk = counties_in_state("19").filter(ee.Filter.eq("GEOID", "19153"))
    row = month_rows(polk, 2012, 7).first().getInfo()["properties"]
    for band in BANDS:
        print(f"{band}: {row[band]:.2f} K = {row[band] - 273.15:.2f} C")


def newest_tasks():
    """{task name: newest task} of the gridmet_ tasks (Earth Engine keeps old attempts too)."""
    newest = {}
    for task in ee.data.getTaskList():
        name = task["description"]
        if name.startswith("gridmet_") and (name not in newest or task["creation_timestamp_ms"]
                                            > newest[name]["creation_timestamp_ms"]):
            newest[name] = task
    return newest


def print_progress():
    """State of each gridmet_ export task, plus the error of any that failed."""
    ee.Initialize(project=PROJECT)
    for name, task in sorted(newest_tasks().items()):
        print(name, task["state"], task.get("error_message", ""))


def main():
    """Start one Drive export per state, skipping states that already have a task that did not fail."""
    ee.Initialize(project=PROJECT)
    existing = {name for name, task in newest_tasks().items()
                if task["state"] not in ("FAILED", "CANCELLED", "CANCEL_REQUESTED")}
    for state, state_fips in STATES.items():
        name = task_name(state)
        if name in existing:
            print(f"skip {name}: already in Earth Engine")
            continue
        task = ee.batch.Export.table.toDrive(collection=state_table(state_fips), description=name,
                                             folder=DRIVE_FOLDER, fileNamePrefix=name, fileFormat="CSV",
                                             selectors=EXPORT_COLUMNS)
        task.start()
        print(f"started task {name} (id {task.id})")


if __name__ == "__main__":
    main()
