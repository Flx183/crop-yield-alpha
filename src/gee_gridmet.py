"""Pre-Phase 3 sensor check: gridMET daily max / min air temperature as monthly means per county
(June, July, August, 2003-2025, our 11 states), exported from Earth Engine to Google Drive.

gridMET is built from weather stations and reanalysis, not from MODIS, so it is an independent temperature.
It tests whether MODIS LST moved after 2021 for sensor reasons (Aqua's drifting overpass time) or because
the weather changed: LST minus air temperature should stay flat if only the weather changed.

One CSV per state, columns GEOID, NAME, year, month, tmmx, tmmn:
  tmmx, tmmn  monthly mean of the daily max / min air temperature, Kelvin. A plain county mean (every
              gridMET cell in the county, no crop mask).
Download them into data/raw/gridmet/.

Run from the repo root:
  Test only (no export):  .venv/bin/python -c "from src.gee_gridmet import test_one; test_one()"
  Start the export:       .venv/bin/python -m src.gee_gridmet
  Check progress:         .venv/bin/python -c "from src.gee_gridmet import print_progress; print_progress()"
"""
import ee

from src.gee_export import DRIVE_FOLDER, PROJECT, STATES, YEARS, counties_in_state

COLLECTION = "IDAHO_EPSCOR/GRIDMET"
BANDS = ["tmmx", "tmmn"]        # daily max / min air temperature, Kelvin
MONTHS = [6, 7, 8]              # June to August: the months of the B1T LST features in question
SCALE = 4638.3                  # metres, the gridMET grid (1/24 degree)
GRIDMET_FOLDER = "data/raw/gridmet"   # where the CSVs land after downloading them from Drive
EXPORT_COLUMNS = ["GEOID", "NAME", "year", "month"] + BANDS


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
