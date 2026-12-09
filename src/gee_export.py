"""Step 2: per-county MODIS histograms, reduced inside Earth Engine and exported to Google Drive.

For each (state, year): every 8-day image from March 1 to November 1, every county in the state,
10 bands -> a 32-bin histogram and the mean of each band. One CSV per (state, year).

Columns: GEOID, NAME, date (YYYY-MM-DD), then the 10 <band>_histogram columns,
then the 10 <band>_mean columns (both in BANDS order).
  <band>_histogram  the 32 pixel counts, e.g. "[0, 12, 40, ...]". All zeros = no clear cropland pixels.
                    Bin i covers [i/32, (i+1)/32) on the squeezed 0-1 scale.
  <band>_mean       mean of the clamped, squeezed 0-1 values; empty when there are no pixels.
                    Back to real units (REFL_MAX, TEMP_MIN, TEMP_MAX below):
                    reflectance = 0.7 * x, temperature K = 260 + 70 * x,
                    NDVI as is (clamped at 0, so negative NDVI such as snow counts as 0).

Run from the repo root:
  Test only (no export):  .venv/bin/python -c "from src.gee_export import test_one_image; test_one_image()"
  Start the export:       .venv/bin/python src/gee_export.py
  Check progress:         .venv/bin/python -c "from src.gee_export import print_progress; print_progress()"
"""
import os

import ee

# No ee.Initialize() up here: other steps import BANDS from this file without an Earth Engine login.
PROJECT = "crop-yield-alpha"
STATES = {"IA": "19", "IL": "17", "IN": "18", "NE": "31", "MN": "27", "OH": "39",
          "SD": "46", "ND": "38", "KS": "20", "MO": "29", "WI": "55"}   # state code -> FIPS
YEARS = list(range(2003, 2026))   # satellite years 2003 to 2025
DRIVE_FOLDER = "crop_yield_exports"
GEE_FOLDER = "data/raw/gee"       # where the CSVs land after downloading them from Drive

REFL_BANDS = ["sur_refl_b01", "sur_refl_b02", "sur_refl_b03", "sur_refl_b04",
              "sur_refl_b05", "sur_refl_b06", "sur_refl_b07"]
TEMP_BANDS = ["LST_Day_1km", "LST_Night_1km"]
# Band order used everywhere downstream: b01..b07, LST_Day, LST_Night, NDVI
BANDS = REFL_BANDS + TEMP_BANDS + ["NDVI"]
N_BINS = 32
# Fixed ranges squeezed to 0..1 before binning. Later steps import these to convert means back.
REFL_MAX = 0.7                  # reflectance 0..0.7
TEMP_MIN, TEMP_MAX = 260, 330   # temperature in Kelvin
SCALE = 500   # metres, the MODIS reflectance resolution
LANDCOVER = "MODIS/061/MCD12Q1"
# Newest land-cover map to use. MCD12Q1 2025 in Earth Engine does not cover North America
# (its grid starts near 20 W; found Dec 2026), so later years use the 2024 map.
LAST_GOOD_MASK_YEAR = 2024

# Columns of the CSV, in this order. ".geo" (the geometry) is left out on purpose.
EXPORT_COLUMNS = (["GEOID", "NAME", "date"]
                  + [f"{band}_histogram" for band in BANDS]
                  + [f"{band}_mean" for band in BANDS])


def crop_mask(year):
    """1 where MODIS land cover says cropland (12) or cropland mosaic (14)."""
    mask_year = min(year, LAST_GOOD_MASK_YEAR)
    if mask_year != year:
        print(f"using the {mask_year} land cover for {year}")
    lc = (ee.ImageCollection(LANDCOVER)
          .filter(ee.Filter.calendarRange(mask_year, mask_year, "year")).first().select("LC_Type1"))
    return lc.eq(12).Or(lc.eq(14))


def clear_mask(img):
    """1 where MOD09A1 StateQA says the pixel is neither cloud nor cloud shadow."""
    qa = img.select("StateQA")
    cloud_state = qa.bitwiseAnd(3)            # bits 0-1: 0 clear, 1 cloudy, 2 mixed, 3 not set (assumed clear)
    shadow = qa.rightShift(2).bitwiseAnd(1)   # bit 2: cloud shadow
    return cloud_state.eq(0).Or(cloud_state.eq(3)).And(shadow.eq(0))


def season_images(year):
    """Reflectance + temperature images of one season, paired by start date (one image per 8-day period)."""
    start, end = f"{year}-03-01", f"{year}-11-01"
    refl = ee.ImageCollection("MODIS/061/MOD09A1").filterDate(start, end).select(REFL_BANDS + ["StateQA"])
    temp = ee.ImageCollection("MODIS/061/MYD11A2").filterDate(start, end).select(TEMP_BANDS)
    same_date = ee.Filter.equals(leftField="system:time_start", rightField="system:time_start")
    pairs = ee.Join.inner().apply(refl, temp, same_date)
    # Each pair is a feature holding both images: stack them into one image (keeps the reflectance date)
    return ee.ImageCollection(pairs.map(
        lambda pair: ee.Image(pair.get("primary")).addBands(ee.Image(pair.get("secondary")))))


def prepare(img, crop):
    """Real units, cloud mask, NDVI, then squeeze every band to 0..1 with fixed ranges for binning."""
    refl = img.select(REFL_BANDS).multiply(0.0001).updateMask(clear_mask(img))   # reflectance, 0..1
    ndvi = refl.normalizedDifference(["sur_refl_b02", "sur_refl_b01"]).rename("NDVI")
    temp = img.select(TEMP_BANDS).multiply(0.02)                                  # Kelvin
    # Fixed ranges, not per-image min/max, so a bin means the same thing in every county and year
    squeezed = ee.Image.cat([
        refl.unitScale(0, REFL_MAX),          # reflectance 0..0.7 -> 0..1
        temp.unitScale(TEMP_MIN, TEMP_MAX),   # temperature 260..330 K -> 0..1
        ndvi,                       # NDVI kept as is
    ])
    # Clamp so out-of-range values land in the first/last bin instead of falling outside the histogram
    return squeezed.clamp(0, 0.9999).updateMask(crop)


def counts_only(row):
    """Keep only the 32 pixel counts of each histogram: the bin starts are the same in every row."""
    # A county with no clear cropland pixels gets no histogram (null) from Earth Engine.
    # Write 32 zeros instead, so every cell has the same format (Step 6 reads all zeros as missing).
    no_pixels = ee.Array(ee.List.repeat(0, N_BINS))
    for band in BANDS:
        hist = row.get(f"{band}_histogram")                # 32 rows of [bin start, count], or null
        counts = ee.Array(hist).slice(1, 1).project([0])   # column 1 = the 32 counts
        counts_or_zeros = ee.Algorithms.If(hist, counts, no_pixels)
        row = row.set(f"{band}_histogram", counts_or_zeros)
    return row


def reduce_image(img, counties, crop):
    """One row per county for one 8-day image: 32-bin histogram and mean of every band."""
    # Histogram and mean in one pass over the pixels.
    # unweighted: count whole pixels, the same way Step 1 counted cropland pixels.
    reducer = (ee.Reducer.fixedHistogram(0, 1, N_BINS)
               .combine(ee.Reducer.mean(), sharedInputs=True)
               .unweighted())
    date = img.date().format("YYYY-MM-dd")
    rows = prepare(img, crop).reduceRegions(collection=counties, reducer=reducer, scale=SCALE)
    return rows.map(lambda row: counts_only(row).set("date", date))


def counties_in_state(state_fips):
    """TIGER counties of one state, keeping only the ID columns (less data in every reduction)."""
    return (ee.FeatureCollection("TIGER/2018/Counties")
            .filter(ee.Filter.eq("STATEFP", state_fips))
            .select(["GEOID", "NAME"]))


def state_year_table(state_fips, year):
    """All counties x all 8-day images of one season, as one flat table."""
    counties = counties_in_state(state_fips)
    crop = crop_mask(year)
    return season_images(year).map(lambda img: reduce_image(img, counties, crop)).flatten()


def task_name(state, year):
    """Task name = Drive file name, e.g. hist_IA_2012."""
    return f"hist_{state}_{year}"


def export_state_year(state, state_fips, year):
    """Start one Drive export task for one (state, year). Earth Engine runs it in the background."""
    name = task_name(state, year)
    task = ee.batch.Export.table.toDrive(
        collection=state_year_table(state_fips, year),
        description=name,
        folder=DRIVE_FOLDER,
        fileNamePrefix=name,
        fileFormat="CSV",
        selectors=EXPORT_COLUMNS,
    )
    task.start()
    print(f"started task {name} (id {task.id})")


def test_one_image():
    """Check this script's own functions on one image: the first August 2012 image, Polk County, Iowa."""
    ee.Initialize(project=PROJECT)
    img = season_images(2012).filterDate("2012-08-01", "2012-09-01").first()
    polk = counties_in_state("19").filter(ee.Filter.eq("GEOID", "19153"))
    row = reduce_image(img, polk, crop_mask(2012)).first().getInfo()["properties"]
    print("date:", row["date"])
    for band in BANDS:
        counts = row[f"{band}_histogram"]   # 32 pixel counts
        mean = row.get(f"{band}_mean")      # squeezed 0-1 scale, None if no pixels
        mean_text = "none" if mean is None else f"{mean:.3f}"
        print(f"{band:<14} bins: {len(counts)}  pixels: {sum(counts):.0f}  mean: {mean_text}")


def tasks_in_earth_engine():
    """Names of tasks Earth Engine already has that did not fail or get cancelled (queued, running or done)."""
    names = set()
    for task in ee.data.getTaskList():
        if task["state"] not in ("FAILED", "CANCELLED", "CANCEL_REQUESTED"):
            names.add(task["description"])
    return names


def print_progress():
    """How many hist_ export tasks are in each state, plus the error of any that failed."""
    ee.Initialize(project=PROJECT)
    # Earth Engine keeps old attempts too: keep only the newest task per name,
    # so a failed task that was restarted no longer counts as failed.
    newest = {}
    for task in ee.data.getTaskList():
        name = task["description"]
        if not name.startswith("hist_"):
            continue
        if name not in newest or task["creation_timestamp_ms"] > newest[name]["creation_timestamp_ms"]:
            newest[name] = task
    counts = {}
    for name, task in sorted(newest.items()):
        counts[task["state"]] = counts.get(task["state"], 0) + 1
        if task["state"] == "FAILED":
            print("FAILED:", name, "-", task.get("error_message"))
    print(counts)


def main():
    """Start one export task per (state, year), skipping the ones already downloaded or already started."""
    ee.Initialize(project=PROJECT)
    # A task that is queued, running or done but not downloaded yet must not start again:
    # a second copy would land in Drive as a duplicate file.
    already_started = tasks_in_earth_engine()
    started = 0
    skipped = 0
    for state, state_fips in STATES.items():
        for year in YEARS:
            name = task_name(state, year)
            if os.path.exists(os.path.join(GEE_FOLDER, name + ".csv")):
                print(f"skip {name}: already in {GEE_FOLDER}")
                skipped += 1
            elif name in already_started:
                print(f"skip {name}: already a task in Earth Engine")
                skipped += 1
            else:
                export_state_year(state, state_fips, year)
                started += 1
    print(f"started {started} tasks, skipped {skipped}")


if __name__ == "__main__":
    main()
