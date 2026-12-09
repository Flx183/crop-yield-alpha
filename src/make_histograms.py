"""Step 6: histogram arrays per (county, year) for the CNN, plus NDVI by time step and missing shares.

Input: every data/raw/gee/hist_{STATE}_{YEAR}.csv from Step 2.
Outputs in data/processed/:
  histograms.npz
    X        float32 (N, 30, 10, 32): time steps x bands x bins. Each histogram holds shares that sum to 1;
             a missing cell is all zeros.
    keys     (N,) "fips_year", e.g. "19153_2012", in the same order as X
    bands    (10,) band order of axis 2: b01..b07, LST_Day, LST_Night, NDVI
    pixels   int32 (N, 30, 10): pixel count of every cell (sum of its 32 counts), before any masking
    missing  bool (N, 30, 10): True where the cell counts as missing
  ndvi_steps.csv  fips, year, date, step, ndvi_mean (empty where the NDVI cell is missing)
  missing.csv     fips, year, missing_share (share of the 300 step-band cells that are missing)

Time step = (day_of_year - 65) // 8, steps 0..29. MODIS 8-day images start on days 1, 9, 17, ...;
day 65 is the first one on/after March 1. A leap year's 31st image (Oct 31) is step 30 and is dropped.

A cell is missing when its pixel count is below MIN_CLEAR_SHARE x the county's highest count for that band
in that year (clouds removed most of its cropland), when it has no pixels, or when there is no image for
that step at all. Two known gaps in 2022, both caught by this rule:
  step 4  (2022-04-07): no MYD11A2 temperature image, so no pair at all -> every band missing
  step 28 (2022-10-16): the MOD09A1 image has no data over the 11 states -> 7 reflectance bands and NDVI
                        missing; temperature is fine

Run from the repo root:  .venv/bin/python -m src.make_histograms
"""
import glob
import os

import numpy as np
import pandas as pd

# Importing these does not log in to Earth Engine: ee.Initialize only runs inside gee_export's functions
from src.check_exports import parse_histogram
from src.gee_export import BANDS, N_BINS

GEE_FOLDER = "data/raw/gee"
OUT_FOLDER = "data/processed"
N_STEPS = 30
FIRST_DAY = 65          # day of year of the first 8-day image on/after March 1 (leap or not)
MIN_CLEAR_SHARE = 0.10  # below 10% of the county's best count for that band and year -> missing
NDVI = BANDS.index("NDVI")
FULL_RUN_COUNTY_YEARS = 972 * 23   # 972 TIGER counties in the 11 states (Step 2) x 23 years


def count_county_years(paths):
    """How many (county, year) arrays the files will give, reading only the GEOID column."""
    total = 0
    for path in paths:
        total += pd.read_csv(path, usecols=["GEOID"], dtype=str)["GEOID"].nunique()
    return total


def print_memory_estimate(n):
    """Memory X needs for n county-years, and for the full 253-file run."""
    bytes_per_county_year = N_STEPS * len(BANDS) * N_BINS * 4   # float32 = 4 bytes
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    print(f"X now: {n} county-years x {bytes_per_county_year:,} bytes = {n * bytes_per_county_year / 1e9:.3f} GB")
    print(f"X full run: {FULL_RUN_COUNTY_YEARS} county-years = "
          f"{FULL_RUN_COUNTY_YEARS * bytes_per_county_year / 1e9:.2f} GB (machine RAM {ram / 1e9:.0f} GB)")


def read_file(path):
    """One export CSV (one state, one year) -> year, {fips: counts (30, 10, 32)}, NDVI rows."""
    df = pd.read_csv(path, dtype={"GEOID": str})
    days = pd.to_datetime(df["date"]).dt.day_of_year
    if ((days - FIRST_DAY) % 8 != 0).any():
        print(f"WARNING {path}: some dates are off the 8-day grid")
    df["step"] = (days - FIRST_DAY) // 8
    n_dates = df["date"].nunique()
    df = df[(df["step"] >= 0) & (df["step"] < N_STEPS)].reset_index(drop=True)   # drops Oct 31 of leap years
    print(f"{os.path.basename(path)}: {df['date'].nunique()} dates kept, {n_dates - df['date'].nunique()} dropped")
    year = int(df["date"].iloc[0][:4])

    # Steps with no image (e.g. 2022-04-07) simply stay all zeros
    counts = {}
    for fips in df["GEOID"].unique():
        counts[fips] = np.zeros((N_STEPS, len(BANDS), N_BINS))
    fips_list = df["GEOID"].tolist()
    steps = df["step"].tolist()
    for b, band in enumerate(BANDS):
        cells = df[f"{band}_histogram"].tolist()
        for i in range(len(df)):
            hist = parse_histogram(cells[i])
            if hist is None:
                raise ValueError(f"{path}: bad {band} histogram in row {i}; run src.check_exports")
            counts[fips_list[i]][steps[i], b, :] = hist

    ndvi = pd.DataFrame({"fips": df["GEOID"], "year": year, "date": df["date"],
                         "step": df["step"], "ndvi_mean": df["NDVI_mean"]})
    return year, counts, ndvi


def missing_cells(pixels):
    """True where a step-band cell counts as missing. pixels: (30, 10) pixel counts of one county-year."""
    best = pixels.max(axis=0)   # each band's highest count over the season
    # pixels == 0 on its own too: in a county with no cropland at all, best is 0 and 0 < 0.1 * 0 is False
    return (pixels == 0) | (pixels < MIN_CLEAR_SHARE * best)


def to_shares(counts, missing):
    """Counts (30, 10, 32) -> shares that sum to 1 per histogram; missing cells become all zeros."""
    shares = np.zeros(counts.shape, dtype=np.float32)
    keep = ~missing
    pixels = counts.sum(axis=2)
    # counts[keep] is (k, 32) and pixels[keep] is (k,): divide each kept histogram by its own total
    shares[keep] = counts[keep] / pixels[keep][:, None]
    return shares


def check_outputs():
    """Step 6 checks on the saved files, printed for the report."""
    saved = np.load(os.path.join(OUT_FOLDER, "histograms.npz"))
    X, keys, pixels, missing = saved["X"], list(saved["keys"]), saved["pixels"], saved["missing"]
    print("\nX shape:", X.shape, X.dtype, "| bands:", [str(band) for band in saved["bands"]])
    print("keys unique:", len(set(keys)) == len(keys), "| example:", keys[0])

    sums = X.sum(axis=3)
    print("non-missing histograms summing to 1 (+-1e-4):", np.abs(sums[~missing] - 1).max() < 1e-4,
          f"({(~missing).sum():,} cells)")
    print("missing histograms all zeros:", (sums[missing] == 0).all(), f"({missing.sum():,} cells)")
    print("missing == missing_cells(pixels):", all((missing_cells(pixels[i]) == missing[i]).all()
                                                   for i in range(len(keys))))

    zero = (pixels == 0).sum()
    print(f"missing cells: {missing.mean():.2%} of all | no pixels: {zero:,} | "
          f"low count (< {MIN_CLEAR_SHARE:.0%} of best): {missing.sum() - zero:,}")
    print("missing share by band:", {band: f"{missing[:, :, b].mean():.2%}" for b, band in enumerate(BANDS)})

    ndvi_steps = pd.read_csv(os.path.join(OUT_FOLDER, "ndvi_steps.csv"), dtype={"fips": str})
    print("ndvi_steps rows:", len(ndvi_steps), "| steps", ndvi_steps["step"].min(), "-", ndvi_steps["step"].max(),
          "| ndvi_mean blank:", ndvi_steps["ndvi_mean"].isna().sum())

    if "19153_2012" in keys:
        i = keys.index("19153_2012")
        date_16 = ndvi_steps.loc[(ndvi_steps["fips"] == "19153") & (ndvi_steps["year"] == 2012)
                                 & (ndvi_steps["step"] == 16), "date"]
        print("19153_2012 step 16:", "date", list(date_16), "| any band missing:", missing[i, 16].any(),
              "| NDVI pixels:", pixels[i, 16, NDVI], "| NDVI shares sum:", round(float(X[i, 16, NDVI].sum()), 4))
        # 2012-08-04 is step 19; the Step 2 one-image test found 4,897 b01 and 4,919 LST_Day pixels
        print("19153_2012 step 19 pixels: b01", pixels[i, 19, 0], "| LST_Day", pixels[i, 19, BANDS.index("LST_Day_1km")])

    # 2022 has no 2022-04-07 image (step 4): every band of that step must be missing
    rows_2022 = []
    for i, key in enumerate(keys):
        if key.endswith("_2022"):
            rows_2022.append(i)
    if rows_2022:
        print(f"2022 step 4 all missing: {missing[rows_2022, 4].all()} ({len(rows_2022)} county-years)")


def main():
    """Read every export CSV, build the arrays, save them, then run the checks."""
    paths = sorted(glob.glob(os.path.join(GEE_FOLDER, "hist_*.csv")))
    print(f"{len(paths)} export files in {GEE_FOLDER}")
    n = count_county_years(paths)
    print_memory_estimate(n)

    # Arrays made at full size up front, so memory never holds two copies of X
    X = np.zeros((n, N_STEPS, len(BANDS), N_BINS), dtype=np.float32)
    pixels = np.zeros((n, N_STEPS, len(BANDS)), dtype=np.int32)
    missing = np.zeros((n, N_STEPS, len(BANDS)), dtype=bool)
    keys = []
    ndvi_tables = []
    missing_rows = []
    i = 0
    for path in paths:
        year, counts, ndvi = read_file(path)
        for fips in sorted(counts):
            cell_pixels = counts[fips].sum(axis=2)
            cell_missing = missing_cells(cell_pixels)
            X[i] = to_shares(counts[fips], cell_missing)
            pixels[i] = cell_pixels
            missing[i] = cell_missing
            keys.append(f"{fips}_{year}")
            missing_rows.append({"fips": fips, "year": year, "missing_share": cell_missing.mean()})
            # The NDVI mean of a missing NDVI cell rests on too few pixels: blank it
            missing_steps = np.where(cell_missing[:, NDVI])[0]
            blank = (ndvi["fips"] == fips) & ndvi["step"].isin(missing_steps)
            ndvi.loc[blank, "ndvi_mean"] = np.nan
            i += 1
        ndvi_tables.append(ndvi)

    os.makedirs(OUT_FOLDER, exist_ok=True)
    # Compressed: most bins are zero, so the file is far smaller than X in memory
    np.savez_compressed(os.path.join(OUT_FOLDER, "histograms.npz"), X=X, keys=np.array(keys),
                        bands=np.array(BANDS), pixels=pixels, missing=missing)
    ndvi_steps = pd.concat(ndvi_tables).sort_values(["fips", "year", "step"])
    ndvi_steps.to_csv(os.path.join(OUT_FOLDER, "ndvi_steps.csv"), index=False)
    pd.DataFrame(missing_rows).sort_values(["fips", "year"]).to_csv(
        os.path.join(OUT_FOLDER, "missing.csv"), index=False)
    print(f"saved {len(keys)} county-years to {OUT_FOLDER}/")
    check_outputs()


if __name__ == "__main__":
    main()
