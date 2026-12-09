"""Step 7: master table, one row per (county, year, crop): yield, trend, anomaly and satellite summaries.

Inputs: data/raw/county_yields.csv (Step 3), data/processed/ndvi_steps.csv and missing.csv (Step 6).
Output: data/processed/master.csv with columns
  fips, year, crop, yield, acres, trend, anomaly, anomaly_pct, ndvi_6, ndvi_7, ndvi_8, ndvi_9,
  missing_share, state_fips
  trend          straight line fitted ONLY on the county-crop's years before this year (needs at least
                 5 of them, from 1990 on), evaluated at this year. Past years only, so no future season
                 leaks into the target.
  anomaly        yield - trend;  anomaly_pct = anomaly / trend
  ndvi_6..ndvi_9 mean of the step NDVI means whose date falls in June..September (missing steps skipped)
  missing_share  share of the county-year's 300 step-band cells that are missing (Step 6)
Kept: years 2003 to 2025, and only county-crop series with at least 10 yield years in 2003-2025.
Every kept yield row stays, even where satellite data is not there (its satellite columns are empty).

Run from the repo root:  .venv/bin/python -m src.build_master
"""
import numpy as np
import pandas as pd

YIELDS = "data/raw/county_yields.csv"
NDVI_STEPS = "data/processed/ndvi_steps.csv"
MISSING = "data/processed/missing.csv"
OUTPUT = "data/processed/master.csv"
MIN_PAST_YEARS = 5      # a trend needs at least 5 past yield years
FIRST_YEAR = 2003       # satellite years 2003 to 2025
LAST_YEAR = 2025
MIN_SERIES_YEARS = 10   # drop county-crop series with fewer yield years than this in 2003-2025
NDVI_MONTHS = [6, 7, 8, 9]
COLUMNS = ["fips", "year", "crop", "yield", "acres", "trend", "anomaly", "anomaly_pct",
           "ndvi_6", "ndvi_7", "ndvi_8", "ndvi_9", "missing_share", "state_fips"]


def trend_for_year(years, yields, year):
    """Straight-line trend at `year`, fitted only on the years before it. NaN with fewer than MIN_PAST_YEARS."""
    past = years < year
    if past.sum() < MIN_PAST_YEARS:
        return np.nan
    slope, intercept = np.polyfit(years[past], yields[past], 1)
    return slope * year + intercept


def add_trend(table):
    """trend, anomaly and anomaly_pct for every row, fitting each county-crop series on its own."""
    table = table.sort_values(["fips", "crop", "year"]).reset_index(drop=True)
    trends = np.full(len(table), np.nan)
    for _, series in table.groupby(["fips", "crop"]):
        years = series["year"].to_numpy()
        values = series["yield"].to_numpy()
        for row, year in zip(series.index, years):
            trends[row] = trend_for_year(years, values, year)
    table["trend"] = trends
    table["anomaly"] = table["yield"] - table["trend"]
    table["anomaly_pct"] = table["anomaly"] / table["trend"]
    return table


def keep_long_series(table):
    """Years 2003-2025 only, and only county-crop series with at least MIN_SERIES_YEARS yields there."""
    table = table[(table["year"] >= FIRST_YEAR) & (table["year"] <= LAST_YEAR)]
    n_years = table.groupby(["fips", "crop"])["year"].transform("count")
    kept = table[n_years >= MIN_SERIES_YEARS]
    n_series = table.groupby(["fips", "crop"]).ngroups
    n_kept = kept.groupby(["fips", "crop"]).ngroups
    print(f"series 2003-2025: {n_series}, kept {n_kept}, dropped {n_series - n_kept} "
          f"(fewer than {MIN_SERIES_YEARS} yield years) = {len(table) - len(kept)} rows")
    return kept


def monthly_ndvi(ndvi_steps):
    """ndvi_6..ndvi_9 per (fips, year): mean of the step NDVI means in each month."""
    df = ndvi_steps.copy()
    df["month"] = pd.to_datetime(df["date"]).dt.month
    df = df[df["month"].isin(NDVI_MONTHS)]
    # mean() skips blank (missing) steps; a month with only blank steps stays empty
    wide = df.groupby(["fips", "year", "month"])["ndvi_mean"].mean().unstack("month")
    wide = wide.reindex(columns=NDVI_MONTHS)   # keep all four columns even if a month has no data
    wide.columns = [f"ndvi_{month}" for month in NDVI_MONTHS]
    return wide.reset_index()


def build_master():
    """Yields + trend + anomaly, then the satellite summaries joined on (fips, year)."""
    yields = pd.read_csv(YIELDS, dtype={"fips": str})
    # Trend first, on all years from 1990, so 2003 already has 13 past years to fit on
    table = keep_long_series(add_trend(yields))
    ndvi = monthly_ndvi(pd.read_csv(NDVI_STEPS, dtype={"fips": str}))
    missing = pd.read_csv(MISSING, dtype={"fips": str})
    # Left merges: every yield row stays, even where the satellite data is not there (yet)
    table = table.merge(ndvi, on=["fips", "year"], how="left")
    table = table.merge(missing, on=["fips", "year"], how="left")
    table["state_fips"] = table["fips"].str[:2]
    return table[COLUMNS].reset_index(drop=True)


def check_master(table):
    """Step 7 checks, printed for the report."""
    test = trend_for_year(np.array([1, 2, 3, 4, 5]), np.array([170, 175, 172, 182, 186]), 6)
    print(f"trend test: years 1-5 -> year 6 = {test:.1f} (expect 188.7): {round(test, 1) == 188.7}")
    too_short = trend_for_year(np.array([1, 2, 3, 4]), np.array([170, 175, 172, 182]), 5)
    print("trend with only 4 past years is NaN:", np.isnan(too_short))

    print("\nrows:", len(table), "| years", table["year"].min(), "-", table["year"].max(),
          "| duplicates on (fips, year, crop):", table.duplicated(["fips", "year", "crop"]).sum())
    print("anomaly_pct range:", round(table["anomaly_pct"].min(), 3), "to", round(table["anomaly_pct"].max(), 3))

    by_year = table.groupby(["year", "crop"])["anomaly_pct"].mean().unstack("crop")
    print("\nmean anomaly_pct by year:")
    print(by_year.round(3).to_string())

    print("\nshare of NaN per column:")
    print(table.isna().mean().round(3).to_string())


def main():
    """Build, save, check."""
    table = build_master()
    table.to_csv(OUTPUT, index=False)
    print(f"saved {len(table)} rows to {OUTPUT}\n")
    check_master(table)


if __name__ == "__main__":
    main()
