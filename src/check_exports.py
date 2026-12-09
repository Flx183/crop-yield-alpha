"""Checks for the Step 2 export CSVs (data/raw/gee/hist_{STATE}_{YEAR}.csv).

check_export(csv_path) checks one file and returns a summary.
main() checks every CSV in data/raw/gee/ and prints one summary row per file.

Run from the repo root:  .venv/bin/python -m src.check_exports
"""
import glob
import json
import os

import pandas as pd

from src.gee_export import BANDS, EXPORT_COLUMNS, N_BINS

GEE_FOLDER = "data/raw/gee"


def parse_histogram(cell):
    """The N_BINS counts in one histogram cell, or None if the cell is malformed."""
    if not isinstance(cell, str) or not cell.startswith("["):
        return None
    try:
        counts = json.loads(cell)   # "[0.0, 12.0, ...]" -> [0.0, 12.0, ...]
    except ValueError:
        return None
    if len(counts) != N_BINS:
        return None
    for count in counts:
        # unweighted reducer: every count is a whole number of pixels
        if count < 0 or count != int(count):
            return None
    return counts


def check_export(csv_path):
    """Run the Step 2 checks on one export CSV. Returns a dict; "problems" says what is wrong, or "ok"."""
    # GEOID as text so a leading zero would survive (none of our states has one, but stay safe)
    df = pd.read_csv(csv_path, dtype={"GEOID": str})
    summary = {"file": os.path.basename(csv_path), "rows": len(df), "dates": None, "counties": None,
               "bad_cells": None, "kept_median": None, "worst_date": None, "worst_kept": None}
    problems = []

    # Without the expected columns the other checks can't run
    if list(df.columns) != EXPORT_COLUMNS:
        summary["problems"] = "columns differ from EXPORT_COLUMNS"
        return summary
    if len(df) == 0:
        summary["problems"] = "no rows"
        return summary

    summary["dates"] = df["date"].nunique()
    summary["counties"] = df["GEOID"].nunique()
    # Every county should appear once on every date
    if len(df) != summary["dates"] * summary["counties"]:
        problems.append("rows != dates x counties")
    if df.duplicated(["GEOID", "date"]).sum() > 0:
        problems.append("duplicate (GEOID, date)")
    if not (df["GEOID"].str.len() == 5).all():
        problems.append("GEOID not 5 characters")

    bad_cells = 0
    mean_mismatch = 0
    pixels = {}   # band -> pixel count of each row (sum of the histogram counts)
    for band in BANDS:
        counts = df[f"{band}_histogram"].apply(parse_histogram)
        is_bad = counts.isna()
        bad_cells += is_bad.sum()
        pixels[band] = counts.apply(lambda c: 0 if c is None else sum(c))
        # Agreed rule: no pixels -> 32 zeros AND an empty mean. Only judge well-formed cells.
        no_pixels = pixels[band] == 0
        mean_empty = df[f"{band}_mean"].isna()
        mean_mismatch += ((no_pixels != mean_empty) & ~is_bad).sum()
    summary["bad_cells"] = int(bad_cells)
    if mean_mismatch > 0:
        problems.append(f"{mean_mismatch} rows where empty histogram and empty mean disagree")

    # Means are of clamped, squeezed values, so they must sit inside [0, 0.9999]
    means = df[[f"{band}_mean" for band in BANDS]]
    if means.min().min() < 0 or means.max().max() > 0.9999:
        problems.append("a mean is outside [0, 0.9999]")

    # Kept-pixel share: clear NDVI pixels vs the county's best date this season.
    # The best date stands in for the county's cropland pixel count, so this shows cloud loss.
    # Counties with no clear cropland on any date give 0/0 = NaN and are skipped by median().
    ndvi_pixels = pixels["NDVI"]
    county_best = ndvi_pixels.groupby(df["GEOID"]).transform("max")
    kept = ndvi_pixels / county_best
    summary["kept_median"] = round(kept.median(), 3)
    kept_by_date = kept.groupby(df["date"]).median()
    summary["worst_date"] = kept_by_date.idxmin()
    summary["worst_kept"] = round(kept_by_date.min(), 3)

    summary["problems"] = "; ".join(problems) if problems else "ok"
    return summary


def main():
    """Check every export CSV in data/raw/gee/ and print one summary row per file."""
    paths = sorted(glob.glob(os.path.join(GEE_FOLDER, "hist_*.csv")))
    print(f"{len(paths)} export files in {GEE_FOLDER}")
    summaries = []
    for path in paths:
        # Show progress: 253 files take a few minutes
        print("checking", os.path.basename(path))
        summaries.append(check_export(path))
    table = pd.DataFrame(summaries)
    print()
    print(table.to_string(index=False))
    n_problem_files = (table["problems"] != "ok").sum()
    print(f"\n{len(table)} files checked, {n_problem_files} with problems")


if __name__ == "__main__":
    main()
