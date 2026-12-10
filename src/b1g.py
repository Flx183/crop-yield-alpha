"""Phase 3 Step 0: B1G, a quick INFO test (not in the CNN bar).

B1G = B1 (monthly NDVI of the usable steps, rule 3b) plus monthly gridMET air temperature (tmmx, tmmn), also
rule 3b. Same rows, folds and step rule as B1.
Question: B1T (B1 + MODIS LST) beat B1 for corn early and soy from SEP. Is that LST seeing crop stress
(canopy heat) that air temperature misses, or is it just temperature? If B1G does as well as B1T, it is
mostly temperature.

gridMET month rule: a month is usable for a report only if its last day + GRIDMET_LAG_DAYS < the release date
of the TEST year's report (AUG gets Jun, Jul; SEP and later get Jun, Jul, Aug), and the same months are used
for the train rows, like the satellite steps.

Output: results/predictions/B1G.csv (evaluate.py format, JAN = copy of NOV).
Run from the repo root:  .venv/bin/python -m src.b1g
"""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src import evaluate, features
from src.baselines import FIT_REPORTS, folds
from src.gee_gridmet import GRIDMET_FOLDER

GRIDMET_LAG_DAYS = 2     # gridMET daily data appear about 1-2 days late
GRIDMET_MONTHS = [6, 7, 8]


def load_gridmet_monthly():
    """Wide table, one row per (fips, year): tmmx_<m>, tmmn_<m> in deg C for June, July, August."""
    paths = sorted(glob.glob(os.path.join(GRIDMET_FOLDER, "gridmet_*.csv")))
    raw = pd.concat([pd.read_csv(p, dtype={"GEOID": str}) for p in paths], ignore_index=True)
    raw = raw.rename(columns={"GEOID": "fips"})
    wide = raw.pivot(index=["fips", "year"], columns="month", values=["tmmx", "tmmn"]) - features.KELVIN
    wide.columns = [f"{var}_{month}" for var, month in wide.columns]
    return wide


def gridmet_months(year, report, report_dates):
    """gridMET months usable at this year's report: last day of the month + GRIDMET_LAG_DAYS < release."""
    release = report_dates[(year, report)]
    usable = []
    for month in GRIDMET_MONTHS:
        last_day = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
        if last_day + pd.Timedelta(days=GRIDMET_LAG_DAYS) < release:
            usable.append(month)
    return usable


def b1g_fold(rows, tables, gridmet, steps, months, test_year):
    """Train and test tables of one B1G fold: B1's monthly NDVI plus the usable gridMET months, every column
    rule 3b (features.detrend_past; columns are detrended one by one, so adding columns leaves B1's alone).
    months=[] gives exactly B1's table (used as a check)."""
    groups = features.month_steps(test_year, steps)
    feats = features.monthly_ndvi(tables, groups)
    air = [f"{var}_{m}" for var in ["tmmx", "tmmn"] for m in months]
    if air:
        feats = feats.join(gridmet[air], how="left")
    cols = list(feats.columns)
    table = rows[features.ROW_COLS].merge(feats.reset_index(), on=["fips", "year"], how="left")
    table, n_filled = features.detrend_past(table, cols, test_year)
    train = table[table["year"] < test_year].reset_index(drop=True)
    test = table[table["year"] == test_year].reset_index(drop=True)
    return train, test, cols, n_filled


def run_b1g(master, tables, gridmet, report_dates):
    """B1G for every fold, and B1 rebuilt by the same code (months=[]) to check it matches B1.csv."""
    preds, info = [], []
    for crop, year, report in folds(report_dates):
        rows, _ = features.fold_rows(master, crop, year)
        weights = features.weight_acres(master, crop, year)
        steps = features.available_steps(year, report, report_dates)
        months = gridmet_months(year, report, report_dates)
        for model, use in [("B1G", months), ("B1_check", [])]:
            train, test, cols, n_filled = b1g_fold(rows, tables, gridmet, steps, use, year)
            fit = LinearRegression().fit(train[cols], train["anomaly"])
            preds.append(evaluate.prediction_rows(model, crop, report, test, fit.predict(test[cols]), weights))
            info.append({"model": model, "crop": crop, "report": report, "test_year": year, "months": use,
                         "n_features": len(cols), "nan_filled": n_filled})
    preds = features.copy_nov_to_jan(pd.concat(preds, ignore_index=True), report_dates)
    return preds, pd.DataFrame(info)


def main():
    master = features.load_master()
    report_dates = features.load_report_dates()
    X, keys = features.load_histograms()
    tables = features.step_tables(features.load_ndvi_steps(), X, keys)
    del X
    gridmet = load_gridmet_monthly()
    preds, info = run_b1g(master, tables, gridmet, report_dates)

    # Checks: B1 rebuilt == B1.csv; same rows as Phase 2; months per report as the rule says
    old = evaluate.load_predictions(["B1", "B1T", "B2D", "B0"])
    b1 = old[old["model"] == "B1"].set_index(evaluate.ROW_KEY)["pred_anomaly"]
    mine = preds[preds["model"] == "B1_check"].set_index(evaluate.ROW_KEY)["pred_anomaly"]
    diff = float((mine - b1.loc[mine.index]).abs().max())
    b1g = preds[preds["model"] == "B1G"]
    try:
        evaluate.check_same_rows(pd.concat([old, b1g]))
        same_rows = True
    except ValueError as err:
        print("ROW MISMATCH:", err)
        same_rows = False
    fills = info.groupby("model")["nan_filled"].sum()
    info = info[info["model"] == "B1G"]
    months = info.groupby("report", sort=False)["months"].apply(lambda m: sorted({tuple(x) for x in m}))
    want = {"AUG": [(6, 7)], "SEP": [(6, 7, 8)], "OCT": [(6, 7, 8)], "NOV": [(6, 7, 8)]}
    features.print_checks([
        ("B1 rebuilt by the B1G code vs B1.csv", "max diff < 1e-6", f"{diff:.1e}", diff < 1e-6),
        ("B1G rows == B0, B1, B1T, B2D rows", "identical", same_rows, same_rows),
        ("gridMET months per report", str(want), months.to_dict(), months.to_dict() == want),
        ("gridMET cells filled with 0 (B1G fills - B1 fills)", "0 (full coverage)",
         int(fills["B1G"] - fills["B1_check"]), fills["B1G"] == fills["B1_check"]),
    ])
    evaluate.save_predictions(b1g)

    both = pd.concat([old[old["model"].isin(["B1", "B1T"])], b1g])
    scores = evaluate.county_scores(both)
    bias = evaluate.bias_table(both)
    by_year = evaluate.county_year_scores(both)
    pd.set_option("display.width", 200)
    for name, table, value in [("County OOS R2", scores, "oos_r2"),
                               ("Mean county error (bu/acre)", bias, "mean_error"),
                               ("Slope of yearly mean error vs test year (bu/acre/yr)", bias, "error_slope_per_year"),
                               ("Same slope without 2012", bias, "error_slope_no2012")]:
        wide = table.pivot_table(index=["crop", "report"], columns="model", values=value, sort=False)
        print(f"\n{name}:")
        print(wide[["B1", "B1T", "B1G"]].drop(index="JAN", level="report").round(3).to_string())
    print("\nYears with lower county RMSE:")
    for model, rival in [("B1G", "B1"), ("B1G", "B1T")]:
        head = evaluate.years_better(by_year, model, rival)
        head = head[head["report"].isin(FIT_REPORTS)]
        print(f"{model} vs {rival}: " + ", ".join(f"{c} {r} {k}/{n}" for c, r, k, n in
                                                 zip(head["crop"], head["report"], head["wins"], head["n"])))


if __name__ == "__main__":
    main()
