"""Phase 2 Steps 3-4: the baselines the CNN must beat. One model per crop x report, expanding window by year.

  B0      trend only: pred_anomaly = 0 (forecast = the county's past-only trend)
  B1      OLS of anomaly on monthly NDVI (Jun..Sep, usable steps only), county-relative by rule 3b
  B1T     B1 plus monthly mean LST_Day and LST_Night, rule 3b
  B1_v1   B1 with rule 3 (past-only demeaning only), kept for the record: biased upward because NDVI drifts
  B1T_v1  B1T with rule 3, kept for the record
  B2      XGBoost on the raw flattened histograms of every usable step (fixed settings, no tuning)
  B2D     XGBoost, same settings, on the flattened histograms of the usable steps starting on or after
          June 1, every column county-relative by rule 3b (B2 used March-May night LST to recognise 2012)
Rule 3b (features.detrend_past): x - county mean - b * (year - county mean year), with one pooled past-only
slope b per feature and fold, so features are detrended like the target.

Test years 2008-2025, each trained on years < test year only (first train set 2003-2007).
Fitted reports: AUG, SEP, OCT, NOV (no OCT report in 2013 and 2025). JAN = copy of NOV: both have the same
usable steps every year (features.copy_nov_to_jan checks it). Every model predicts the rows of
features.fold_rows, so all models are scored on the same rows.

Outputs: results/predictions/<model>.csv (evaluate.py format), results/04_linear_coefs.csv,
         results/04_fold_info.csv, results/04_xgb_gain.csv (top 200 columns per model x crop x report)
Run from the repo root:
  .venv/bin/python -m src.baselines linear          B0, B1, B1T, B1_v1, B1T_v1, then the Step 3 checks
  .venv/bin/python -m src.baselines time_xgb B2D    time one fit of a tree model and estimate the full run
  .venv/bin/python -m src.baselines xgb B2D         a tree model (B2 or B2D), then its checks. Finished
                                                    crop x report parts are kept in
                                                    results/predictions/<model>_parts and skipped on a
                                                    restart; progress in results/logs/<model>_run.log
  .venv/bin/python -m src.baselines report          county + national scoreboards, bias, extra checks
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

from src import evaluate, features

FIRST_YEAR = 2003
MIN_TRAIN_YEARS = 5
TEST_YEARS = list(range(FIRST_YEAR + MIN_TRAIN_YEARS, 2026))   # 2008..2025
FIT_REPORTS = ["AUG", "SEP", "OCT", "NOV"]                     # JAN is a copy of NOV
LINEAR_MODELS = [("B1", False, True), ("B1T", True, True),     # (name, with LST, rule 3b)
                 ("B1_v1", False, False), ("B1T_v1", True, False)]
MODELS = ["B0", "B1_v1", "B1T_v1", "B1", "B1T", "B2", "B2D"]   # display order
BAR_MODELS = ["B0", "B1", "B1T", "B2", "B2D"]                  # the CNN bar ignores the biased v1 models
COEFS_FILE = "results/04_linear_coefs.csv"
FOLD_INFO_FILE = "results/04_fold_info.csv"
GAIN_FILE = "results/04_xgb_gain.csv"
TOP_GAIN = 200            # gain rows kept per model x crop x report
XGB_SETTINGS = dict(n_estimators=400, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.3,
                    min_child_weight=20, tree_method="hist", n_jobs=-1, random_state=0)
NAME_YEAR = 2013          # calendar used to date feature names (a non-leap year)


def folds(report_dates):
    """Every (crop, test_year, report) to fit, in a fixed order; skips reports that did not happen."""
    out = []
    for crop in features.CROPS:
        for year in TEST_YEARS:
            for report in FIT_REPORTS:
                if (year, report) in report_dates:
                    out.append((crop, year, report))
    return out


# ---------- B0 and the linear models ----------

def run_linear(master, tables, report_dates):
    """B0 and every LINEAR_MODELS model for every fold. Returns predictions (JAN added), coefficients, fold info."""
    preds, coefs, info_rows = [], [], []
    for crop, year, report in folds(report_dates):
        rows, info = features.fold_rows(master, crop, year)
        weights = features.weight_acres(master, crop, year)
        steps = features.available_steps(year, report, report_dates)
        for model, with_lst, detrend in LINEAR_MODELS:
            train, test, cols, n_filled = features.linear_fold(rows, tables, steps, year, with_lst, detrend)
            fit = LinearRegression().fit(train[cols], train["anomaly"])
            preds.append(evaluate.prediction_rows(model, crop, report, test, fit.predict(test[cols]), weights))
            for name, value in [("intercept", fit.intercept_)] + list(zip(cols, fit.coef_)):
                coefs.append({"model": model, "crop": crop, "report": report, "test_year": year,
                              "feature": name, "coef": value})
            info_rows.append({"model": model, "crop": crop, "report": report, "test_year": year,
                              "n_train": len(train), "n_test": len(test), "n_features": len(cols),
                              "last_step": steps[-1], "nan_filled": n_filled, **info})
        # B0 predicts 0 on the same test rows
        preds.append(evaluate.prediction_rows("B0", crop, report, test, np.zeros(len(test)), weights))
    preds = features.copy_nov_to_jan(pd.concat(preds, ignore_index=True), report_dates)
    return preds, pd.DataFrame(coefs), pd.DataFrame(info_rows)


# ---------- tree models: B2, B2D ----------

def flat_matrix(X, keys):
    """The full 30-step flat histogram matrix, built once, and {"fips_year": row number}."""
    return features.flat_hist(X, list(range(features.N_STEPS))), {key: i for i, key in enumerate(keys)}


def xgb_steps(model, year, steps):
    """Steps a tree model uses: B2 every usable step; B2D only those starting on or after June 1."""
    if model == "B2D":
        return [step for step in steps if features.step_start(year, step) >= pd.Timestamp(year=year, month=6, day=1)]
    return steps


def xgb_fold(model, flat, key_row, rows, steps, year):
    """Train and test matrices of one tree-model fold, and the first column's index in the full matrix.
    The steps used are consecutive, so their columns are one slice of the full matrix.
    B2 uses the raw shares (missing cells NaN); B2D makes every column county-relative with rule 3b."""
    used = xgb_steps(model, year, steps)
    if used != list(range(used[0], used[0] + len(used))):
        raise ValueError("the steps used are not consecutive")
    first, last = used[0] * features.PER_STEP, (used[-1] + 1) * features.PER_STEP
    index = np.array([key_row[f"{fips}_{row_year}"] for fips, row_year in zip(rows["fips"], rows["year"])])
    X = flat[index, first:last]
    if model == "B2D":
        table = pd.DataFrame(X)
        cols = list(table.columns)
        table["fips"], table["year"] = rows["fips"].to_numpy(), rows["year"].to_numpy()
        table, _ = features.detrend_past(table, cols, year)
        X = table[cols].to_numpy(dtype=np.float32)
    is_train = (rows["year"] < year).to_numpy()
    return X[is_train], X[~is_train], first


def fit_xgb(X_train, y_train):
    """XGBoost with the fixed settings (no tuning). NaN cells go down XGBoost's missing branch."""
    return XGBRegressor(**XGB_SETTINGS).fit(X_train, y_train)


def log(model, message):
    """Print a timestamped line and append it to results/logs/<model>_run.log."""
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}"
    print(line, flush=True)
    os.makedirs("results/logs", exist_ok=True)
    with open(f"results/logs/{model.lower()}_run.log", "a") as f:
        f.write(line + "\n")


def part_path(model, kind, crop, report):
    """File of one finished crop x report part of a tree model: kind = preds, gain or info."""
    # follows evaluate.PRED_FOLDER, so a rebuild (src/rebuild_v2.py) can write to its own folder
    return os.path.join(evaluate.PRED_FOLDER, f"{model}_parts", f"{kind}_{crop}_{report}.csv")


def write_atomic(table, path):
    """Write a CSV through a temporary file, so a crash never leaves a half-written file that looks finished."""
    table.to_csv(path + ".tmp", index=False, float_format="%.10g")
    os.replace(path + ".tmp", path)


def run_xgb_part(model, master, flat, key_row, report_dates, crop, report):
    """One tree model for one crop x report over every test year. Returns predictions, gains, fold info."""
    preds, gains, info_rows = [], [], []
    for year in TEST_YEARS:
        if (year, report) not in report_dates:
            continue
        start = time.time()
        rows, _ = features.fold_rows(master, crop, year)
        weights = features.weight_acres(master, crop, year)
        steps = features.available_steps(year, report, report_dates)
        X_train, X_test, first = xgb_fold(model, flat, key_row, rows, steps, year)
        train, test = rows[rows["year"] < year], rows[rows["year"] == year]
        fit = fit_xgb(X_train, train["anomaly"])
        preds.append(evaluate.prediction_rows(model, crop, report, test, fit.predict(X_test), weights))
        for name, gain in fit.get_booster().get_score(importance_type="gain").items():
            gains.append({"crop": crop, "report": report, "test_year": year,
                          "column": first + int(name[1:]), "gain": gain})   # index in the full 30-step matrix
        info_rows.append({"model": model, "crop": crop, "report": report, "test_year": year,
                          "n_train": len(train), "n_test": len(test), "n_features": X_train.shape[1],
                          "last_step": steps[-1]})
        log(model, f"  {crop} {report} {year}: train {X_train.shape}, {time.time() - start:.0f} s")
    return pd.concat(preds, ignore_index=True), pd.DataFrame(gains), pd.DataFrame(info_rows)


def run_xgb(model, master, flat, key_row, report_dates):
    """A tree model for every crop x report, each part saved as soon as it is done; finished parts are
    skipped on a restart (delete results/predictions/<model>_parts to start over).
    Returns all predictions (JAN added), gain per (fold, column), fold info."""
    os.makedirs(os.path.dirname(part_path(model, "preds", "corn", "AUG")), exist_ok=True)
    start = time.time()
    for crop in features.CROPS:
        for report in FIT_REPORTS:
            if os.path.exists(part_path(model, "preds", crop, report)):
                log(model, f"skip {crop} {report}: already done")
                continue
            log(model, f"start {crop} {report}")
            preds, gains, info = run_xgb_part(model, master, flat, key_row, report_dates, crop, report)
            write_atomic(gains, part_path(model, "gain", crop, report))
            write_atomic(info, part_path(model, "info", crop, report))
            write_atomic(preds, part_path(model, "preds", crop, report))   # last: marks the part as finished
            log(model, f"saved {crop} {report} ({(time.time() - start) / 60:.1f} min since this run started)")
    parts = {kind: [] for kind in ["preds", "gain", "info"]}
    for crop in features.CROPS:
        for report in FIT_REPORTS:
            for kind in parts:
                parts[kind].append(pd.read_csv(part_path(model, kind, crop, report),
                                               dtype={"fips": str, "state_fips": str}))
    preds = features.copy_nov_to_jan(pd.concat(parts["preds"], ignore_index=True), report_dates)
    return preds, pd.concat(parts["gain"], ignore_index=True), pd.concat(parts["info"], ignore_index=True)


def mean_gain(model, gains, report_dates):
    """Top TOP_GAIN columns per crop x report by mean gain over that report's folds (0 where a fold did not
    use the column), with each column in words."""
    n_folds = {}
    for crop, _, report in folds(report_dates):
        n_folds[(crop, report)] = n_folds.get((crop, report), 0) + 1
    table = gains.groupby(["crop", "report", "column"])["gain"].agg(["sum", "count"]).reset_index()
    table["mean_gain"] = table["sum"] / [n_folds[(c, r)] for c, r in zip(table["crop"], table["report"])]
    table = table.sort_values("mean_gain", ascending=False).groupby(["crop", "report"]).head(TOP_GAIN)
    names = [features.flat_name(column, NAME_YEAR) for column in table["column"]]
    table["band"], table["step_start"], table["bin"], table["bin_range"] = zip(*names)
    table = table.rename(columns={"count": "n_folds_used"}).assign(model=model)
    return evaluate.sort_reports(table[["model", "crop", "report", "column", "band", "step_start", "bin",
                                        "bin_range", "mean_gain", "n_folds_used"]])


def time_one_xgb(model, master, flat, key_row, report_dates):
    """Time the biggest fit of a tree model (corn, NOV = JAN features, 2025) and scale it to every fold by
    train rows x feature columns (XGBoost's hist method works through every row of every column)."""
    rows, _ = features.fold_rows(master, "corn", 2025)
    steps = features.available_steps(2025, "NOV", report_dates)
    start = time.time()
    X_train, _, _ = xgb_fold(model, flat, key_row, rows, steps, 2025)
    fit_xgb(X_train, rows.loc[rows["year"] < 2025, "anomaly"])
    seconds = time.time() - start
    size = 0
    for crop, year, report in folds(report_dates):
        fold, _ = features.fold_rows(master, crop, year)
        n_steps = len(xgb_steps(model, year, features.available_steps(year, report, report_dates)))
        size += (fold["year"] < year).sum() * n_steps * features.PER_STEP
    estimate = seconds * size / (X_train.shape[0] * X_train.shape[1]) / 60
    print(f"{model} one fit (features + fit), corn NOV/JAN 2025: train {X_train.shape} -> {seconds:.1f} s")
    print(f"{len(folds(report_dates))} fits: estimated {estimate:.0f} minutes; "
          f"B2 took 1.5x its estimate, so expect up to {1.5 * estimate:.0f} minutes")


# ---------- saving and checks ----------

def save_rows(table, path):
    """Add this run's rows to a results table, replacing older rows of the same models."""
    if os.path.exists(path):
        old = pd.read_csv(path)
        table = pd.concat([old[~old["model"].isin(table["model"].unique())], table], ignore_index=True)
    table.to_csv(path, index=False)


def row_count_check(preds):
    """Check row: every model has the same rows (rule 4), with the row count."""
    try:
        evaluate.check_same_rows(preds)
        same = True
    except ValueError as err:
        print("ROW MISMATCH:", err)
        same = False
    models = [m for m in MODELS if m in set(preds["model"])]
    n = preds.groupby("model").size()
    return ("same rows for every model, per crop x report x year", f"identical for {', '.join(models)}",
            f"identical: {same}; {n.iloc[0]:,} rows per model", same)


def linear_checks(preds, coefs, info):
    """Step 3 checks and tables."""
    scores = evaluate.county_scores(preds)
    s = scores.set_index(["model", "crop", "report"])
    checks = [row_count_check(preds)]
    b0 = scores[scores["model"] == "B0"]["oos_r2"]
    checks.append(("B0 OOS R2", "0 exactly, every crop x report", f"{sorted(set(b0))}", (b0 == 0).all()))
    got = [s.loc[("B1", "corn", r), "oos_r2"] for r in ["SEP", "OCT", "NOV", "JAN"]]
    checks.append(("B1 corn OOS R2 at SEP/OCT/NOV/JAN", "> 0 at all 4", ", ".join(f"{g:.3f}" for g in got),
                   all(g > 0 for g in got)))
    july = coefs[(coefs["model"] == "B1") & (coefs["crop"] == "corn") & (coefs["report"] == "AUG")
                 & (coefs["feature"] == "ndvi_7")]["coef"]
    checks.append(("B1 corn AUG coef on July NDVI", "positive",
                   f"positive in {(july > 0).sum()} of {len(july)} folds, median {july.median():.1f} bu/acre per NDVI unit",
                   (july > 0).all()))
    linear = ["B0"] + [name for name, _, _ in LINEAR_MODELS]
    jan_nov = all(np.isclose(s.loc[(m, c, "JAN")], s.loc[(m, c, "NOV")], equal_nan=True).all()
                  for m in linear for c in features.CROPS)
    checks.append(("county scores JAN == NOV (copied)", "identical", jan_nov, jan_nov))
    worst = scores["oos_r2"].max()
    checks.append(("any county OOS R2 above 0.5 (suspicious)", "none", f"max {worst:.3f}", worst <= 0.5))
    if worst > 0.5:
        checks += features.leakage_checks()
    features.print_checks(checks)
    print("\nCounty scoreboard (pooled over 2008-2025):")
    print(scores.round(3).to_string(index=False))
    fills = info.groupby("model")["nan_filled"].sum().to_dict()
    print(f"\nNaN months filled with 0, per model: {fills}")
    return scores


def xgb_checks(model, gain_table, info):
    """Step 4 checks and tables for one tree model."""
    preds = evaluate.load_predictions()
    features.print_checks([row_count_check(preds)])
    print(f"\n{model} feature count per report (steps x 10 bands x 16 bins):")
    print(info.groupby("report", sort=False)["n_features"].agg(["min", "max"]).to_string())
    top = gain_table[(gain_table["crop"] == "corn") & (gain_table["report"] == "SEP")].nlargest(10, "mean_gain")
    print(f"\n{model} top 10 features by mean gain, corn SEP (step dates in the {NAME_YEAR} calendar):")
    print(top[["band", "step_start", "bin", "bin_range", "mean_gain", "n_folds_used"]].round(1).to_string(index=False))


# ---------- report ----------

def wide(table, value, models):
    """crop x report rows, one column per model (in `models` order), reports in release order."""
    table = table[table["model"].isin(models)]
    out = table.pivot_table(index=["crop", "report"], columns="model", values=value, aggfunc="first", sort=False)
    return out[[m for m in models if m in out.columns]]


def k_of_n(k, n, p):
    """'k/n (p=...)' text for a table cell."""
    return f"{k}/{n} (p={p:.3f})"


def report():
    """Scoreboards and checks for review: county, bias, extra checks, national, direction, CNN bar."""
    preds = evaluate.load_predictions()
    coefs = pd.read_csv(COEFS_FILE)
    models = [m for m in MODELS if m in set(preds["model"])]
    fixed = [m for m in models if not m.endswith("_v1")]
    scores = evaluate.county_scores(preds)
    by_year = evaluate.county_year_scores(preds)
    pd.set_option("display.width", 250)
    features.print_checks([row_count_check(preds)])

    print("\n== County OOS R2 / RMSE, pooled 2008-2025 (JAN = NOV copies) ==")
    for value in ["oos_r2", "rmse"]:
        print(f"\n{value}:")
        print(wide(scores, value, models).drop(index="JAN", level="report").round(3).to_string())

    print("\n== Bias: mean county error (pred - actual, bu/acre) and its slope vs test year (bu/acre per year) ==")
    bias = evaluate.bias_table(preds)
    for value in ["mean_error", "error_slope_per_year", "error_slope_no2012"]:
        print(f"\n{value}:")
        print(wide(bias, value, models).drop(index="JAN", level="report").round(2).to_string())

    print("\n== Beats B0 in k of n years (per-year county RMSE), one-sided binomial p ==")
    scores["beats_b0"] = [k_of_n(k, n, p) for k, n, p in zip(scores["beats_b0_k"], scores["beats_b0_n"],
                                                             scores["beats_b0_p"])]
    print(wide(scores, "beats_b0", [m for m in models if m != "B0"]).to_string())

    print("\n== County OOS R2 without 2012 ==")
    no_2012 = evaluate.county_scores(preds[preds["test_year"] != 2012])
    print(wide(no_2012, "oos_r2", models).drop(index="JAN", level="report").round(3).to_string())

    print("\n== Head to head: years with lower county RMSE (JAN = NOV) ==")
    for model, rival in [("B1T", "B1"), ("B1", "B1_v1"), ("B1T", "B1T_v1"), ("B2D", "B2"), ("B2D", "B1T")]:
        if model in models and rival in models:
            head = evaluate.years_better(by_year, model, rival)
            head = head[head["report"] != "JAN"]
            print(f"{model} vs {rival}: " + ", ".join(f"{c} {r} {k}/{n}" for c, r, k, n in
                                                     zip(head["crop"], head["report"], head["wins"], head["n"])))

    print("\n== B1T corn coefficients on July LST (deg C), over folds; expected negative ==")
    lst = coefs[(coefs["model"] == "B1T") & (coefs["crop"] == "corn")
                & coefs["feature"].isin(["lst_day_7", "lst_night_7"])]
    print(lst.groupby(["report", "feature"], sort=False)["coef"].agg(
        negative=lambda c: f"{(c < 0).sum()}/{len(c)}", median="median", lo="min", hi="max").round(2).to_string())

    print("\n== National forecast vs January truth (bu/acre); beats USDA n/a at JAN (USDA = truth) ==")
    nat_annual, usda = evaluate.load_national_inputs()
    nat = evaluate.national_forecasts(preds, nat_annual, usda)
    nat_scores = evaluate.national_scores(nat)
    nat_scores["beats_usda"] = [k_of_n(int(k), n, p) if k == k else "n/a" for k, n, p in
                                zip(nat_scores["beats_usda_k"], nat_scores["beats_usda_n"], nat_scores["beats_usda_p"])]
    for value in ["rmse", "mae", "beats_usda"]:
        print(f"\n{value}:")
        table = wide(nat_scores, value, models + ["ORACLE", "USDA"])
        print(table.to_string() if value == "beats_usda" else table.round(2).to_string())

    print("\n== Direction preview (INFO): sign(nat_pred - USDA previous) vs sign of USDA's revision ==")
    events = evaluate.direction_events(nat, usda)
    preview = evaluate.direction_preview(events)
    preview["hits"] = [k_of_n(k, n, p) for k, n, p in zip(preview["hits"], preview["n"], preview["p"])]
    print(wide(preview, "hits", fixed + ["ORACLE"]).to_string())
    print(f"n includes {preview['n_prev_skipped'].max()} marked events per model and crop "
          "(NOV vs SEP in 2013 and 2025, no OCT report; Phase 1 skipped them)")

    print("\n== CNN bar: best county RMSE among", ", ".join(m for m in BAR_MODELS if m in models),
          "| best national RMSE among all models except ORACLE and USDA ==")
    print(evaluate.cnn_bar(scores, nat_scores, BAR_MODELS).round(3).to_string(index=False))


def main():
    """linear | time_xgb <model> | xgb <model> | report (see the module docstring)."""
    what = sys.argv[1] if len(sys.argv) > 1 else "linear"
    model = sys.argv[2] if len(sys.argv) > 2 else "B2"
    if what == "report":
        report()
        return
    master = features.load_master()
    report_dates = features.load_report_dates()
    X, keys = features.load_histograms()
    start = time.time()
    if what == "linear":
        tables = features.step_tables(features.load_ndvi_steps(), X, keys)
        del X   # only the per-step tables are needed from here on
        preds, coefs, info = run_linear(master, tables, report_dates)
        evaluate.save_predictions(preds)
        coefs.to_csv(COEFS_FILE, index=False)
        save_rows(info, FOLD_INFO_FILE)
        print(f"linear models done in {time.time() - start:.0f} s: {len(preds):,} prediction rows\n")
        linear_checks(preds, coefs, info)
    elif what in ("time_xgb", "xgb"):
        flat, key_row = flat_matrix(X, keys)
        del X   # the flat matrix holds everything the tree models need
        if what == "time_xgb":
            time_one_xgb(model, master, flat, key_row, report_dates)
            return
        preds, gains, info = run_xgb(model, master, flat, key_row, report_dates)
        gain_table = mean_gain(model, gains, report_dates)
        evaluate.save_predictions(preds)
        save_rows(gain_table, GAIN_FILE)
        save_rows(info, FOLD_INFO_FILE)
        log(model, f"{model} done in {(time.time() - start) / 60:.1f} minutes: {len(preds):,} prediction rows")
        xgb_checks(model, gain_table, info)


if __name__ == "__main__":
    main()
