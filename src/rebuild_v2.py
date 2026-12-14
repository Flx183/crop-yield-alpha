"""Master rebuild WITHOUT build_master's 10-year series filter, then re-score B0, B1, B1T, B2D, CNN, ENS.

Why: keeping only county-crop series with 10+ yield years in 2003-2025 uses years after the test year to
pick the sample (look-ahead in sample selection). The trend's own rule (5+ PAST years) is enough.

Nothing old is overwritten. Phase 1 files are not edited: build_master's functions are reused with its
MIN_SERIES_YEARS set to 1 at run time. Everything new goes to its own place:
  data/processed/master_v2.csv           the rebuilt master
  results/predictions_v2/                new predictions (git-ignored, like results/predictions/)
  results/v2/                            the side tables the model code writes (coefs, fold info, events)
  results/v2/compare_*.csv               old vs new tables
Same folds, settings and seeds as before; no tuning.

Run from the repo root, in this order:
  .venv/bin/python -m src.rebuild_v2 master     build master_v2 + row counts (seconds)
  .venv/bin/python -m src.rebuild_v2 linear     B0, B1, B1T (+ the v1 record models)
  .venv/bin/python -m src.rebuild_v2 b2d        B2D (about 29 min; parts are kept, a restart skips them)
  .venv/bin/python -m src.rebuild_v2 cnn        CNN 5 seeds + CNN/ENS/CNN_L (about 75 min awake; restartable)
  .venv/bin/python -m src.rebuild_v2 compare    old vs new: scores, Gate 1, Gate 2, Phase 4 primary
  .venv/bin/python -m src.rebuild_v2 extras     INFO: Phase 2 checkpoint + Idea 2 primary on v2 (seconds)
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from src import build_master, evaluate, features

MASTER_V2 = "data/processed/master_v2.csv"
PRED_OLD = "results/predictions"
PRED_V2 = "results/predictions_v2"
SIDE_V2 = "results/v2"
MODELS = ["B0", "B1", "B1T", "B2D", "CNN", "ENS"]
REPORTS = ["AUG", "SEP", "OCT", "NOV", "JAN"]
MAX_MISSING = 0.2   # Gate 1's missing_share filter (notebook 02)


def use_v2():
    """Point every module at the v2 files. Module globals are read at call time, so this redirects them."""
    from src import baselines, cnn, signals
    features.MASTER = MASTER_V2
    evaluate.PRED_FOLDER = PRED_V2
    baselines.COEFS_FILE = f"{SIDE_V2}/04_linear_coefs.csv"
    baselines.FOLD_INFO_FILE = f"{SIDE_V2}/04_fold_info.csv"
    baselines.GAIN_FILE = f"{SIDE_V2}/04_xgb_gain.csv"
    cnn.PARTS_FOLDER = f"{PRED_V2}/CNN_parts"
    cnn.WEIGHTS_FOLDER = "results/models/cnn_corn_SEP_v2"
    cnn.SEED_SD_FILE = f"{SIDE_V2}/05_seed_level_sd.csv"
    signals.EVENTS_FILE = f"{SIDE_V2}/06_events.csv"
    os.makedirs(SIDE_V2, exist_ok=True)
    os.makedirs(PRED_V2, exist_ok=True)


# ---------------------------------------------------------------- master
def build_master_v2():
    build_master.MIN_SERIES_YEARS = 1   # keep every series; years 2003-2025 and the trend rule are unchanged
    table = build_master.build_master()
    table.to_csv(MASTER_V2, index=False)
    old = pd.read_csv(build_master.OUTPUT, dtype={"fips": str})
    rows = []
    for crop in ["corn", "soy", "total"]:
        o = old if crop == "total" else old[old["crop"] == crop]
        n = table if crop == "total" else table[table["crop"] == crop]
        for label, a, b in [("rows", len(o), len(n)),
                            ("county-crop series", o.groupby(["fips", "crop"]).ngroups, n.groupby(["fips", "crop"]).ngroups),
                            ("rows with a trend (target defined)", int(o["anomaly"].notna().sum()), int(n["anomaly"].notna().sum())),
                            ("rows 2008-2025 with a trend", int((o["anomaly"].notna() & (o["year"] >= 2008)).sum()),
                             int((n["anomaly"].notna() & (n["year"] >= 2008)).sum()))]:
            rows.append({"crop": crop, "count": label, "old": a, "new": b, "added": b - a})
    counts = pd.DataFrame(rows)
    # The old master must be exactly the new one minus the added series
    key = ["fips", "year", "crop"]
    same = old.merge(table, on=key, suffixes=("_old", "_new"))
    diff = max((same[f"{c}_old"] - same[f"{c}_new"]).abs().max() for c in ["yield", "trend", "anomaly", "ndvi_8"])
    print(f"saved {len(table)} rows to {MASTER_V2}; old rows found in new: {len(same)}/{len(old)}, "
          f"max value difference on them {diff}")
    os.makedirs(SIDE_V2, exist_ok=True)
    counts.to_csv(f"{SIDE_V2}/compare_master_rows.csv", index=False)
    print(counts.to_string(index=False))
    return counts


# ---------------------------------------------------------------- models
def run_linear():
    from src import baselines
    use_v2()
    start = time.time()
    master, report_dates = features.load_master(), features.load_report_dates()
    X, keys = features.load_histograms()
    tables = features.step_tables(features.load_ndvi_steps(), X, keys)
    del X
    preds, coefs, info = baselines.run_linear(master, tables, report_dates)
    evaluate.save_predictions(preds)
    coefs.to_csv(baselines.COEFS_FILE, index=False)
    baselines.save_rows(info, baselines.FOLD_INFO_FILE)
    print(f"linear models done in {time.time() - start:.0f} s: {len(preds):,} prediction rows")
    baselines.linear_checks(preds, coefs, info)


def run_b2d():
    from src import baselines
    use_v2()
    start = time.time()
    master, report_dates = features.load_master(), features.load_report_dates()
    X, keys = features.load_histograms()
    flat, key_row = baselines.flat_matrix(X, keys)
    del X
    preds, gains, info = baselines.run_xgb("B2D", master, flat, key_row, report_dates)
    evaluate.save_predictions(preds)
    baselines.save_rows(baselines.mean_gain("B2D", gains, report_dates), baselines.GAIN_FILE)
    baselines.save_rows(info, baselines.FOLD_INFO_FILE)
    baselines.log("B2D", f"B2D (v2) done in {(time.time() - start) / 60:.1f} minutes: {len(preds):,} rows")


def run_cnn():
    from src import cnn
    use_v2()
    cnn.run_full()
    cnn.finish()


# ---------------------------------------------------------------- comparison
def load(folder):
    evaluate.PRED_FOLDER = folder
    preds = evaluate.load_predictions(MODELS)
    evaluate.check_same_rows(preds)   # every model on the same rows, else it raises
    return preds


def scoreboard(preds, label):
    county = evaluate.county_scores(preds)[["model", "crop", "report", "n_rows", "rmse", "oos_r2"]]
    nat_annual, usda = evaluate.load_national_inputs()
    nat = evaluate.national_scores(evaluate.national_forecasts(preds, nat_annual, usda))
    nat = nat[nat["model"].isin(MODELS)][["model", "crop", "report", "rmse"]].rename(columns={"rmse": "nat_rmse"})
    return county.merge(nat, on=["model", "crop", "report"]).assign(version=label)


def compare_scores(old, new):
    """Old vs new per model x crop x report (county RMSE, OOS R2, national RMSE) and the change."""
    a, b = scoreboard(old, "old"), scoreboard(new, "new")
    key = ["model", "crop", "report"]
    wide = a.drop(columns="version").merge(b.drop(columns="version"), on=key, suffixes=("_old", "_new"))
    for m in ["n_rows", "rmse", "oos_r2", "nat_rmse"]:
        wide[f"{m}_change"] = wide[f"{m}_new"] - wide[f"{m}_old"]
    return order(wide)


def order(table):
    """Rows by crop, report (release order), model (MODELS order)."""
    t = table.assign(_m=table["model"].map({m: i for i, m in enumerate(MODELS)}),
                     _r=table["report"].map({r: i for i, r in enumerate(REPORTS)}))
    return t.sort_values(["crop", "_r", "_m"]).drop(columns=["_m", "_r"]).reset_index(drop=True)


def old_vs_added_rows(old, new):
    """INFO: v2 county scores on the old rows only vs the added rows only (are short-series counties harder?).
    OOS R2 on the added rows uses their own B0 baseline (sum of actual^2), as everywhere."""
    old_keys = old[evaluate.ROW_KEY].drop_duplicates().assign(_old=True)
    tagged = new.merge(old_keys, on=evaluate.ROW_KEY, how="left")
    rows = []
    for subset, part in [("old rows", tagged[tagged["_old"].notna()]), ("added rows", tagged[tagged["_old"].isna()])]:
        for (model, crop, report), g in part.groupby(["model", "crop", "report"]):
            rows.append({"rows": subset, "model": model, "crop": crop, "report": report, "n_rows": len(g),
                         "rmse": evaluate.rmse(g["actual_anomaly"], g["pred_anomaly"]),
                         "oos_r2": evaluate.oos_r2(g["actual_anomaly"], g["pred_anomaly"]),
                         "sd_actual": g["actual_anomaly"].std()})
    wide = pd.DataFrame(rows).pivot_table(index=["model", "crop", "report"], columns="rows",
                                          values=["n_rows", "rmse", "oos_r2", "sd_actual"])
    wide.columns = [f"{v}_{r.replace(' ', '_')}" for v, r in wide.columns]
    return order(wide.reset_index())


def scored_row_counts(old, new):
    """Scored rows per crop x report, old vs new (one model; rule 4 makes every model the same)."""
    count = lambda p: p[p["model"] == "B0"].groupby(["crop", "report"]).size()
    t = pd.DataFrame({"old": count(old), "new": count(new)})
    t["added"] = t["new"] - t["old"]
    t = t.reset_index().assign(model="B0")
    return order(t).drop(columns="model")


def run_checks(old, new):
    """Step B checks on the v2 predictions."""
    rows = []
    add = lambda c, e, g, ok: rows.append({"check": c, "expected": e, "got": g, "result": "PASS" if ok else "FAIL"})
    try:
        evaluate.check_same_rows(new)
        same = True
    except ValueError:
        same = False
    add("same rows for every v2 model (rule 4)", f"identical for {len(MODELS)} models", same, same)
    per_year = new.groupby(["model", "crop", "report", "test_year"]).size().unstack("model")
    linear = per_year[["B0", "B1", "B1T"]]
    match = bool(per_year.apply(lambda c: (c == linear["B1"]).all()).all())
    add("rows per crop x report x year = v2 linear models", "all models, all years", match, match)
    n_nan = int(new["pred_anomaly"].isna().sum())
    add("NaN predictions in v2", 0, n_nan, n_nan == 0)
    old_keys = set(map(tuple, old[old["model"] == "B0"][evaluate.ROW_KEY].to_numpy()))
    new_keys = set(map(tuple, new[new["model"] == "B0"][evaluate.ROW_KEY].to_numpy()))
    lost = len(old_keys - new_keys)
    add("every old scored row is still scored in v2", 0, lost, lost == 0)
    return pd.DataFrame(rows)


def seed_spread():
    """CNN seed spread (label-free): median SD across 5 seeds of the acre-weighted year level, old vs new."""
    old = pd.read_csv("results/05_seed_level_sd.csv").assign(version="old")
    new = pd.read_csv(f"{SIDE_V2}/05_seed_level_sd.csv").assign(version="new")
    t = pd.concat([old, new]).groupby(["version", "crop", "report", "set"])["level_sd"].median().unstack(["version", "set"])
    t.columns = [f"{v}_{s}" for v, s in t.columns]
    return t.reset_index()


def gate1(master_file, label):
    """Gate 1 as in notebook 02: county-demeaned August NDVI vs anomaly, rows with missing_share <= 0.2.
    County means come from every county-year's monthly NDVI (not from master), so only the rows change."""
    master = pd.read_csv(master_file, dtype={"fips": str})
    steps = pd.read_csv("data/processed/ndvi_steps.csv", dtype={"fips": str})
    missing = pd.read_csv("data/processed/missing.csv", dtype={"fips": str})
    monthly = build_master.monthly_ndvi(steps).merge(missing, on=["fips", "year"])
    monthly = monthly[monthly["missing_share"] <= MAX_MISSING]
    county_mean = monthly.groupby("fips")["ndvi_8"].mean().rename("county_mean").reset_index()
    sat = master[master["missing_share"] <= MAX_MISSING].merge(county_mean, on="fips", how="left")
    sat["ndvi_8_anom"] = sat["ndvi_8"] - sat["county_mean"]
    rows = []
    for crop in ["corn", "soy"]:
        part = sat[(sat["crop"] == crop)].dropna(subset=["ndvi_8_anom", "anomaly"])
        no2012 = part[part["year"] != 2012]
        by_year = part.groupby("year").apply(lambda g: g["ndvi_8_anom"].corr(g["anomaly"]), include_groups=False)
        rows.append({"master": label, "crop": crop, "n": len(part),
                     "pearson_r": part["ndvi_8_anom"].corr(part["anomaly"]),
                     "spearman_r": stats.spearmanr(part["ndvi_8_anom"], part["anomaly"])[0],
                     "r_without_2012": no2012["ndvi_8_anom"].corr(no2012["anomaly"]),
                     "years_positive": f"{int((by_year > 0).sum())}/{len(by_year)}"})
    return pd.DataFrame(rows)


def gate2_cells(preds, label):
    """CNN county RMSE below B2D per crop x AUG-NOV: all years and holdout 2014-2025 (notebook 05)."""
    rows = []
    for years_set, years in [("all 2008-2025", range(2008, 2026)), ("holdout 2014-2025", range(2014, 2026))]:
        s = evaluate.county_scores(preds[preds["test_year"].isin(years)]).set_index(["model", "crop", "report"])
        n = 0
        for crop in ["corn", "soy"]:
            for report in REPORTS[:4]:
                below = s.loc[("CNN", crop, report), "rmse"] < s.loc[("B2D", crop, report), "rmse"]
                n += below
                rows.append({"version": label, "years_set": years_set, "crop": crop, "report": report,
                             "cnn_rmse": s.loc[("CNN", crop, report), "rmse"],
                             "b2d_rmse": s.loc[("B2D", crop, report), "rmse"], "cnn_below_b2d": bool(below)})
    cells = pd.DataFrame(rows)
    return cells


def gate2_verdict(cells, ens_cells):
    band = lambda n: "PASS" if n >= 6 else "FAIL" if n <= 2 else "GREY"
    out = []
    for (version, years_set), g in cells.groupby(["version", "years_set"], sort=False):
        n = int(g["cnn_below_b2d"].sum())
        e = ens_cells[(ens_cells["version"] == version) & (ens_cells["years_set"] == years_set)]
        out.append({"version": version, "years_set": years_set, "cnn_below_b2d": f"{n}/8", "gate2_band": band(n),
                    "cnn_cells": ", ".join(f"{c} {r}" for c, r in zip(g.loc[g.cnn_below_b2d, "crop"], g.loc[g.cnn_below_b2d, "report"])),
                    "ens_below_b2d": f"{int(e['ens_below_b2d'].sum())}/8"})
    return pd.DataFrame(out)


def ens_cells(preds, label):
    """ENS county RMSE below B2D per crop x AUG-NOV (all years and holdout)."""
    rows = []
    for years_set, years in [("all 2008-2025", range(2008, 2026)), ("holdout 2014-2025", range(2014, 2026))]:
        s = evaluate.county_scores(preds[preds["test_year"].isin(years)]).set_index(["model", "crop", "report"])
        for crop in ["corn", "soy"]:
            for report in REPORTS[:4]:
                rows.append({"version": label, "years_set": years_set, "crop": crop, "report": report,
                             "ens_below_b2d": bool(s.loc[("ENS", crop, report), "rmse"] < s.loc[("B2D", crop, report), "rmse"])})
    return pd.DataFrame(rows)


def phase4(folder, label):
    """The Phase 4 primary (B2D_bc, futures, roll rule, pooled) + ENS_bc and year-clustered as INFO."""
    from src import signals
    evaluate.PRED_FOLDER = folder
    events = signals.event_rows(signals.load_inputs())
    rows = []
    for name in [signals.PRIMARY, "ENS_bc", "B0_bc"]:
        t = signals.trades(signals.primary_sample(events), name)
        row = signals.summary(t, signal=name)
        _, clustered = signals.year_clustered(t)
        row.update({"clustered_mean_net_bp": clustered["mean_of_year_net_bp"], "clustered_p": clustered["p_net"]})
        rows.append({"version": label, **row})
    return pd.DataFrame(rows), events


def compare():
    old, new = load(PRED_OLD), load(PRED_V2)
    g1 = pd.concat([gate1(build_master.OUTPUT, "old"), gate1(MASTER_V2, "new")], ignore_index=True)
    cells = pd.concat([gate2_cells(old, "old"), gate2_cells(new, "new")], ignore_index=True)
    ens = pd.concat([ens_cells(old, "old"), ens_cells(new, "new")], ignore_index=True)
    p4_old, _ = phase4(PRED_OLD, "old")
    use_v2()
    p4_new, events = phase4(PRED_V2, "new")
    events.to_csv(f"{SIDE_V2}/06_events.csv", index=False, float_format="%.10g")
    tables = {"compare_checks": run_checks(old, new), "compare_scores": compare_scores(old, new),
              "compare_scored_rows": scored_row_counts(old, new),
              "compare_old_vs_added_rows": old_vs_added_rows(old, new), "compare_gate1": g1,
              "compare_gate2_cells": cells.merge(ens, on=["version", "years_set", "crop", "report"]),
              "compare_gate2": gate2_verdict(cells, ens), "compare_phase4": pd.concat([p4_old, p4_new], ignore_index=True),
              "compare_seed_spread": seed_spread()}
    for name, t in tables.items():
        t.to_csv(f"{SIDE_V2}/{name}.csv", index=False, float_format="%.6g")
    return tables


# ---------------------------------------------------------------- extras (final write-up, INFO)
def phase2_v2():
    """The full Phase 2 checkpoint on v2: B1 OOS R2 (> 0), B1 beats B0 by year (binomial), leakage test."""
    use_v2()
    preds = evaluate.load_predictions(["B0", "B1"])
    scores = evaluate.county_scores(preds)
    scores = scores[scores.model == "B1"][["model", "crop", "report", "n_rows", "oos_r2",
                                           "beats_b0_k", "beats_b0_n", "beats_b0_p"]]
    leak = pd.DataFrame(features.leakage_test())   # reads features.MASTER = master_v2
    scores["leakage_fits"] = int(leak.fits.sum())
    # a fit counts as identical only if both its training matrix and its coefficients match
    scores["leakage_identical"] = int(min(leak.same_matrix.sum(), leak.same_coef.sum()))
    return scores


def idea2_v2():
    """Idea 2 primary (same code, same events rule) on the v2 events. Verdict stays NOT PASSED whatever this
    shows (decided before the run, 2026-12-14): v2 is robustness only."""
    from src.ideas import idea2
    idea2.EVENTS_FILE = f"{SIDE_V2}/06_events.csv"
    reg = idea2.regressions(idea2.event_table())
    v2 = idea2.verdict(reg).assign(version="v2 (INFO)")
    v1 = pd.read_csv("results/07_idea2_verdict.csv").assign(version="v1 (headline)")
    return pd.concat([v1, v2], ignore_index=True)[["version", "test", "result", "b", "se", "t",
                                                    "p_one_sided", "n", "clusters"]]


def extras():
    tables = {"compare_phase2": phase2_v2(), "compare_idea2": idea2_v2()}
    for name, t in tables.items():
        t.to_csv(f"{SIDE_V2}/{name}.csv", index=False, float_format="%.6g")
    return tables


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "master"
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    if step == "master":
        build_master_v2()
    elif step == "linear":
        run_linear()
    elif step == "b2d":
        run_b2d()
    elif step == "cnn":
        run_cnn()
    elif step == "extras":
        for name, t in extras().items():
            print(f"\n== {name}\n{t.to_string(index=False, float_format=lambda x: f'{x:.4f}')}")
    elif step == "compare":
        for name, t in compare().items():
            print(f"\n== {name}\n{t.to_string(index=False, float_format=lambda x: f'{x:.4f}')}")
