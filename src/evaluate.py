"""Phase 2: score prediction files at county and national level. Model-agnostic: the Phase 3 CNN
writes the same format (prediction_rows) and is scored by the same functions.

Predictions format: results/predictions/<model>.csv, one row per (crop, report, test_year, fips):
  model, crop, report, test_year, fips, state_fips, trend, actual_anomaly, pred_anomaly, weight_acres
  trend           the county's past-only trend for test_year (bu/acre)
  actual_anomaly  yield - trend;  pred_anomaly: the model's forecast of it
  weight_acres    harvested acres from the county's latest year <= test_year - 1 (never test_year)
Every model must be scored on the same rows (check_same_rows).

County metrics (per model x crop x report, pooled over test years):
  RMSE; OOS R2 = 1 - SSE_model / SSE_B0 with SSE_B0 = sum(actual^2) (B0 predicts 0);
  Pearson r; median within-year r; beats B0 in k of n years (per-year RMSE), one-sided binomial p.
National forecast (per model x crop x report x year):
  belt_anom = sum(w * pred) / sum(w * trend);  nat_pred = nat_trend * (1 + belt_anom)
  nat_trend = the county trend's own line (build_master.trend_for_year) on national yields of years
              < test_year, from 1990 like the county trend
  truth     = January Annual Summary yield as first released (jan_yields.csv)
  Counties = the scored rows of that year. Known limitation: in real time you would not know which
  counties NASS will publish.
  ORACLE = a model predicting actual_anomaly (the error left from aggregation alone);
  USDA   = USDA's own number at that report (at JAN that is the truth itself, so "beats USDA" is n/a).

Run the tests from the repo root:  .venv/bin/python -m src.evaluate
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import binom

from src import features
from src.build_master import trend_for_year
from src.load_national import OUTPUT as NATIONAL_ANNUAL
from src.load_usda import JAN_FILE as JAN_YIELDS
from src.load_usda import OUTPUT as USDA_NATIONAL
from src.load_yields import FIRST_YEAR as NAT_FIRST_YEAR   # 1990, the county trend's first year

PRED_FOLDER = "results/predictions"
PRED_COLUMNS = ["model", "crop", "report", "test_year", "fips", "state_fips", "trend",
                "actual_anomaly", "pred_anomaly", "weight_acres"]
GROUP = ["model", "crop", "report"]
ROW_KEY = ["crop", "report", "test_year", "fips"]   # one scored row


# ---------- predictions files ----------

def prediction_rows(model, crop, report, test, pred, weights):
    """One fold's test rows in the predictions format. test: fold test table with fips, year, state_fips,
    trend, anomaly (features.linear_fold); pred: predicted anomalies; weights: features.weight_acres(...)."""
    return pd.DataFrame({
        "model": model, "crop": crop, "report": report,
        "test_year": test["year"].to_numpy(), "fips": test["fips"].to_numpy(),
        "state_fips": test["state_fips"].to_numpy(), "trend": test["trend"].to_numpy(),
        "actual_anomaly": test["anomaly"].to_numpy(), "pred_anomaly": np.asarray(pred, dtype=float),
        "weight_acres": test["fips"].map(weights).to_numpy(),
    })


def save_predictions(preds):
    """Write one CSV per model in the predictions format."""
    os.makedirs(PRED_FOLDER, exist_ok=True)
    for model, rows in preds.groupby("model"):
        # 10 significant digits: far below any score's precision, and about half the file size of full floats
        rows[PRED_COLUMNS].to_csv(os.path.join(PRED_FOLDER, f"{model}.csv"), index=False, float_format="%.10g")


def load_predictions(models=None):
    """All results/predictions/<model>.csv files (or only `models`, a list or one name) as one table."""
    if isinstance(models, str):
        models = [models]   # a bare string would match by substring: "B2" in "B2D" is True
    frames = []
    for path in sorted(glob.glob(os.path.join(PRED_FOLDER, "*.csv"))):
        model = os.path.basename(path)[:-4]
        if models is None or model in models:
            frames.append(pd.read_csv(path, dtype={"fips": str, "state_fips": str}))
    preds = pd.concat(frames, ignore_index=True)
    missing = [col for col in PRED_COLUMNS if col not in preds.columns]
    if missing:
        raise ValueError(f"predictions are missing columns {missing}")
    return preds[PRED_COLUMNS]


def check_same_rows(preds):
    """Rule 4: every model is scored on the same (crop, report, test_year, fips) rows, once each. Raises if not."""
    if preds.duplicated(["model"] + ROW_KEY).any():
        raise ValueError("a model has duplicate prediction rows")
    reference, first = None, None
    for model, rows in preds.groupby("model"):
        keys = rows[ROW_KEY].sort_values(ROW_KEY).reset_index(drop=True)
        if reference is None:
            reference, first = keys, model
        elif not keys.equals(reference):
            raise ValueError(f"{model} is not scored on the same rows as {first}")


def load_national_inputs():
    """National annual yields (for the trend) and USDA's number per (crop, year, report): the AUG..NOV
    forecasts plus JAN = the January Annual Summary yield as first released, which is also the truth."""
    nat_annual = pd.read_csv(NATIONAL_ANNUAL)
    usda = pd.read_csv(USDA_NATIONAL)
    usda = usda[usda["report"].isin(features.REPORTS)]   # drops LATEST: revised later, not what the market saw
    jan = pd.read_csv(JAN_YIELDS)
    numbers = dict(zip(zip(usda["crop"], usda["year"], usda["report"]), usda["usda_yield"]))
    for crop, year, value in zip(jan["crop"], jan["year"], jan["jan_yield"]):
        numbers[(crop, year, "JAN")] = value
    return nat_annual, numbers


# ---------- small statistics ----------

def rmse(actual, pred):
    """Root mean squared error."""
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(actual)) ** 2)))


def oos_r2(actual, pred):
    """1 - SSE_model / SSE_B0, where B0 predicts an anomaly of 0 (so SSE_B0 = sum(actual^2))."""
    actual, pred = np.asarray(actual), np.asarray(pred)
    return float(1 - np.sum((actual - pred) ** 2) / np.sum(actual ** 2))


def pearson(a, b):
    """Pearson r; NaN when either side is constant (B0 predicts 0 everywhere)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def binom_p(k, n):
    """One-sided binomial p = P(X >= k), X ~ Bin(n, 0.5)."""
    if n == 0:
        return np.nan
    return float(binom.sf(k - 1, n, 0.5))


def sort_reports(df):
    """Sort by crop, report in release order (AUG..JAN), then model and year."""
    df = df.copy()
    df["report"] = pd.Categorical(df["report"], categories=features.REPORTS, ordered=True)
    cols = [col for col in ["crop", "report", "model", "test_year"] if col in df.columns]
    df = df.sort_values(cols).reset_index(drop=True)
    df["report"] = df["report"].astype(str)
    return df


# ---------- county level ----------

def county_year_scores(preds):
    """Per model x crop x report x year: rows, RMSE, B0's RMSE on the same rows, within-year r."""
    rows = []
    for key, g in preds.groupby(GROUP + ["test_year"]):
        rows.append(dict(zip(GROUP + ["test_year"], key),
                         n_rows=len(g),
                         rmse=rmse(g["actual_anomaly"], g["pred_anomaly"]),
                         rmse_b0=rmse(g["actual_anomaly"], 0),
                         r=pearson(g["actual_anomaly"], g["pred_anomaly"])))
    return sort_reports(pd.DataFrame(rows))


def county_scores(preds):
    """Per model x crop x report, pooled over test years: RMSE, OOS R2, r, median within-year r,
    and years beating B0 (lower per-year RMSE on the same rows) with its binomial p."""
    year_groups = county_year_scores(preds).groupby(GROUP)
    rows = []
    for key, g in preds.groupby(GROUP):
        years = year_groups.get_group(key)
        k, n = int((years["rmse"] < years["rmse_b0"]).sum()), len(years)
        rows.append(dict(zip(GROUP, key),
                         n_rows=len(g), n_years=n,
                         rmse=rmse(g["actual_anomaly"], g["pred_anomaly"]),
                         oos_r2=oos_r2(g["actual_anomaly"], g["pred_anomaly"]),
                         r=pearson(g["actual_anomaly"], g["pred_anomaly"]),
                         within_year_r=float(years["r"].median()),
                         beats_b0_k=k, beats_b0_n=n, beats_b0_p=binom_p(k, n)))
    return sort_reports(pd.DataFrame(rows))


def bias_table(preds):
    """Per model x crop x report: mean county error (pred - actual, bu/acre) and the slope of each year's mean
    error against the test year (bu/acre per year), with and without 2012. A drifting feature shows up as a
    bias and a slope. Why without 2012: the drought sits early in 2008-2025, so it alone tilts every slope
    (B0 predicts 0, so its slope is minus the actual anomaly's own: corn -0.41 with 2012)."""
    preds = preds.assign(error=preds["pred_anomaly"] - preds["actual_anomaly"])
    rows = []
    for key, g in preds.groupby(GROUP):
        yearly = g.groupby("test_year")["error"].mean()
        no_2012 = yearly.drop(2012, errors="ignore")
        rows.append(dict(zip(GROUP, key), mean_error=float(g["error"].mean()),
                         error_slope_per_year=float(np.polyfit(yearly.index, yearly.to_numpy(), 1)[0]),
                         error_slope_no2012=float(np.polyfit(no_2012.index, no_2012.to_numpy(), 1)[0])))
    return sort_reports(pd.DataFrame(rows))


def years_better(by_year, model, rival):
    """Per crop x report: years where `model` has a lower county RMSE than `rival` (same rows), k of n,
    one-sided binomial p. by_year: county_year_scores(preds)."""
    index = ["crop", "report", "test_year"]
    both = pd.DataFrame({"a": by_year[by_year["model"] == model].set_index(index)["rmse"],
                         "b": by_year[by_year["model"] == rival].set_index(index)["rmse"]}).dropna()
    rows = []
    for (crop, report), g in both.groupby(level=["crop", "report"]):
        k, n = int((g["a"] < g["b"]).sum()), len(g)
        rows.append({"model": model, "rival": rival, "crop": crop, "report": report, "wins": k, "n": n,
                     "p": binom_p(k, n)})
    return sort_reports(pd.DataFrame(rows))


# ---------- national level ----------

def belt_anomaly(trend, pred, weight):
    """Acre-weighted anomaly as a share of the acre-weighted trend: sum(w * pred) / sum(w * trend)."""
    trend, pred, weight = np.asarray(trend), np.asarray(pred), np.asarray(weight)
    return float(np.sum(weight * pred) / np.sum(weight * trend))


def national_trend(nat_annual, crop, year):
    """National trend at `year`: the county trend's function, on national yields from NAT_FIRST_YEAR."""
    series = nat_annual[(nat_annual["crop"] == crop) & (nat_annual["year"] >= NAT_FIRST_YEAR)]
    return float(trend_for_year(series["year"].to_numpy(), series["nat_yield"].to_numpy(), year))


def national_forecasts(preds, nat_annual, usda):
    """Per model x crop x report x year: national forecast, truth, error; plus ORACLE and USDA rows.
    Counties without past acres (weight_acres NaN) cannot be weighted: left out and counted (n_no_weight)."""
    check_same_rows(preds)
    # ORACLE = a model that predicts the actual anomaly: its error comes from aggregation alone
    oracle = preds.drop_duplicates(ROW_KEY).assign(model="ORACLE")
    oracle["pred_anomaly"] = oracle["actual_anomaly"]
    rows = []
    for (model, crop, report, year), g in pd.concat([preds, oracle]).groupby(GROUP + ["test_year"]):
        weighted = g[g["weight_acres"].notna()]
        nat_trend = national_trend(nat_annual, crop, year)
        belt = belt_anomaly(weighted["trend"], weighted["pred_anomaly"], weighted["weight_acres"])
        rows.append({"model": model, "crop": crop, "report": report, "test_year": year,
                     "n_counties": len(weighted), "n_no_weight": len(g) - len(weighted),
                     "belt_anom": belt, "nat_trend": nat_trend, "nat_pred": nat_trend * (1 + belt)})
    # USDA's own number at each report, for the same (crop, report, year) keys
    for crop, report, year in preds[["crop", "report", "test_year"]].drop_duplicates().itertuples(index=False):
        rows.append({"model": "USDA", "crop": crop, "report": report, "test_year": year,
                     "nat_pred": usda[(crop, year, report)]})
    nat = pd.DataFrame(rows)
    nat["truth"] = [usda[(crop, year, "JAN")] for crop, year in zip(nat["crop"], nat["test_year"])]
    nat["error"] = nat["nat_pred"] - nat["truth"]
    return sort_reports(nat)


def national_scores(nat):
    """Per model x crop x report: RMSE, MAE, and years with a smaller absolute error than USDA at the same
    report (n/a where USDA's number is exact in every year, i.e. JAN, where it is the truth)."""
    usda_error = nat.loc[nat["model"] == "USDA", ["crop", "report", "test_year", "error"]]
    nat = nat.merge(usda_error.rename(columns={"error": "usda_error"}), on=["crop", "report", "test_year"])
    rows = []
    for key, g in nat.groupby(GROUP):
        n = len(g)
        if (g["usda_error"] == 0).all():
            k, p = np.nan, np.nan
        else:
            k = int((g["error"].abs() < g["usda_error"].abs()).sum())
            p = binom_p(k, n)
        rows.append(dict(zip(GROUP, key), n_years=n, rmse=rmse(g["truth"], g["nat_pred"]),
                         mae=float(np.mean(g["error"].abs())), beats_usda_k=k, beats_usda_n=n, beats_usda_p=p))
    return sort_reports(pd.DataFrame(rows))


def cnn_bar(scores, nat_scores, models):
    """The bar the CNN must beat (Gate 2), per crop x report, two columns it must beat both of:
    county: the model of `models` with the lowest county RMSE, with its county RMSE and OOS R2;
    national: the model with the lowest national RMSE among all models except ORACLE (uses the actual
    anomalies) and USDA (not ours). scores: county_scores; nat_scores: national_scores."""
    candidates = scores[scores["model"].isin(models)]
    best = candidates.loc[candidates.groupby(["crop", "report"])["rmse"].idxmin()]
    best = best.rename(columns={"model": "best_model", "rmse": "county_rmse"})
    ours = nat_scores[~nat_scores["model"].isin(["ORACLE", "USDA"])]
    nat_best = ours.loc[ours.groupby(["crop", "report"])["rmse"].idxmin()]
    nat_best = nat_best.rename(columns={"model": "national_model", "rmse": "national_rmse"})
    bar = best.merge(nat_best[["crop", "report", "national_model", "national_rmse"]], on=["crop", "report"])
    return sort_reports(bar[["crop", "report", "best_model", "county_rmse", "oos_r2",
                             "national_model", "national_rmse"]])


# ---------- direction preview (INFO; the trading test is Phase 4) ----------

def previous_usda(usda, crop, year, report):
    """(report name, value) of USDA's last number released before `report` that crop year; None if none.
    A report that did not happen is skipped (no OCT in 2013 and 2025, so NOV then compares with SEP)."""
    order = features.REPORTS
    for earlier in reversed(order[:order.index(report)]):
        if (crop, year, earlier) in usda:
            return earlier, usda[(crop, year, earlier)]
    return None


def direction_events(nat, usda):
    """One row per (model, crop, report, year): pred_dir = sign(nat_pred - F_prev), true_dir = sign(F_report -
    F_prev), F_prev = USDA's previous report. Reports with no previous one (AUG) and zero revisions are dropped.
    prev_skipped marks events compared with an earlier report because the one before did not happen
    (NOV 2013 and 2025 vs SEP); Phase 1 skipped those."""
    columns = GROUP + ["test_year", "prev_report", "prev_skipped", "hit"]
    events = []
    for row in nat[nat["model"] != "USDA"].itertuples():
        previous = previous_usda(usda, row.crop, row.test_year, row.report)
        if previous is None:
            continue
        prev_report, f_prev = previous
        f_now = usda[(row.crop, row.test_year, row.report)]
        if f_now == f_prev:
            continue
        adjacent = features.REPORTS.index(prev_report) == features.REPORTS.index(row.report) - 1
        events.append([row.model, row.crop, row.report, row.test_year, prev_report, not adjacent,
                       np.sign(row.nat_pred - f_prev) == np.sign(f_now - f_prev)])
    return sort_reports(pd.DataFrame(events, columns=columns))


def direction_preview(events):
    """Hit rate k of n per model x crop x report with binomial p. n_prev_skipped = how many of the n events
    are the marked ones (subtract them to compare with Phase 1)."""
    rows = []
    for key, g in events.groupby(GROUP):
        k, n = int(g["hit"].sum()), len(g)
        rows.append(dict(zip(GROUP, key), hits=k, n=n, hit_rate=k / n, p=binom_p(k, n),
                         n_prev_skipped=int(g["prev_skipped"].sum())))
    return sort_reports(pd.DataFrame(rows, columns=GROUP + ["hits", "n", "hit_rate", "p", "n_prev_skipped"]))


# ---------- tests ----------

def run_tests():
    """Step 2 tests on known cases. The leakage test (rule 6) is in features.run_tests. Returns the check rows."""
    checks = []

    # OOS R2: actual [-10, 0, 10], pred [-5, 0, 5] -> SSE 50, SSE_B0 200, 0.75
    actual, pred = np.array([-10, 0, 10]), np.array([-5, 0, 5])
    sse, sse_b0 = np.sum((actual - pred) ** 2), np.sum(actual ** 2)
    got = oos_r2(actual, pred)
    checks.append(("OOS R2 toy", "SSE 50, SSE_B0 200, R2 0.75", f"SSE {sse}, SSE_B0 {sse_b0}, R2 {got}",
                   sse == 50 and sse_b0 == 200 and got == 0.75))
    checks.append(("OOS R2 of B0 (pred 0)", "0", oos_r2(actual, 0 * actual), oos_r2(actual, 0 * actual) == 0))

    # National: A trend 180, 100,000 acres, pred -18; B trend 200, 50,000 acres, pred +10; nat_trend 180
    trend, w, p = np.array([180, 200]), np.array([100_000, 50_000]), np.array([-18, 10])
    belt = belt_anomaly(trend, p, w)
    nat_pred = 180 * (1 + belt)
    checks.append(("national sums", "-1,300,000 / 28,000,000", f"{np.sum(w * p):,} / {np.sum(w * trend):,}",
                   np.sum(w * p) == -1_300_000 and np.sum(w * trend) == 28_000_000))
    checks.append(("belt_anom", "-0.046429", f"{belt:.6f}", round(belt, 6) == -0.046429))
    checks.append(("nat_pred", "171.64", f"{nat_pred:.2f}", round(nat_pred, 2) == 171.64))

    # National trend: on an exact line it returns the line, using years < the target year only
    toy = pd.DataFrame({"crop": "corn", "year": range(1990, 2012),
                        "nat_yield": [100 + 2 * i for i in range(20)] + [0, 0]})   # 2010-2011 must not count
    got = national_trend(toy, "corn", 2010)
    checks.append(("national_trend on exact line, years < 2010 only", "140.0", f"{got:.4f}", abs(got - 140) < 1e-8))

    # Binomial: k = 14 of n = 18 -> 4,048 / 262,144
    got = binom_p(14, 18)
    checks.append(("binomial p, 14 of 18", f"4048/262144 = {4048 / 262144:.4f}", f"{got:.6f}",
                   abs(got - 4048 / 262144) < 1e-12))

    # Weights come from the latest year <= Y-1, never Y
    toy = pd.DataFrame({"fips": ["A"] * 4, "crop": "corn", "year": [2009, 2010, 2011, 2012],
                        "acres": [100.0, 200.0, np.nan, 999.0]})
    got = features.weight_acres(toy, "corn", 2012)["A"]
    checks.append(("weight_acres for 2012 (2011 blank, 2012 = 999)", "200 (from 2010)", got, got == 200.0))

    # Previous USDA report: NOV 2013 has no OCT before it -> SEP, and the event is marked
    usda = {("corn", 2013, "AUG"): 154.4, ("corn", 2013, "SEP"): 155.3, ("corn", 2013, "NOV"): 160.4}
    got = previous_usda(usda, "corn", 2013, "NOV")
    checks.append(("previous report of NOV 2013 (no OCT)", "('SEP', 155.3)", got, got == ("SEP", 155.3)))
    nat = pd.DataFrame({"model": "B1", "crop": "corn", "report": ["SEP", "NOV"], "test_year": 2013,
                        "nat_pred": [156.0, 150.0]})
    events = direction_events(nat, usda)
    checks.append(("direction events: SEP hit, NOV (vs SEP) miss and marked", "hits [True, False], marked [F, T]",
                   f"hits {list(events['hit'])}, marked {list(events['prev_skipped'])}",
                   list(events["hit"]) == [True, False] and list(events["prev_skipped"]) == [False, True]))

    # Same rows: a model missing one row must be refused
    rows = pd.DataFrame({"model": ["A", "A", "B"], "crop": "corn", "report": "SEP", "test_year": 2012,
                         "fips": ["1", "2", "1"]})
    try:
        check_same_rows(rows)
        refused = False
    except ValueError:
        refused = True
    checks.append(("check_same_rows refuses different row sets", "ValueError", refused, refused))
    return checks


if __name__ == "__main__":
    features.print_checks(run_tests())
