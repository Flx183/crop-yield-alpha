"""Phase 2: features for the baselines, built with no look-ahead.

No-leakage rules used here:
  Step availability   A step starting on day s covers s..s+7. It is usable for a report released on R
                      only if (s + 7 days) + LAG_DAYS < R. Unusable steps do not exist for that forecast.
                      The step set comes from the TEST year's report date and is used for the train rows
                      too, so every row of a fold has the same feature definition (train years are all
                      in the past, so their later steps are known by then).
  Same rows           fold_rows defines one fold's rows for every model: a county needs MIN_PAST_YEARS+
                      years before the test year, else it is skipped in that fold.
  Past-only demeaning For test year Y, a county's feature means use years < Y only (the training window).
                      The same means are used for the fold's train rows and its test rows.

Main pieces:
  available_steps, month_steps     which steps a forecast may use, grouped by month (Jun..Sep)
  step_tables                      per-step NDVI and LST as (fips, year) x 30-step tables, built once
  monthly_ndvi, monthly_lst        monthly means of the usable steps
  fold_rows, demean_past           one fold's rows, and past-only county demeaning
  linear_fold                      train and test tables of one fold for B1 / B1T
  flat_hist                        flattened histograms for XGBoost
  copy_nov_to_jan                  JAN predictions = NOV predictions (same usable steps every year)
  leakage_test                     rule 6: fold matrices from full data == from data cut before the test year

Run the tests from the repo root:  .venv/bin/python -m src.features
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# Importing these runs nothing (no Earth Engine login, no API call): only paths and constants
from src.build_master import NDVI_MONTHS as MONTHS     # June..September
from src.build_master import NDVI_STEPS
from src.build_master import OUTPUT as MASTER
from src.gee_export import BANDS, N_BINS, REFL_MAX, TEMP_MAX, TEMP_MIN
from src.load_usda import DATE_REPORTS as REPORTS      # AUG, SEP, OCT, NOV, JAN in release order
from src.load_usda import DATES_FILE as REPORT_DATES
from src.make_histograms import FIRST_DAY, N_STEPS

HISTOGRAMS = "data/processed/histograms.npz"   # written by make_histograms
CROPS = ["corn", "soy"]
STEP_DAYS = 8
LAG_DAYS = 5          # a guess at the MODIS release delay; one constant everywhere
MIN_PAST_YEARS = 3    # a county needs this many years in the training window to get a past-only mean
MAX_MISSING = 0.2     # county-years with more missing step-band cells than this are not used (Gate 1 filter)
KELVIN = 273.15
LST_DAY = BANDS.index("LST_Day_1km")
LST_NIGHT = BANDS.index("LST_Night_1km")
SHORT_BANDS = ["b01", "b02", "b03", "b04", "b05", "b06", "b07", "LST_Day", "LST_Night", "NDVI"]
MERGED_BINS = N_BINS // 2               # flat_hist merges bins in pairs
PER_STEP = len(BANDS) * MERGED_BINS     # flat_hist columns per step: 10 bands x 16 merged bins
ROW_COLS = ["fips", "year", "state_fips", "trend", "anomaly", "acres"]


# ---------- loading ----------

def load_master():
    """master.csv with fips as text."""
    return pd.read_csv(MASTER, dtype={"fips": str, "state_fips": str})


def load_ndvi_steps():
    """ndvi_steps.csv with fips as text."""
    return pd.read_csv(NDVI_STEPS, dtype={"fips": str})


def load_report_dates():
    """{(year, report): release date}. Reports that did not happen (OCT 2013, OCT 2025) are absent."""
    df = pd.read_csv(REPORT_DATES)
    return dict(zip(zip(df["year"], df["report"]), pd.to_datetime(df["release_date"])))


def load_histograms():
    """X (N, 30, 10, 32) and its keys as plain strings "fips_year"."""
    saved = np.load(HISTOGRAMS)
    return saved["X"], [str(key) for key in saved["keys"]]


def split_keys(keys):
    """"fips_year" keys -> list of fips (text), list of years (int)."""
    parts = [key.split("_") for key in keys]
    return [fips for fips, _ in parts], [int(year) for _, year in parts]


# ---------- which steps a forecast may use ----------

def step_start(year, step):
    """Start date of an 8-day step: day of year FIRST_DAY + 8 * step (the MODIS 8-day grid)."""
    return pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=FIRST_DAY - 1 + STEP_DAYS * step)


def available_steps(year, report, report_dates):
    """Step indices usable for this year's report: last day of the step + LAG_DAYS is before the release."""
    release = report_dates[(year, report)]
    steps = []
    for step in range(N_STEPS):
        last_day = step_start(year, step) + pd.Timedelta(days=STEP_DAYS - 1)
        if last_day + pd.Timedelta(days=LAG_DAYS) < release:
            steps.append(step)
    return steps


def month_steps(year, steps):
    """{month: [steps]} for June..September; a step belongs to the month its window starts in.
    Months with no usable step are left out: those features do not exist for this forecast."""
    groups = {}
    for step in steps:
        month = step_start(year, step).month
        if month in MONTHS:
            groups.setdefault(month, []).append(step)
    return groups


def copy_nov_to_jan(preds, report_dates):
    """Add JAN predictions as copies of the NOV ones, relabelled report = JAN. NOV and JAN have the same usable
    steps (all 30) in every year, so a JAN model would see exactly the NOV features: no refit.
    Raises if any test year's NOV and JAN step lists differ."""
    for year in sorted(preds["test_year"].unique()):
        if available_steps(year, "NOV", report_dates) != available_steps(year, "JAN", report_dates):
            raise ValueError(f"{year}: NOV and JAN usable steps differ; JAN needs its own fit")
    jan = preds[preds["report"] == "NOV"].copy()
    jan["report"] = "JAN"
    return pd.concat([preds, jan], ignore_index=True)


# ---------- per-step tables and monthly features ----------

def hist_mean(hist, lo, hi):
    """Mean of each histogram (last axis = 32 shares): sum(share_j * center_j),
    center_j = lo + (j + 0.5) * (hi - lo) / 32. An empty (all-zero) histogram gives NaN."""
    centers = lo + (np.arange(N_BINS) + 0.5) * (hi - lo) / N_BINS
    means = (hist * centers).sum(axis=-1)
    return np.where(hist.sum(axis=-1) > 0, means, np.nan)


def step_tables(ndvi_rows, hist, keys):
    """Per-step values as wide tables: one row per (fips, year), one column per step 0..29.
      ndvi       ndvi_mean from ndvi_steps.csv (blank where the NDVI cell is missing)
      lst_day    mean LST_Day of each histogram in deg C (NaN where the histogram is empty)
      lst_night  same for LST_Night
    Built once, so the folds only average columns instead of regrouping long tables or histograms."""
    ndvi = ndvi_rows.pivot(index=["fips", "year"], columns="step", values="ndvi_mean")
    tables = {"ndvi": ndvi.reindex(columns=range(N_STEPS))}   # 2022 has no step 4 row: its column stays blank
    index = pd.MultiIndex.from_arrays(split_keys(keys), names=["fips", "year"])
    for name, band in [("lst_day", LST_DAY), ("lst_night", LST_NIGHT)]:
        tables[name] = pd.DataFrame(hist_mean(hist[:, :, band, :], TEMP_MIN, TEMP_MAX) - KELVIN, index=index)
    return tables


def monthly_means(wide, groups, prefix):
    """<prefix>_<month> per (fips, year): mean of the month's step columns. Blank steps are skipped;
    a month whose steps are all blank stays NaN."""
    columns = {}
    for month, steps in sorted(groups.items()):
        columns[f"{prefix}_{month}"] = wide[steps].mean(axis=1)
    return pd.DataFrame(columns, index=wide.index)


def monthly_ndvi(tables, groups):
    """ndvi_<month>: mean ndvi_mean of the usable steps of each month."""
    return monthly_means(tables["ndvi"], groups, "ndvi")


def monthly_lst(tables, groups):
    """lst_day_<month>, lst_night_<month> in deg C: mean of the usable steps' histogram means."""
    return pd.concat([monthly_means(tables["lst_day"], groups, "lst_day"),
                      monthly_means(tables["lst_night"], groups, "lst_night")], axis=1)


# ---------- rows, demeaning, folds ----------

def model_rows(master, crop):
    """Rows any model may use: one crop, anomaly known, missing_share <= MAX_MISSING. Sorted by fips, year."""
    rows = master[(master["crop"] == crop) & master["anomaly"].notna() & (master["missing_share"] <= MAX_MISSING)]
    return rows.sort_values(["fips", "year"]).reset_index(drop=True)


def fold_rows(master, crop, test_year):
    """One fold's rows, the same for every model: model_rows of years <= test_year whose county has
    MIN_PAST_YEARS+ rows before test_year (fewer = no reliable past-only mean, so it is skipped in this fold).
    Returns the rows and an info dict with how many counties and test rows were skipped."""
    rows = model_rows(master, crop)
    rows = rows[rows["year"] <= test_year]
    n_past = rows[rows["year"] < test_year].groupby("fips")["year"].count()
    keep = rows["fips"].isin(n_past[n_past >= MIN_PAST_YEARS].index)
    skipped = rows[~keep]
    info = {"counties_skipped": skipped["fips"].nunique(),
            "test_rows_skipped": int((skipped["year"] == test_year).sum())}
    return rows[keep].reset_index(drop=True), info


def demean_past(df, cols, test_year):
    """Subtract each county's past-only mean (its rows with year < test_year) from cols, in every row.
    df: a fold's rows (fold_rows), so every county has past rows. A NaN left after demeaning (all steps of a
    month cloudy, or no past value) becomes 0 = "a normal year". Returns the rows and the number of NaNs filled."""
    means = df[df["year"] < test_year].groupby("fips")[cols].mean()   # mean() skips NaN
    out = df.copy()
    out[cols] = out[cols].to_numpy() - means.loc[out["fips"], cols].to_numpy()
    n_filled = int(out[cols].isna().sum().sum())
    out[cols] = out[cols].fillna(0.0)
    return out, n_filled


def detrend_past(df, cols, test_year):
    """Rule 3b: features detrended like the target, with past-only county means and ONE pooled slope per
    feature, all fitted on the training rows (years < test_year):
      x_dm = x - county mean of x,  t_dm = year - county mean year     (county means over training years)
      b    = sum(t_dm * x_dm) / sum(t_dm^2)                            (training rows; blank x left out)
      feature = x - county mean of x - b * (year - county mean year)   (same formula for train and test rows)
    Why: raw NDVI rises over the years, so plain demeaning (rule 3) leaves the test year above its past
    mean and biases forecasts upward. df: a fold's rows (fold_rows). A NaN left (cloudy month) becomes
    0 = "on trend". Returns the rows and the number of NaNs filled."""
    is_past = (df["year"] < test_year).to_numpy()
    past = df[is_past].groupby("fips")
    mean_x = past[cols].mean().loc[df["fips"]].to_numpy()   # mean() skips NaN
    mean_year = past["year"].mean().loc[df["fips"]].to_numpy()
    x_dm = df[cols].to_numpy(dtype=float) - mean_x
    t_dm = df["year"].to_numpy() - mean_year
    blank = np.isnan(x_dm[is_past])
    tx = np.where(blank, 0.0, t_dm[is_past, None] * x_dm[is_past]).sum(axis=0)
    tt = np.where(blank, 0.0, t_dm[is_past, None] ** 2).sum(axis=0)
    feature = x_dm - (tx / tt) * t_dm[:, None]
    out = df.copy()
    n_filled = int(np.isnan(feature).sum())
    out[cols] = np.nan_to_num(feature, nan=0.0)
    return out, n_filled


def linear_fold(rows, tables, steps, test_year, with_lst, detrend=True):
    """Train and test tables of one fold for B1 (with_lst=False) or B1T (with_lst=True).
    rows: fold_rows(...); steps: usable at test_year's report. Features: monthly NDVI (and LST) of those
    steps, made county-relative with rule 3b (detrend=True) or rule 3 (detrend=False, the v1 models).
    Each monthly value uses only its own county-year, so later years cannot leak in (leakage_test checks it).
    Returns train, test, feature column names, NaNs filled with 0."""
    groups = month_steps(test_year, steps)
    features = monthly_ndvi(tables, groups)
    if with_lst:
        features = pd.concat([features, monthly_lst(tables, groups)], axis=1)
    cols = list(features.columns)
    table = rows[ROW_COLS].merge(features.reset_index(), on=["fips", "year"], how="left")
    if detrend:
        table, n_filled = detrend_past(table, cols, test_year)
    else:
        table, n_filled = demean_past(table, cols, test_year)
    train = table[table["year"] < test_year].reset_index(drop=True)
    test = table[table["year"] == test_year].reset_index(drop=True)
    return train, test, cols, n_filled


def weight_acres(master, crop, test_year):
    """{fips: harvested acres} from each county's latest year <= test_year - 1 with acres. Never test_year's."""
    past = master[(master["crop"] == crop) & (master["year"] < test_year) & master["acres"].notna()]
    latest = past.sort_values("year").groupby("fips").tail(1)
    return dict(zip(latest["fips"], latest["acres"]))


# ---------- histograms for XGBoost ----------

def flat_hist(hist, steps):
    """The usable steps' histograms as one flat row per county-year, bins merged in pairs (32 -> 16).
    Column order: step, band, bin. Missing cells (all-zero histograms) become NaN, so XGBoost treats them
    as missing instead of as "zero share in every bin"."""
    merged = hist.reshape(*hist.shape[:3], MERGED_BINS, 2).sum(axis=4)   # the reshape is a view: no copy of hist
    merged[merged.sum(axis=3) == 0] = np.nan   # shares are never negative, so a zero sum = an empty histogram
    return merged[:, steps].reshape(len(hist), -1)


def flat_columns(steps):
    """Column indices of these steps in flat_hist(hist, all 30 steps): select steps from one full matrix."""
    return np.array([step * PER_STEP + i for step in steps for i in range(PER_STEP)])


def flat_name(column, year):
    """A column of the full 30-step flat matrix in words, dated with `year`'s calendar:
    (band, step start "MM-DD", merged bin 0-15, the bin's range in real units)."""
    step, rest = divmod(column, PER_STEP)
    band, merged_bin = divmod(rest, MERGED_BINS)
    lo, hi = merged_bin / MERGED_BINS, (merged_bin + 1) / MERGED_BINS   # on the squeezed 0-1 scale
    name = SHORT_BANDS[band]
    if name.startswith("LST"):
        lo, hi = [TEMP_MIN + x * (TEMP_MAX - TEMP_MIN) - KELVIN for x in (lo, hi)]
        unit = f"{lo:.1f} to {hi:.1f} C"
    elif name == "NDVI":
        unit = f"{lo:.3f} to {hi:.3f}"
    else:
        unit = f"refl {REFL_MAX * lo:.3f} to {REFL_MAX * hi:.3f}"
    return name, step_start(year, step).strftime("%m-%d"), merged_bin, unit


# ---------- leakage test (rule 6) ----------

def leakage_test(years=(2012, 2018, 2025)):
    """For each fold year Y, build the train matrices of B1 and B1T, under rule 3b and under rule 3 (the v1
    models), and fit each twice: (a) from the full data,
    (b) from data with every year >= Y deleted (master, NDVI steps, histograms). Train matrices and
    coefficients must match exactly. The report calendar is kept whole: release dates are announced ahead
    of the season, they are not data. Returns one result row per Y."""
    master = load_master()
    ndvi_rows = load_ndvi_steps()
    report_dates = load_report_dates()
    X, keys = load_histograms()
    tables_full = step_tables(ndvi_rows, X, keys)
    _, key_years = split_keys(keys)
    results = []
    for year in years:
        keep = [i for i, key_year in enumerate(key_years) if key_year < year]
        master_cut = master[master["year"] < year]
        tables_cut = step_tables(ndvi_rows[ndvi_rows["year"] < year], X[keep], [keys[i] for i in keep])
        n_fits, n_same_matrix, n_same_coef, n_test_rows_cut = 0, 0, 0, 0
        for crop in CROPS:
            rows_full, _ = fold_rows(master, crop, year)
            rows_cut, _ = fold_rows(master_cut, crop, year)
            for report in REPORTS:
                if (year, report) not in report_dates:
                    continue
                steps = available_steps(year, report, report_dates)
                for with_lst, detrend in [(False, True), (True, True), (False, False), (True, False)]:
                    train_a, _, cols_a, _ = linear_fold(rows_full, tables_full, steps, year, with_lst, detrend)
                    train_b, test_b, cols_b, _ = linear_fold(rows_cut, tables_cut, steps, year, with_lst, detrend)
                    fit_a = LinearRegression().fit(train_a[cols_a], train_a["anomaly"])
                    fit_b = LinearRegression().fit(train_b[cols_b], train_b["anomaly"])
                    n_fits += 1
                    n_same_matrix += int(cols_a == cols_b and train_a.equals(train_b))
                    n_same_coef += int(np.array_equal(fit_a.coef_, fit_b.coef_)
                                       and fit_a.intercept_ == fit_b.intercept_)
                    n_test_rows_cut += len(test_b)
        results.append({"year": year, "fits": n_fits, "same_matrix": n_same_matrix, "same_coef": n_same_coef,
                        "test_rows_in_cut_data": n_test_rows_cut})
    return results


def leakage_checks():
    """leakage_test() as check rows for print_checks."""
    checks = []
    for row in leakage_test():
        ok = (row["same_matrix"] == row["fits"] and row["same_coef"] == row["fits"]
              and row["test_rows_in_cut_data"] == 0)
        checks.append((f"leakage test Y={row['year']} (B1, B1T, B1_v1, B1T_v1; 2 crops, all reports)",
                       "all train matrices + coefs identical",
                       f"matrices {row['same_matrix']}/{row['fits']}, coefs {row['same_coef']}/{row['fits']}", ok))
    return checks


# ---------- tests ----------

def print_checks(rows):
    """Print a Check | Expected | Got | PASS/FAIL table. rows: list of (check, expected, got, passed)."""
    print("| Check | Expected | Got | PASS/FAIL |")
    print("|---|---|---|---|")
    for check, expected, got, passed in rows:
        print(f"| {check} | {expected} | {got} | {'PASS' if passed else 'FAIL'} |")


def run_tests():
    """Step 1 tests on known cases and on the real data, plus the leakage test. Returns the check rows."""
    checks = []
    report_dates = load_report_dates()

    # 1. Step availability for the 2012 AUG report
    release = report_dates[(2012, "AUG")]
    checks.append(("2012 AUG release date", "2012-08-10", release.date(), str(release.date()) == "2012-08-10"))
    steps = available_steps(2012, "AUG", report_dates)
    last = step_start(2012, steps[-1]).date()
    checks.append(("2012 AUG last usable step start", "2012-07-27", f"{last} (step {steps[-1]})",
                   str(last) == "2012-07-27"))
    step_0804 = [s for s in range(N_STEPS) if str(step_start(2012, s).date()) == "2012-08-04"][0]
    checks.append(("2012-08-04 step usable at 2012 AUG", "no", "yes" if step_0804 in steps else "no",
                   step_0804 not in steps))
    same = [available_steps(y, "NOV", report_dates) == available_steps(y, "JAN", report_dates)
            for y in range(2003, 2026)]
    checks.append(("NOV and JAN usable steps identical", "23 of 23 years", f"{sum(same)} of {len(same)}", all(same)))

    # step_start must match every date in ndvi_steps.csv
    ndvi_rows = load_ndvi_steps()
    pairs = ndvi_rows.drop_duplicates(["year", "step"])
    formula = [str(step_start(y, s).date()) for y, s in zip(pairs["year"], pairs["step"])]
    n_bad = int((pairs["date"].to_numpy() != np.array(formula)).sum())
    checks.append(("step_start == ndvi_steps date, all (year, step)", "0 mismatches", f"{n_bad} of {len(pairs)}",
                   n_bad == 0))

    # 2. Demeaning: past July 0.70, 0.74, 0.72 -> mean 0.72; this year 0.66 -> -0.06
    toy = pd.DataFrame({"fips": ["A"] * 4, "year": [2009, 2010, 2011, 2012], "ndvi_7": [0.70, 0.74, 0.72, 0.66]})
    out, _ = demean_past(toy, ["ndvi_7"], 2012)
    got = out.loc[out["year"] == 2012, "ndvi_7"].iloc[0]
    checks.append(("demean: past 0.70/0.74/0.72, now 0.66", "-0.06", f"{got:.4f}", abs(got + 0.06) < 1e-12))
    # Rule 3b: years 1-3 at 0.70, 0.71, 0.72 -> b = 0.01; year 4 at 0.70 -> trend 0.73, feature -0.03
    toy = pd.DataFrame({"fips": ["A"] * 4, "year": [1, 2, 3, 4], "ndvi_7": [0.70, 0.71, 0.72, 0.70]})
    out, _ = detrend_past(toy, ["ndvi_7"], 4)
    got = out.loc[out["year"] == 4, "ndvi_7"].iloc[0]
    old, _ = demean_past(toy, ["ndvi_7"], 4)
    got_old = old.loc[old["year"] == 4, "ndvi_7"].iloc[0]
    checks.append(("rule 3b: 0.70/0.71/0.72 then 0.70 (b = 0.01, trend 0.73)", "-0.03 (rule 3: -0.01)",
                   f"{got:.4f} (rule 3: {got_old:.4f})", abs(got + 0.03) < 1e-12 and abs(got_old + 0.01) < 1e-12))
    train_part = out[out["year"] < 4]["ndvi_7"]
    checks.append(("rule 3b: train rows of an exact line become 0", "0, 0, 0", list(train_part.round(12)),
                   np.allclose(train_part, 0, atol=1e-12)))
    toy_master = pd.DataFrame({"fips": ["A"] * 4 + ["B"] * 3, "crop": "corn", "anomaly": 1.0, "missing_share": 0.0,
                               "year": [2009, 2010, 2011, 2012, 2010, 2011, 2012]})
    rows, info = fold_rows(toy_master, "corn", 2012)
    checks.append(("fold_rows: county with 2 past years skipped", "B skipped, 1 test row",
                   f"{info['counties_skipped']} county, {info['test_rows_skipped']} test row",
                   info["counties_skipped"] == 1 and info["test_rows_skipped"] == 1 and "B" not in set(rows["fips"])))

    # 3. LST mean of a one-bin histogram = that bin's center
    one_bin = np.zeros(N_BINS)
    one_bin[10] = 1.0
    center = TEMP_MIN + 10.5 * (TEMP_MAX - TEMP_MIN) / N_BINS
    got = hist_mean(one_bin, TEMP_MIN, TEMP_MAX)
    checks.append(("LST mean, all share in bin 10", f"{center:.5f} K", f"{got:.5f} K", abs(got - center) < 1e-9))
    empty = hist_mean(np.zeros(N_BINS), TEMP_MIN, TEMP_MAX)
    checks.append(("LST mean, empty histogram", "NaN", empty, np.isnan(empty)))

    # 4. flat_hist length at the JAN cutoff, and its pieces
    X, keys = load_histograms()
    jan_steps = available_steps(2012, "JAN", report_dates)
    small = X[:50]
    full = flat_hist(small, jan_steps)
    checks.append(("flat_hist length at JAN", "4800 (30 x 10 x 16)", full.shape[1], full.shape[1] == 4800))
    sub = flat_hist(small, steps)
    same = np.array_equal(sub, full[:, flat_columns(steps)], equal_nan=True)
    checks.append(("flat_hist(steps) == full matrix[:, flat_columns(steps)]", "True", same, same))
    cells = full.reshape(50, N_STEPS, len(BANDS), MERGED_BINS)
    present = ~np.isnan(cells[..., 0])
    ok = (np.abs(cells[present].sum(axis=1) - 1).max() < 1e-5
          and np.isnan(cells[~present]).all() and (small.sum(axis=3) > 0).sum() == present.sum())
    checks.append(("merged bins sum to 1; missing cells all NaN", "True", ok, ok))
    column = 18 * PER_STEP + 9 * MERGED_BINS + 13   # step 18, band 9 (NDVI), merged bin 13
    got = flat_name(column, 2012)
    checks.append(("flat_name(step 18, NDVI, bin 13) in 2012", "NDVI 07-27 bin 13, 0.812 to 0.875", got,
                   got == ("NDVI", "07-27", 13, "0.812 to 0.875")))

    # 5. monthly_ndvi with every step usable = master's ndvi_6..ndvi_9 (Phase 1 computed them from all steps)
    master = load_master()
    tables = step_tables(ndvi_rows, X, keys)
    mine = monthly_ndvi(tables, month_steps(2013, jan_steps)).reset_index()
    both = master.drop_duplicates(["fips", "year"]).merge(mine, on=["fips", "year"], suffixes=("", "_mine"))
    diff = max(np.nanmax(np.abs(both[f"ndvi_{m}"] - both[f"ndvi_{m}_mine"])) for m in MONTHS)
    nan_same = all((both[f"ndvi_{m}"].isna() == both[f"ndvi_{m}_mine"].isna()).all() for m in MONTHS)
    checks.append(("monthly_ndvi(all steps) vs master ndvi_6..9", "max diff < 1e-9, same NaNs",
                   f"{diff:.1e}, NaNs same: {nan_same}", diff < 1e-9 and nan_same))

    # 6. LST sanity: July day LST of the corn belt, 2012 hotter than 2014
    july = monthly_lst(tables, {7: [15, 16, 17, 18]}).reset_index()
    mean_2012 = july.loc[july["year"] == 2012, "lst_day_7"].mean()
    mean_2014 = july.loc[july["year"] == 2014, "lst_day_7"].mean()
    checks.append(("July LST_Day, all counties: 2012 vs 2014", "2012 hotter, both 20-40 C",
                   f"{mean_2012:.1f} vs {mean_2014:.1f} C",
                   mean_2012 > mean_2014 and 20 < mean_2014 < 40 and 20 < mean_2012 < 40))

    # 7. Leakage test (rule 6)
    return checks + leakage_checks()


def print_step_table(report_dates):
    """Per report: how the last usable step varies across years (the step set is set per test year)."""
    print("\nLast usable step per report, over years 2003-2025:")
    print("| Report | release dates | last usable step (count of years) | months with data |")
    print("|---|---|---|---|")
    for report in REPORTS:
        last_steps = {}
        months = set()
        releases = []
        for year in range(2003, 2026):
            if (year, report) not in report_dates:
                continue
            steps = available_steps(year, report, report_dates)
            last_steps[steps[-1]] = last_steps.get(steps[-1], 0) + 1
            months.add(tuple(sorted(month_steps(year, steps))))
            releases.append(report_dates[(year, report)].strftime("%m-%d"))
        text = ", ".join(f"step {s} ({n})" for s, n in sorted(last_steps.items()))
        print(f"| {report} | {min(releases)} to {max(releases)} | {text} | {sorted(months)} |")


if __name__ == "__main__":
    print_checks(run_tests())
    print_step_table(load_report_dates())
