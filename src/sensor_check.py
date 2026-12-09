"""Pre-Phase 3 sensor check: is B1T's LST_Day drift a sensor effect (orbit drift) or real weather?

Aqua (MYD11A2 LST) stopped orbit maintenance and began drifting to a later overpass in July 2021; Terra
(MOD09A1 reflectance, NDVI) stopped inclination maneuvers in 2020 and drifts to an earlier overpass.
So 2021-2025 values may shift for sensor reasons.

  residuals  (a) Rule-3b residuals by test year 2008-2025 of the Jun-Aug mean LST_Day, LST_Night, NDVI
                 and NIR (b02): fold Y's past-only county mean and pooled slope (features.detrend_past),
                 test-year rows only, acre-weighted belt mean (weights as in the models). A line is fitted
                 on 2008-2021 and the 2022-2025 mean is compared with it.
  gap        (b, c) Raw Jun-Aug LST minus gridMET air temperature (LST_Day - tmmx, LST_Night - tmmn, deg C)
                 per county-year, belt mean by year 2003-2025. Per gap: slope over 2003-2021 (slow drift),
                 2022-2025 vs the extended line (orbit step), Welch t-test, verdict (gap_test).
                 Also: is 2025's high NIR / NDVI residual on the same line vs the belt corn anomaly as the
                 other years (a lush crop) or far off it (sensor suspect)? Needs the gridMET CSVs of
                 src/gee_gridmet.py in data/raw/gridmet/ and part (a)'s results/sensor_residuals.csv.

Run from the repo root: .venv/bin/python -m src.sensor_check residuals | gap
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")   # files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src import features
from src.gee_gridmet import GRIDMET_FOLDER

RESULTS = "results"
FIGURES = "results/figures"
SEASON_MONTHS = [6, 7, 8]
NIR = features.BANDS.index("sur_refl_b02")
VARIABLES = ["lst_day", "lst_night", "ndvi", "nir"]
LABELS = {"lst_day": "LST_Day", "lst_night": "LST_Night", "ndvi": "NDVI", "nir": "NIR reflectance (b02)"}
UNITS = {"lst_day": "deg C", "lst_night": "deg C", "ndvi": "NDVI", "nir": "reflectance"}
TEST_YEARS = list(range(2008, 2026))
FIT_LAST = 2021            # the line is fitted on years up to here; the years after are compared with it
FIRST_YEAR = 2003

INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"corn": "#257de0", "soy": "#f47230", "acre-weighted": "#257de0", "plain mean": "#9c9c9c"}


def season_steps(year):
    """Steps whose 8-day window starts in June, July or August of this year."""
    return [s for s in range(features.N_STEPS) if features.step_start(year, s).month in SEASON_MONTHS]


def season_table():
    """Jun-Aug mean per (fips, year) of LST_Day, LST_Night (deg C), NDVI and NIR, raw. Blank steps skipped."""
    X, keys = features.load_histograms()
    tables = features.step_tables(features.load_ndvi_steps(), X, keys)
    index = tables["lst_day"].index
    tables["nir"] = pd.DataFrame(features.hist_mean(X[:, :, NIR, :], 0, features.REFL_MAX), index=index)
    del X
    years = index.get_level_values("year").to_numpy()
    columns = {}
    for name in VARIABLES:
        wide = tables[name].reindex(index)
        values = np.full(len(index), np.nan)
        for year in np.unique(years):
            rows = years == year
            values[rows] = wide.loc[rows, season_steps(year)].mean(axis=1).to_numpy()
        columns[name] = values
    return pd.DataFrame(columns, index=index).reset_index()


def weighted_mean(values, weights):
    """Weighted mean that skips NaN values."""
    ok = ~np.isnan(values)
    return float(np.average(values[ok], weights=weights[ok]))


def belt_residuals(master, season):
    """(crop, test_year, variable, belt_residual): rule-3b test-year values, acre-weighted belt mean."""
    rows_out = []
    for crop in features.CROPS:
        for year in TEST_YEARS:
            rows, _ = features.fold_rows(master, crop, year)
            table = rows[features.ROW_COLS].merge(season, on=["fips", "year"], how="left")
            table, _ = features.detrend_past(table, VARIABLES, year)
            test = table[table["year"] == year]
            acres = features.weight_acres(master, crop, year)
            weights = test["fips"].map(acres).to_numpy(dtype=float)
            keep = ~np.isnan(weights)
            for name in VARIABLES:
                rows_out.append({"crop": crop, "test_year": year, "variable": name,
                                 "belt_residual": weighted_mean(test[name].to_numpy()[keep], weights[keep])})
    return pd.DataFrame(rows_out)


def line_check(df, year_col, value_col):
    """Fit a line on years <= FIT_LAST; compare the later years' mean with that line.
    departure = mean(actual - line) over the later years; sd = scatter of the fit years around the line."""
    fit = df[df[year_col] <= FIT_LAST]
    late = df[df[year_col] > FIT_LAST]
    slope, intercept = np.polyfit(fit[year_col], fit[value_col], 1)
    sd = float(np.std(fit[value_col] - (intercept + slope * fit[year_col]), ddof=2))
    line_late = intercept + slope * late[year_col]
    departure = float((late[value_col] - line_late).mean())
    return {"slope_to_2021": slope, "mean_2022_2025": float(late[value_col].mean()),
            "line_2022_2025": float(line_late.mean()), "departure": departure, "sd_around_line": sd,
            "departure_in_sd": departure / sd}


def style(ax, title, ylabel):
    """Recessive axes, as in notebook 04."""
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=INK_2)


def shade_late(ax):
    """Grey band over 2022-2025, the years compared with the earlier ones."""
    ax.axvspan(FIT_LAST + 0.5, 2025.5, color="#f2f2f2", zorder=0)


def plot_residuals(res):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), sharex=True)
    for ax, name in zip(axes.flat, VARIABLES):
        shade_late(ax)
        for crop in features.CROPS:
            g = res[(res["crop"] == crop) & (res["variable"] == name)]
            ax.plot(g["test_year"], g["belt_residual"], color=COLOR[crop], linewidth=1.6, marker="o",
                    markersize=4.5, label=f"{crop} rows")
            fit = g[g["test_year"] <= FIT_LAST]
            slope, intercept = np.polyfit(fit["test_year"], fit["belt_residual"], 1)
            ax.plot(TEST_YEARS, intercept + slope * np.array(TEST_YEARS), color=COLOR[crop], linewidth=1,
                    linestyle="--")
        ax.axhline(0, color=INK_2, linewidth=0.8)
        style(ax, f"{LABELS[name]}: rule-3b residual of the test year, belt mean", UNITS[name])
        ax.set_xticks(range(2008, 2026, 2))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.03), ncol=2, frameon=False,
               fontsize=9)
    fig.text(0.5, 0.008, "dashed: line fitted on 2008-2021; grey band: 2022-2025", ha="center",
             color=INK_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f"{FIGURES}/sensor_residuals.png", dpi=150)


def run_residuals():
    master = features.load_master()
    season = season_table()
    res = belt_residuals(master, season)
    res.to_csv(f"{RESULTS}/sensor_residuals.csv", index=False)
    summary = pd.DataFrame([{"crop": crop, "variable": name,
                             **line_check(res[(res["crop"] == crop) & (res["variable"] == name)],
                                          "test_year", "belt_residual")}
                            for crop in features.CROPS for name in VARIABLES])
    summary.to_csv(f"{RESULTS}/sensor_residuals_summary.csv", index=False)
    plot_residuals(res)
    print("Rule-3b belt residuals by test year (acre-weighted):")
    print(res.pivot_table(index="test_year", columns=["crop", "variable"], values="belt_residual").round(4)
          .to_string())
    print("\nLine fitted on 2008-2021 vs the 2022-2025 mean:")
    print(summary.round(4).to_string(index=False))


def load_gridmet():
    """Jun-Aug mean of the monthly tmmx, tmmn per (fips, year), deg C, from data/raw/gridmet/*.csv."""
    paths = sorted(glob.glob(os.path.join(GRIDMET_FOLDER, "gridmet_*.csv")))
    if not paths:
        raise FileNotFoundError(f"no gridmet_*.csv in {GRIDMET_FOLDER}: download the exports first")
    raw = pd.concat([pd.read_csv(p, dtype={"GEOID": str}) for p in paths], ignore_index=True)
    raw = raw[raw["month"].isin(SEASON_MONTHS)]
    out = raw.groupby(["GEOID", "year"])[["tmmx", "tmmn"]].mean() - features.KELVIN
    return out.reset_index().rename(columns={"GEOID": "fips"}), raw, paths


def gap_test(years, values):
    """Slow drift and step tests on one yearly series (2003-2025), against the line fitted on 2003-2021.
    slope: OLS slope over 2003-2021 with its standard error and p-value.
    step: mean(2022-2025 minus the extended line), in deg C and in SDs of the 2003-2021 residuals; its
      t-test uses the error of a mean of 4 new years around an estimated line,
      se = sd * sqrt(1/m + 1/n + (mean late year - mean fit year)^2 / Sxx), df = n - 2.
    welch: 2022-2025 mean vs 2003-2021 mean (ignores any slope).
    Verdict, fixed before looking (p < 0.05 counts): neither -> weather (flat, no step); slope only ->
    slow sensor drift (slope); step only -> orbit step (step); both -> unclear."""
    years, values = np.asarray(years, dtype=float), np.asarray(values, dtype=float)
    fit, late = years <= FIT_LAST, years > FIT_LAST
    reg = stats.linregress(years[fit], values[fit])
    resid = values[fit] - (reg.intercept + reg.slope * years[fit])
    n, m = fit.sum(), late.sum()
    sd = float(np.sqrt((resid ** 2).sum() / (n - 2)))
    step = float((values[late] - (reg.intercept + reg.slope * years[late])).mean())
    sxx = ((years[fit] - years[fit].mean()) ** 2).sum()
    se_step = sd * np.sqrt(1 / m + 1 / n + (years[late].mean() - years[fit].mean()) ** 2 / sxx)
    step_p = float(2 * stats.t.sf(abs(step / se_step), n - 2))
    welch = stats.ttest_ind(values[late], values[fit], equal_var=False)
    slope_hit, step_hit = reg.pvalue < 0.05, step_p < 0.05
    verdict = {(False, False): "weather (flat, no step)", (True, False): "slow sensor drift (slope)",
               (False, True): "orbit step (step)", (True, True): "unclear"}[(slope_hit, step_hit)]
    return {"slope_2003_2021": reg.slope, "slope_se": reg.stderr, "slope_p": reg.pvalue,
            "step": step, "step_in_sd": step / sd, "sd_residuals": sd, "step_t": step / se_step, "step_p": step_p,
            "mean_2003_2021": values[fit].mean(), "mean_2022_2025": values[late].mean(),
            "welch_t": welch.statistic, "welch_df": welch.df, "welch_p": welch.pvalue, "verdict": verdict}


def yearly_gap(master):
    """Belt mean by year of raw Jun-Aug LST, gridMET air temperature and their gap (deg C)."""
    season = season_table()
    air, raw, paths = load_gridmet()
    print(f"gridMET: {len(paths)} files, {len(raw):,} county-months, {air['fips'].nunique()} counties, "
          f"years {air['year'].min()}-{air['year'].max()}")
    both = season.merge(air, on=["fips", "year"], how="inner")
    both["gap_day"] = both["lst_day"] - both["tmmx"]
    both["gap_night"] = both["lst_night"] - both["tmmn"]
    # Fixed weight per county (mean corn acres over all years), so the yearly mean is not moved by
    # counties entering or leaving the NASS sample. The plain mean over all counties is the second check.
    corn = master[(master["crop"] == "corn") & master["acres"].notna()]
    both["weight"] = both["fips"].map(corn.groupby("fips")["acres"].mean()).fillna(0).to_numpy()
    rows = []
    for year, g in both.groupby("year"):
        row = {"year": year, "n_counties": int(g["gap_day"].notna().sum())}
        for col in ["lst_day", "tmmx", "gap_day", "lst_night", "tmmn", "gap_night"]:
            row[col] = weighted_mean(g[col].to_numpy(), g["weight"].to_numpy())
            row[f"{col}_plain"] = float(g[col].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def belt_anomaly(master):
    """(test_year, belt_corn_anomaly): acre-weighted mean corn anomaly (bu/acre) over the same test rows
    and weights as the corn residuals of part (a), so both describe the same counties."""
    rows_out = []
    for year in TEST_YEARS:
        rows, _ = features.fold_rows(master, "corn", year)
        test = rows[rows["year"] == year]
        weights = test["fips"].map(features.weight_acres(master, "corn", year)).to_numpy(dtype=float)
        keep = ~np.isnan(weights)
        rows_out.append({"test_year": year,
                         "belt_corn_anomaly": weighted_mean(test["anomaly"].to_numpy()[keep], weights[keep])})
    return pd.DataFrame(rows_out)


def crop_or_sensor(master):
    """Does 2025's high NIR / NDVI residual fit the crop? Line of residual on belt corn anomaly, fitted on
    2008-2024; each year's distance from it in SDs of the fit residuals (2025 is outside the fit)."""
    res_path = f"{RESULTS}/sensor_residuals.csv"
    if not os.path.exists(res_path):
        raise FileNotFoundError(f"{res_path} missing: run `python -m src.sensor_check residuals` first")
    res = pd.read_csv(res_path)
    corn = res[res["crop"] == "corn"].pivot(index="test_year", columns="variable", values="belt_residual")
    table = belt_anomaly(master).set_index("test_year").join(corn[["nir", "ndvi"]])
    fit = table.index < 2025
    summary = []
    for name in ["nir", "ndvi"]:
        reg = stats.linregress(table.loc[fit, "belt_corn_anomaly"], table.loc[fit, name])
        table[f"{name}_line"] = reg.intercept + reg.slope * table["belt_corn_anomaly"]
        resid = table[name] - table[f"{name}_line"]
        sd = float(np.sqrt((resid[fit] ** 2).sum() / (fit.sum() - 2)))
        table[f"{name}_off_line_sd"] = resid / sd
        summary.append({"variable": name, "slope_per_bu": reg.slope, "r_2008_2024": reg.rvalue,
                        "sd_residuals": sd, "off_line_2025": float(resid.loc[2025]),
                        "off_line_2025_in_sd": float(resid.loc[2025] / sd),
                        "largest_other_year_in_sd": float(resid[fit].abs().max() / sd)})
    return table.reset_index(), pd.DataFrame(summary)


def run_gap():
    master = features.load_master()
    yearly = yearly_gap(master)
    yearly.to_csv(f"{RESULTS}/sensor_gap.csv", index=False)
    tests = pd.DataFrame([{"gap": col, **gap_test(yearly["year"], yearly[col])}
                          for col in ["gap_day", "gap_night", "gap_day_plain", "gap_night_plain"]])
    tests.to_csv(f"{RESULTS}/sensor_gap_test.csv", index=False)
    plot_gap(yearly)
    lush, lush_summary = crop_or_sensor(master)
    lush.to_csv(f"{RESULTS}/sensor_2025_crop_check.csv", index=False)
    lush_summary.to_csv(f"{RESULTS}/sensor_2025_crop_check_summary.csv", index=False)
    plot_crop_or_sensor(lush)
    print(yearly.round(3).to_string(index=False))
    print("\nGap tests (yearly belt means; slope on 2003-2021 n = 19, step on 2022-2025 n = 4):")
    print(tests.round(4).to_string(index=False))
    print("\n2025 crop or sensor: residual vs belt corn anomaly, line fitted on 2008-2024:")
    print(lush.round(4).to_string(index=False))
    print(lush_summary.round(4).to_string(index=False))


def plot_gap(yearly):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True)
    for ax, (col, title) in zip(axes, [("gap_day", "LST_Day minus tmmx (daytime)"),
                                       ("gap_night", "LST_Night minus tmmn (night)")]):
        shade_late(ax)
        for kind, suffix in [("acre-weighted", ""), ("plain mean", "_plain")]:
            ax.plot(yearly["year"], yearly[col + suffix], color=COLOR[kind], linewidth=1.6, marker="o",
                    markersize=4.5, label=kind, linestyle="-" if kind == "acre-weighted" else ":")
        early = yearly[yearly["year"] <= FIT_LAST]
        slope, intercept = np.polyfit(early["year"], early[col], 1)
        ax.plot([FIRST_YEAR, 2025], [intercept + slope * FIRST_YEAR, intercept + slope * 2025], color=INK,
                linewidth=1, linestyle="--")
        style(ax, f"{title}, Jun-Aug belt mean", "deg C")
        ax.set_xticks(range(2003, 2026, 2))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.04), ncol=2, frameon=False,
               fontsize=9)
    fig.text(0.5, 0.008, "dashed: line fitted on 2003-2021 (acre-weighted), extended; grey band: 2022-2025",
             ha="center", color=INK_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(f"{FIGURES}/sensor_gap.png", dpi=150)


def plot_crop_or_sensor(table):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    fit = table["test_year"] < 2025
    for ax, (name, title) in zip(axes, [("nir", "NIR (b02)"), ("ndvi", "NDVI")]):
        x = table["belt_corn_anomaly"]
        order = np.argsort(x.to_numpy())
        ax.plot(x.to_numpy()[order], table[f"{name}_line"].to_numpy()[order], color=INK_2, linewidth=1,
                linestyle="--")
        ax.scatter(x[fit], table.loc[fit, name], s=42, color=COLOR["corn"], edgecolor="white", linewidth=1,
                   zorder=3, label="2008-2024")
        ax.scatter(x[~fit], table.loc[~fit, name], s=60, color=COLOR["soy"], edgecolor="white", linewidth=1,
                   zorder=4, label="2025")
        for _, r in table[table["test_year"].isin([2012, 2019, 2025])].iterrows():
            ax.annotate(str(int(r["test_year"])), (r["belt_corn_anomaly"], r[name]), textcoords="offset points",
                        xytext=(6, 4), color=INK, fontsize=9)
        ax.axhline(0, color="#bdbdbd", linewidth=0.8)
        style(ax, f"{title} rule-3b residual vs belt corn anomaly", UNITS[name])
        ax.set_xlabel("acre-weighted belt corn anomaly (bu/acre)", color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.04), ncol=2, frameon=False,
               fontsize=9)
    fig.text(0.5, 0.008, "dashed: line fitted on 2008-2024; 2025 is outside the fit", ha="center",
             color=INK_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(f"{FIGURES}/sensor_2025_crop_check.png", dpi=150)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "residuals"
    {"residuals": run_residuals, "gap": run_gap}[what]()
