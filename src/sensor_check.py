"""Pre-Phase 3 sensor check: is B1T's LST_Day drift a sensor effect (orbit drift) or real weather?

Aqua (MYD11A2 LST) stopped orbit maintenance and began drifting to a later overpass in July 2021; Terra
(MOD09A1 reflectance, NDVI) stopped inclination maneuvers in 2020 and drifts to an earlier overpass.
So 2021-2025 values may shift for sensor reasons.

  residuals  (a) Rule-3b residuals by test year 2008-2025 of the Jun-Aug mean LST_Day, LST_Night, NDVI
                 and NIR (b02): fold Y's past-only county mean and pooled slope (features.detrend_past),
                 test-year rows only, acre-weighted belt mean (weights as in the models). A line is fitted
                 on 2008-2021 and the 2022-2025 mean is compared with it.
  gap        (b, c) Raw Jun-Aug LST minus gridMET air temperature (LST_Day - tmmx, LST_Night - tmmn, deg C)
                 per county-year, belt mean by year 2003-2025, then a Welch t-test 2003-2021 vs 2022-2025.
                 A step after 2021 = sensor drift; a flat gap = real weather. Needs the gridMET CSVs of
                 src/gee_gridmet.py in data/raw/gridmet/.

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


def run_gap():
    master = features.load_master()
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
    yearly = pd.DataFrame(rows)
    yearly.to_csv(f"{RESULTS}/sensor_gap.csv", index=False)
    tests = []
    for col in ["gap_day", "gap_night", "gap_day_plain", "gap_night_plain"]:
        early = yearly.loc[yearly["year"] <= FIT_LAST, col]
        late = yearly.loc[yearly["year"] > FIT_LAST, col]
        t = stats.ttest_ind(late, early, equal_var=False)
        tests.append({"gap": col, "mean_2003_2021": early.mean(), "mean_2022_2025": late.mean(),
                      "difference": late.mean() - early.mean(), "sd_2003_2021": early.std(),
                      "n_early": len(early), "n_late": len(late), "welch_t": t.statistic,
                      "welch_df": t.df, "p_two_sided": t.pvalue})
    tests = pd.DataFrame(tests)
    tests.to_csv(f"{RESULTS}/sensor_gap_test.csv", index=False)
    plot_gap(yearly)
    print(yearly.round(3).to_string(index=False))
    print("\nWelch t-test, 2022-2025 vs 2003-2021 (yearly belt means; n = 4 vs 19, so low power):")
    print(tests.round(4).to_string(index=False))


def plot_gap(yearly):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharex=True)
    for ax, (col, title) in zip(axes, [("gap_day", "LST_Day minus tmmx (daytime)"),
                                       ("gap_night", "LST_Night minus tmmn (night)")]):
        shade_late(ax)
        for kind, suffix in [("acre-weighted", ""), ("plain mean", "_plain")]:
            ax.plot(yearly["year"], yearly[col + suffix], color=COLOR[kind], linewidth=1.6, marker="o",
                    markersize=4.5, label=kind, linestyle="-" if kind == "acre-weighted" else ":")
        early = yearly[yearly["year"] <= FIT_LAST]
        late = yearly[yearly["year"] > FIT_LAST]
        ax.hlines(early[col].mean(), FIRST_YEAR, FIT_LAST, color=INK, linewidth=1, linestyle="--")
        ax.hlines(late[col].mean(), FIT_LAST + 1, 2025, color=INK, linewidth=1, linestyle="--")
        style(ax, f"{title}, Jun-Aug belt mean", "deg C")
        ax.set_xticks(range(2003, 2026, 2))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.text(0.5, 0.005, "dashed: mean of 2003-2021 and of 2022-2025 (acre-weighted); grey band: 2022-2025",
             ha="center", color=INK_2, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(f"{FIGURES}/sensor_gap.png", dpi=150)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "residuals"
    {"residuals": run_residuals, "gap": run_gap}[what]()
