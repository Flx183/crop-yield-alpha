"""Builds notebooks/04_baselines.ipynb (Phase 2 Step 5), unexecuted. Run from the repo root:
  .venv/bin/python scripts/build_04.py [output path]
then execute it with the crop-yield-alpha kernel (jupyter nbconvert --execute --inplace)."""
import sys

import nbformat as nbf

OUTPUT = sys.argv[1] if len(sys.argv) > 1 else "notebooks/04_baselines.ipynb"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md("""
# 04 Baselines

Phase 2, Step 5: the honest out-of-sample scoreboard of the baselines the CNN must beat (Gate 2).
This notebook only **loads** `results/predictions/*.csv` and **scores** them with `src/evaluate.py`;
no model is fitted here (that is `src/baselines.py`).

**Models** (one per crop x report, expanding window: test years 2008-2025, each trained on years before it):

| Model | What it is |
|---|---|
| B0 | trend only: predicted anomaly = 0 (forecast = the county's past-only trend) |
| B1 | OLS on monthly NDVI (Jun-Sep, usable steps), features county-relative by **rule 3b** |
| B1T | B1 plus monthly LST_Day and LST_Night, rule 3b |
| B1_v1, B1T_v1 | the same with **rule 3** (past-only demeaning only), kept for the record |
| B2 | XGBoost on the raw flattened histograms of every usable step |
| B2D | XGBoost (same fixed settings) on histograms of the usable steps from June 1, every column rule 3b |

**Rule 3b** (features detrended like the target): for fold Y, county means and one pooled slope per feature
are fitted on the training years only, and every row gets `x - county mean - b * (year - county mean year)`.
**Why the v1 models are still here:** the upward bias of rule 3 was found after seeing test results (STOP 2).
The fix is a rule (features detrended like the target), not a tuned number, and the old numbers are kept so
the change can be judged.

**Reports:** AUG, SEP, OCT, NOV, JAN (no OCT report in 2013 and 2025). NOV and JAN have the same usable steps
in every year, so JAN predictions are copies of NOV: county scores at JAN equal NOV, and JAN matters only for
the national table and the direction preview. Figures skip JAN.

Outputs: tables `results/04_*.csv`, figures `results/figures/04_*.png`.
""")

code('''
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# The notebook sits in notebooks/: work from the repo root so paths match the src/ scripts
if os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
sys.path.insert(0, os.getcwd())
from src import evaluate

RESULTS = "results"
FIGURES = "results/figures"
os.makedirs(FIGURES, exist_ok=True)
REPORTS_FIG = ["AUG", "SEP", "OCT", "NOV"]   # JAN = NOV copies, left out of figures
ORDER = ["B0", "B1_v1", "B1T_v1", "B1", "B1T", "B2", "B2D"]
BAR_MODELS = ["B0", "B1", "B1T", "B2", "B2D"]   # the CNN bar ignores the biased v1 models
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

# Colors follow the model, in the fixed categorical order; a v1 model wears its fixed model's hue, dashed
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"B1": "#257de0", "B1_v1": "#257de0", "B1T": "#f47230", "B1T_v1": "#f47230",
         "B2": "#00b894", "B2D": "#f2a600", "USDA": "#ee7fac", "ORACLE": "#008a17", "B0": "#9c9c9c"}
DASH = {"B1_v1": "--", "B1T_v1": "--", "B0": ":"}


def style(ax, title, ylabel):
    """Recessive axes: no top/right frame, light horizontal grid, grey ticks, text in ink colors."""
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=INK_2)
    if ax.get_xlim()[1] > 2000:   # a test-year axis: whole years only
        ax.set_xticks(range(2008, 2026, 2))


def line(ax, x, y, model, label=None):
    """One model's line: 2 px, markers at the points."""
    ax.plot(x, y, color=COLOR[model], linestyle=DASH.get(model, "-"), linewidth=1.6, marker="o",
            markersize=4.5, label=label or model)


preds = evaluate.load_predictions()
evaluate.check_same_rows(preds)   # rule 4: raises if any model is scored on other rows
# Phase 2 models only: later phases add files to results/predictions/ (B1G, CNN, ENS, ...) (fix 2026-12-14)
preds = preds[preds["model"].isin(ORDER)].reset_index(drop=True)
MODELS = [m for m in ORDER if m in set(preds["model"])]
print("models:", MODELS)
print("rows per model:", preds.groupby("model").size().iloc[0], "| test years:",
      preds["test_year"].min(), "-", preds["test_year"].max())
''')

md("""
## 1. County scoreboard

Pooled over test years. OOS R2 = 1 - SSE_model / SSE_B0 (B0 predicts 0, so B0 is 0 by definition).
"Beats B0" = years with a lower per-year county RMSE than B0 on the same rows, one-sided binomial p.
""")

code('''
scores = evaluate.county_scores(preds)
scores.to_csv(f"{RESULTS}/04_county_scoreboard.csv", index=False)


def wide(table, value, models):
    """crop x report rows, one column per model, reports in release order."""
    table = table[table["model"].isin(models)]
    out = table.pivot_table(index=["crop", "report"], columns="model", values=value, aggfunc="first", sort=False)
    return out[[m for m in models if m in out.columns]]


print("County OOS R2:")
display(wide(scores, "oos_r2", MODELS).round(3))
print("County RMSE (bu/acre):")
display(wide(scores, "rmse", MODELS).round(2))
scores["beats_b0"] = [f"{k}/{n} (p={p:.3f})" for k, n, p in
                      zip(scores["beats_b0_k"], scores["beats_b0_n"], scores["beats_b0_p"])]
print("Beats B0 in k of n years:")
display(wide(scores, "beats_b0", [m for m in MODELS if m != "B0"]))
print("Pearson r and median within-year r:")
display(wide(scores, "r", MODELS[1:]).round(3).join(wide(scores, "within_year_r", MODELS[1:]).round(3),
                                                    rsuffix=" within-yr"))
''')

md("""
### 1b. Bias and drift check, and OOS R2 without 2012

Mean county error (pred - actual, bu/acre) and the slope of each year's mean error against the test year
(bu/acre per year), with and without 2012. A drifting feature shows up as a bias and a slope. Without 2012
matters: the drought sits early in the window, so it alone tilts every slope (B0 predicts 0, so its slope is
minus the actual anomaly's own trend, corn -0.41 with 2012).
""")

code('''
bias = evaluate.bias_table(preds)
bias.to_csv(f"{RESULTS}/04_bias.csv", index=False)
print("Mean county error (bu/acre):")
display(wide(bias, "mean_error", MODELS).drop(index="JAN", level="report").round(2))
print("Slope of the yearly mean error vs test year (bu/acre per year):")
display(wide(bias, "error_slope_per_year", MODELS).drop(index="JAN", level="report").round(2))
print("Same slope without 2012:")
display(wide(bias, "error_slope_no2012", MODELS).drop(index="JAN", level="report").round(2))

no_2012 = evaluate.county_scores(preds[preds["test_year"] != 2012])
no_2012.to_csv(f"{RESULTS}/04_county_scoreboard_no2012.csv", index=False)
print("County OOS R2 without 2012:")
display(wide(no_2012, "oos_r2", MODELS).drop(index="JAN", level="report").round(3))
''')

code('''
by_year = evaluate.county_year_scores(preds)
errors = preds.assign(error=preds["pred_anomaly"] - preds["actual_anomaly"])
yearly_error = errors.groupby(["model", "crop", "report", "test_year"])["error"].mean().reset_index()
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
for ax, crop in zip(axes, ["corn", "soy"]):
    for model in [m for m in ["B0", "B1T_v1", "B1T", "B2", "B2D"] if m in MODELS]:
        g = yearly_error[(yearly_error["model"] == model) & (yearly_error["crop"] == crop)
                         & (yearly_error["report"] == "SEP")]
        line(ax, g["test_year"], g["error"], model)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    style(ax, f"{crop}, SEP: yearly mean county error (pred - actual)", "bu/acre")
axes[0].legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(f"{FIGURES}/04_bias_by_year.png", dpi=150)
plt.show()
''')

md("""
## 2. OOS R2 by report month

Does skill grow from AUG to NOV as more of the season is visible? Dashed = the rule-3 (v1) version of the same model.
""")

code('''
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
x = np.arange(len(REPORTS_FIG))
for ax, crop in zip(axes, ["corn", "soy"]):
    for model in [m for m in MODELS if m != "B0"]:
        g = scores[(scores["model"] == model) & (scores["crop"] == crop)].set_index("report").loc[REPORTS_FIG]
        line(ax, x, g["oos_r2"], model)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_xticks(x, REPORTS_FIG)
    style(ax, f"{crop}: county OOS R2 by report (B0 = 0)", "OOS R2")
axes[0].legend(frameon=False, fontsize=9, ncol=2)
fig.tight_layout()
fig.savefig(f"{FIGURES}/04_oos_r2_by_report.png", dpi=150)
plt.show()
''')

md("""
## 3. Per-year county RMSE

All models, every year (table); the figure shows the SEP report. Corn 2012 should be B0's worst year.
""")

code('''
by_year.to_csv(f"{RESULTS}/04_county_by_year.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
for ax, crop in zip(axes, ["corn", "soy"]):
    for model in [m for m in BAR_MODELS if m in MODELS]:
        g = by_year[(by_year["model"] == model) & (by_year["crop"] == crop) & (by_year["report"] == "SEP")]
        line(ax, g["test_year"], g["rmse"], model)
    style(ax, f"{crop}, SEP: county RMSE by test year", "bu/acre")
axes[0].legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(f"{FIGURES}/04_rmse_by_year.png", dpi=150)
plt.show()

b0_corn = by_year[(by_year["model"] == "B0") & (by_year["crop"] == "corn") & (by_year["report"] == "SEP")]
worst = b0_corn.loc[b0_corn["rmse"].idxmax()]
print(f"corn B0 worst year: {worst['test_year']} (RMSE {worst['rmse']:.1f} bu/acre)")
print("corn 2012 county RMSE by model (bu/acre):")
display(by_year[(by_year["crop"] == "corn") & (by_year["test_year"] == 2012) & (by_year["report"] != "JAN")]
        .pivot_table(index="report", columns="model", values="rmse", sort=False)[MODELS].round(1))
''')

md("""
## 4. National table

National forecast = national trend x (1 + acre-weighted county anomaly / acre-weighted county trend), with each
county's acres from its latest year before the test year. Truth = January Annual Summary yield as first released.
ORACLE = the same formula with the actual county anomalies (the error left from aggregation alone).
USDA = USDA's own number at that report (at JAN it is the truth itself, so "beats USDA" is n/a).
Known limitation: the counties are the ones NASS published that year, which is not known in real time.
""")

code('''
nat_annual, usda = evaluate.load_national_inputs()
nat = evaluate.national_forecasts(preds, nat_annual, usda)
nat.to_csv(f"{RESULTS}/04_national_forecasts.csv", index=False)
nat_scores = evaluate.national_scores(nat)
nat_scores.to_csv(f"{RESULTS}/04_national_scoreboard.csv", index=False)
nat_order = MODELS + ["ORACLE", "USDA"]
print("National RMSE (bu/acre):")
display(wide(nat_scores, "rmse", nat_order).round(2))
print("National MAE (bu/acre):")
display(wide(nat_scores, "mae", nat_order).round(2))
nat_scores["beats_usda"] = [f"{k:.0f}/{n} (p={p:.3f})" if k == k else "n/a" for k, n, p in
                            zip(nat_scores["beats_usda_k"], nat_scores["beats_usda_n"], nat_scores["beats_usda_p"])]
print("Years with a smaller absolute error than USDA at the same report:")
display(wide(nat_scores, "beats_usda", nat_order[:-1]))
print("counties left out for lack of past acres:", int(nat["n_no_weight"].sum()))
''')

md("""
## 5. Corn national forecast vs truth, by year

AUG forecasts only, so every line uses the same information date: B0, the best county model at AUG (CNN bar),
USDA's August forecast, and the January truth.
""")

code('''
bar = evaluate.cnn_bar(scores, nat_scores, BAR_MODELS)
best_aug = bar[(bar["crop"] == "corn") & (bar["report"] == "AUG")]["best_model"].iloc[0]
fig, ax = plt.subplots(figsize=(12, 4.6))
corn_aug = nat[(nat["crop"] == "corn") & (nat["report"] == "AUG")]
truth = corn_aug.drop_duplicates("test_year")
ax.plot(truth["test_year"], truth["truth"], color=INK, linewidth=2.2, marker="o", markersize=5,
        label="truth (January)")
for model, label in [("USDA", "USDA August"), (best_aug, f"{best_aug} (best county model, AUG)"), ("B0", "B0")]:
    g = corn_aug[corn_aug["model"] == model]
    line(ax, g["test_year"], g["nat_pred"], model, label)
style(ax, "Corn national yield: August forecasts vs January truth", "bu/acre")
ax.legend(frameon=False, fontsize=9, loc="lower right")
fig.tight_layout()
fig.savefig(f"{FIGURES}/04_national_corn_aug.png", dpi=150)
plt.show()
''')

md("""
## 6. Direction preview (INFO only; the trading test is Phase 4)

For SEP, OCT, NOV, JAN: did the model's national forecast sit on the same side of USDA's previous number as
USDA's own revision? Zero revisions and AUG (no previous report) are dropped. `prev_skipped` marks NOV 2013 and
NOV 2025, compared with SEP because there was no OCT report; Phase 1 skipped those two events.
""")

code('''
events = evaluate.direction_events(nat, usda)
events.to_csv(f"{RESULTS}/04_direction_events.csv", index=False)
preview = evaluate.direction_preview(events)
preview.to_csv(f"{RESULTS}/04_direction_preview.csv", index=False)
preview["hits"] = [f"{k}/{n} (p={p:.3f})" for k, n, p in zip(preview["hits"], preview["n"], preview["p"])]
display(wide(preview, "hits", [m for m in MODELS if not m.endswith("_v1")] + ["ORACLE"]))
print("marked events per model and crop (NOV vs SEP):", int(preview["n_prev_skipped"].max()))
''')

md("""
## 7. B1 coefficients across folds

Stable or jumping? B1 at NOV (all four months visible), bu/acre per unit of rule-3b NDVI.
""")

code('''
coefs = pd.read_csv(f"{RESULTS}/04_linear_coefs.csv")
stability = (coefs[coefs["feature"] != "intercept"]
             .groupby(["model", "crop", "report", "feature"], sort=False)["coef"]
             .agg(mean="mean", sd="std", lo="min", hi="max", n_positive=lambda c: int((c > 0).sum()), n="count")
             .reset_index())
stability.to_csv(f"{RESULTS}/04_b1_coef_stability.csv", index=False)
display(stability[(stability["model"] == "B1") & (stability["report"] == "NOV")].round(1))

MONTH_NAMES = {"ndvi_6": "June", "ndvi_7": "July", "ndvi_8": "August", "ndvi_9": "September"}
ramp = {"ndvi_6": "#84b9f3", "ndvi_7": "#338ced", "ndvi_8": "#1b64be", "ndvi_9": "#0e3d7e"}   # Jun -> Sep, light -> dark
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
for ax, crop in zip(axes, ["corn", "soy"]):
    b1 = coefs[(coefs["model"] == "B1") & (coefs["crop"] == crop) & (coefs["report"] == "NOV")]
    for feature, color in ramp.items():
        g = b1[b1["feature"] == feature]
        ax.plot(g["test_year"], g["coef"], color=color, linewidth=1.6, marker="o", markersize=4.5,
                label=MONTH_NAMES[feature] + " NDVI")
    ax.axhline(0, color=INK_2, linewidth=0.8)
    style(ax, f"{crop}, B1 at NOV: coefficient per fold", "bu/acre per NDVI unit")
# legend below both panels: inside, it covered the June and September lines
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(f"{FIGURES}/04_b1_coefs.png", dpi=150)
plt.show()
''')

md("""
## 8. The bar for the CNN (Gate 2)

Per crop x report, two columns; the CNN must beat both. County: the model with the lowest county RMSE among
B0, B1, B1T, B2, B2D (the biased v1 models are left out), with its county RMSE and OOS R2. National: the model
with the lowest national RMSE among all models except ORACLE and USDA, with that RMSE.
Saved as `results/04_cnn_bar.csv`.
""")

code('''
bar.to_csv(f"{RESULTS}/04_cnn_bar.csv", index=False)
bar.round(3)
''')

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "crop-yield-alpha", "language": "python", "name": "crop-yield-alpha"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, OUTPUT)
print("wrote", OUTPUT, "with", len(cells), "cells")
