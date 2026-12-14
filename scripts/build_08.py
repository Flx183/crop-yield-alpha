"""Builds notebooks/08_summary.ipynb (final write-up), unexecuted. Run from the repo root:
  .venv/bin/python scripts/build_08.py [output path]
then execute it with the crop-yield-alpha kernel (jupyter nbconvert --execute --inplace).
It loads saved results only (no training): tables come from src/summary.py, figures from results/*.csv.
Writes results/08_*.csv and results/figures/08_*.png."""
import sys

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

cells = []
md = lambda s: cells.append(new_markdown_cell(s.strip()))
code = lambda s: cells.append(new_code_cell(s.strip()))

md("""
# 08 Summary: every pre-registered test on one page

Loads saved results only (no training, no new tests). **v1** = the headline: every pre-registered test was
run and reviewed on it. **v2** = robustness check (master without the 10-year series filter, `results/v2/`).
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
from src import summary

RESULTS, FIGURES = "results", "results/figures"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
# Same model colours as notebooks 04-06
COLOR = {"B0": "#9c9c9c", "B1": "#257de0", "B1T": "#f47230", "B2D": "#f2a600", "CNN": "#7b3fc4",
         "ENS": "#d6336c", "USDA": "#008a17"}
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 80)


def style(ax, title, xlabel, ylabel):
    """Recessive axes, as in notebooks 04-07."""
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=INK_2)
''')

md("## 1. Headline table (`results/08_headline.csv`)")
code('''
headline = summary.headline()
headline.to_csv(f"{RESULTS}/08_headline.csv", index=False)
headline
''')

md("""
### Power of the Phase 4 primary (`results/08_power.csv`)

Exact one-sided binomial at n = 133. WEAK means no edge confirmed, and a small one not ruled out.
""")
code('''
power = summary.power_table()
power.to_csv(f"{RESULTS}/08_power.csv", index=False)
power
''')

md("""
## 2. County OOS R2 by report month (v1, all test years 2008-2025)

OOS R2 = 1 - SSE / SSE of B0 (the past-only trend line), so B0 is 0 by construction.
""")
code('''
scores = pd.read_csv(f"{RESULTS}/05_county_scoreboard.csv")
scores = scores[scores["years_set"] == "all 2008-2025"]
reports = ["AUG", "SEP", "OCT", "NOV"]
x = np.arange(len(reports))
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
for ax, crop in zip(axes, ["corn", "soy"]):
    for model in ["B0", "B1", "B1T", "B2D", "CNN", "ENS"]:
        g = scores[(scores["model"] == model) & (scores["crop"] == crop)].set_index("report").loc[reports]
        ax.plot(x, g["oos_r2"], color=COLOR[model], linewidth=2.4 if model == "ENS" else 1.6,
                marker="o", markersize=4.5, label=model)
    ax.set_xticks(x, reports)
    style(ax, f"{crop}: county OOS R2 by report", "report month", "OOS R2 (vs trend line)")
axes[0].legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
fig.tight_layout()
fig.savefig(f"{FIGURES}/08_oos_r2_by_report.png", dpi=150)
plt.show()
scores[scores["report"].isin(reports)].pivot_table(index=["crop", "model"], columns="report",
                                                    values="oos_r2", sort=False)[reports].round(3)
''')

md("""
## 3. National corn yield by year (v1, August forecasts)

Every line uses the same information date (the August report). Truth = January Annual Summary as first released.
""")
code('''
nat = pd.read_csv(f"{RESULTS}/05_national_forecasts.csv")
aug = nat[(nat["crop"] == "corn") & (nat["report"] == "AUG")]
truth = aug.drop_duplicates("test_year")
fig, ax = plt.subplots(figsize=(12, 4.6))
ax.plot(truth["test_year"], truth["truth"], color=INK, linewidth=2.4, marker="o", markersize=5,
        label="truth (January)")
for model, label in [("USDA", "USDA August"), ("B2D", "B2D, August"), ("ENS", "ENS, August")]:
    g = aug[aug["model"] == model]
    ax.plot(g["test_year"], g["nat_pred"], color=COLOR[model], linewidth=1.6, marker="o", markersize=4,
            label=label)
ax.set_xticks(range(2008, 2026, 2))
style(ax, "US corn yield: August forecasts vs January truth", "year", "bu/acre")
ax.legend(frameon=False, fontsize=9, loc="lower right")
fig.tight_layout()
fig.savefig(f"{FIGURES}/08_national_corn.png", dpi=150)
plt.show()
rmse = aug.groupby("model")["error"].apply(lambda e: np.sqrt((e ** 2).mean()))
rmse[["USDA", "B2D", "ENS"]].round(2).rename("national RMSE, corn AUG (bu/acre)")
''')

md("""
## 4. Every trading test as one hit rate (`results/08_trading_tests.csv`)

Dot = hit rate; bars are two-sided 95% Wilson intervals; the tests themselves were one-sided. Dashed line = 50%
(chance). Idea 2 tests a regression slope, not a hit rate, so it has no dot (b = +0.087, p 0.084: not passed).
""")
code('''
tests = summary.trading_tests()
tests.to_csv(f"{RESULTS}/08_trading_tests.csv", index=False)
fig, ax = plt.subplots(figsize=(11, 4.4))
y = np.arange(len(tests))[::-1]
robust = tests["test"].str.contains("robustness")
ax.errorbar(tests["hit_rate"], y, xerr=[tests["hit_rate"] - tests["ci_low"], tests["ci_high"] - tests["hit_rate"]],
            fmt="none", ecolor=INK_2, elinewidth=1.4, capsize=3)
ax.scatter(tests["hit_rate"][~robust], y[~robust], color=INK, s=40, zorder=3, label="pre-registered primary")
ax.scatter(tests["hit_rate"][robust], y[robust], facecolor="white", edgecolor=INK, s=40, zorder=3,
           label="robustness (v2)")
ax.axvline(0.5, color="#d6336c", linestyle="--", linewidth=1.2)
for yi, (k, n) in zip(y, zip(tests["hits"], tests["n"])):
    ax.text(0.78, yi, f"{k}/{n}", va="center", color=INK_2, fontsize=9)
# Idea 3 sits below 50%: the release-day move kept going (continuation), which was not the tested idea
idea3 = tests.index[tests["test"].str.startswith("Idea 3")][0]
ax.annotate("move continued; gone after 2008", (tests.loc[idea3, "hit_rate"], y[idea3]),
            xytext=(0, 9), textcoords="offset points", ha="center", va="bottom", fontsize=9, color=INK_2)
ax.set_yticks(y, tests["label"])
ax.set_xlim(0.2, 0.82)
style(ax, "No trading test beats chance (two-sided 95% Wilson intervals; tests were one-sided)", "hit rate", "")
ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
fig.tight_layout()
fig.savefig(f"{FIGURES}/08_trading_tests.png", dpi=150)
plt.show()
tests.round(3)
''')

nb = new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "crop-yield-alpha", "display_name": "crop-yield-alpha", "language": "python"}
out = sys.argv[1] if len(sys.argv) > 1 else "notebooks/08_summary.ipynb"
nbformat.write(nb, out)
print("wrote", out)
