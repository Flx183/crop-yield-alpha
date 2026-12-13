"""Builds notebooks/07_ideas.ipynb (Ideas 2 and 3), unexecuted. Run from the repo root:
  .venv/bin/python scripts/build_07.py [output path]
then execute it with the crop-yield-alpha kernel (jupyter nbconvert --execute --inplace).
All logic is in src/ideas/idea2.py and src/ideas/idea3.py; the notebook calls them, shows the tables,
saves results/07_*.csv and draws results/figures/07_*.png. Data: python -m src.ideas.load_data first."""
import sys

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

cells = []
md = lambda s: cells.append(new_markdown_cell(s.strip()))
code = lambda s: cells.append(new_code_cell(s.strip()))

md("""
# 07 Ideas 2 and 3: two quick tests on existing data

Each test has **one pre-registered primary**; everything else is INFO.

**Idea 2: does our model know WHEN a big surprise is coming?** (size, not direction). Phase 4 events
(US corn + soy, SEP/OCT/NOV/JAN 2008-2025, roll rule, n = 133). S_model = |nat_pred_bc - F_prev| / F_prev
(B2D_bc), RV20 = SD of the 20 daily futures returns before entry (roll days skipped).
**Primary:** OLS |report-day return| = a + b S_model + c RV20 + report dummies, SEs clustered by crop
year, one-sided test b > 0.

**Idea 3: fade the release-day move, on years we have never looked at.** NASS *Price Reactions After USDA
Crop Reports* (March 2026 issue), crop years 1985-2007, Crop Production AUG-NOV + January Annual Summary.
These are **AMS cash prices from producers to first buyers** (corn: Southern Iowa #2 yellow closing cash;
soybeans: average paid by Southern Iowa processors), **not futures**. fade = -sign(first close after the
release / prior close - 1); P&L = fade x (week-after close / first close after - 1); cost 10 bp.
**Primary:** fade hit rate, pooled, one-sided binomial vs 50%.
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
from src.ideas import idea2, idea3

FIGURES = "results/figures"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
CROP_STYLE = {"corn": ("#257de0", "o"), "soy": ("#d6336c", "^")}   # validated pair, plus marker shape
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.float_format", lambda x: f"{x:.3f}")


def style(ax, title, xlabel, ylabel):
    """Recessive axes, as in notebook 06."""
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

md("## Idea 2: surprise size")
code('''
t2 = idea2.run()
t2["07_idea2_tests"]
''')
code('''
t2["07_idea2_verdict"]
''')
code('''
reg = t2["07_idea2_regressions"]
reg[reg.term.isin(["S_B2D", "S_ENS", "rv20", "S_cond", "last_rev_abs"])][["model", "target", "term", "b", "se", "t", "p_one_sided", "n", "r2"]]
''')
code('''
t2["07_idea2_terciles"]
''')
code('''
t2["07_idea2_spearman"]
''')
code('''
events = t2["07_idea2_events"]
terc = t2["07_idea2_terciles"].query("model == 'B2D_bc'")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
ax = axes[0]
for crop, (color, marker) in CROP_STYLE.items():
    part = events[events.crop == crop]
    ax.scatter(part.S_B2D, part.abs_ret, s=34, color=color, marker=marker, edgecolor="white", linewidth=0.8,
               alpha=0.85, label=f"{crop} (n = {len(part)})")
ax.legend(frameon=False, fontsize=9, labelcolor=INK_2)
style(ax, "Model gap vs report-day move, 133 events", "S_model = |B2D_bc forecast - USDA previous| (% of previous)",
      "|report-day futures return| (%)")
ax = axes[1]
x = np.arange(len(terc))
ax.errorbar(x, terc.mean_abs_ret_pct, yerr=terc.se_abs_ret, fmt="o", color="#f2a600", markersize=9,
            capsize=4, linewidth=2)
for xi, (m, n) in enumerate(zip(terc.mean_abs_ret_pct, terc.n)):
    ax.annotate(f"{m:.2f}% (n {n})", (xi, m), xytext=(12, 0), textcoords="offset points", va="center", color=INK_2, fontsize=9)
ax.set_xticks(x, [f"{t}\\n{r}%" for t, r in zip(terc.tercile, terc.S_range_pct)])
ax.set_xlim(-0.5, 2.8)
ax.set_ylim(0, None)
style(ax, "Mean |report-day return| by S_model tercile (bars = 1 SE)", "S_model tercile", "mean |return| (%)")
fig.tight_layout()
fig.savefig(f"{FIGURES}/07_idea2_terciles.png", dpi=130)
''')

md("## Idea 3: fade the release-day move")
code('''
t3 = idea3.run()
t3["07_idea3_tests"]
''')
code('''
t3["07_idea3_sample"]
''')
code('''
t3["07_idea3_verdict"]
''')
code('''
t3["07_idea3_results"]
''')
md("""
**Data check:** on 2000-2007 events where both have a day move, the NASS cash day move has the same sign as
the futures release-day move in this share of events:
""")
code('''
t3["07_idea3_agreement"]
''')
md("""
**Phase 4b reconciliation (in-sample).** Phase 4b's give-back used USDA's revision as the signal. The
price-only fade on Phase 4b's own clean +5 events:
""")
code('''
t3["07_idea3_phase4b"]
''')
code('''
nass = t3["07_idea3_nass_trades"]
fresh = nass[nass.year.between(1985, 2007)]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
ax = axes[0]
for crop, (color, marker) in CROP_STYLE.items():
    part = fresh[(fresh.crop == crop) & fresh.day_move_pct.notna()]
    ax.scatter(part.day_move_pct, part.after_move_pct, s=30, color=color, marker=marker, edgecolor="white",
               linewidth=0.8, alpha=0.85, label=f"{crop} (n = {len(part)} with price levels)")
ax.axhline(0, color="#bdbdbd", linewidth=0.8)
ax.axvline(0, color="#bdbdbd", linewidth=0.8)
ax.legend(frameon=False, fontsize=9, labelcolor=INK_2)
style(ax, "NASS cash 1985-2007: fade wins in the upper-left and lower-right", "release move: first close after / prior close - 1 (%)",
      "after move: week-after / first close after - 1 (%)")
ax = axes[1]
per_year = nass.dropna(subset=["net_bp"]).groupby("year").net_bp.mean()
colors = ["#f2a600" if y <= 2007 else "#bdbdbd" for y in per_year.index]
ax.bar(per_year.index, per_year.values, color=colors, width=0.8)
ax.axhline(0, color="#919191", linewidth=0.8)
ax.axvline(2007.5, color="#919191", linewidth=0.8, linestyle="--")
ax.annotate("fresh 1985-2007 (primary)", (1988, per_year.max() * 0.9), color=INK_2, fontsize=9)
ax.annotate("in-sample 2008-2025 (INFO)", (2009, per_year.max() * 0.9), color=INK_2, fontsize=9)
style(ax, "Fade: mean net P&L per year, NASS cash (10 bp cost)", "crop year", "mean net P&L (bp)")
fig.tight_layout()
fig.savefig(f"{FIGURES}/07_idea3_fade.png", dpi=130)
''')

path = sys.argv[1] if len(sys.argv) > 1 else "notebooks/07_ideas.ipynb"
nb = new_notebook(cells=cells, metadata={"kernelspec": {"name": "crop-yield-alpha", "display_name": "crop-yield-alpha",
                                                         "language": "python"}})
nbformat.write(nb, path)
print(f"wrote {path} ({len(cells)} cells)")
