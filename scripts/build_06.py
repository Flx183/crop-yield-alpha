"""Builds notebooks/06_trading.ipynb (Phase 4 Step 3), unexecuted. Run from the repo root:
  .venv/bin/python scripts/build_06.py [output path]
then execute it with the crop-yield-alpha kernel (jupyter nbconvert --execute --inplace).
All logic is in src/signals.py; the notebook calls it, shows the tables and saves results/06_*.csv."""
import sys

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

cells = []
md = lambda s: cells.append(new_markdown_cell(s.strip()))
code = lambda s: cells.append(new_code_cell(s.strip()))

md("""
# 06 Trading test

Phase 4: can our national yield forecast predict the **direction of USDA's next yield revision**, and does
that make money on report day? Logic: `src/signals.py`; event table: `results/06_events.csv`.

**Signal** for report r (SEP, OCT, NOV, JAN), crop c, year Y: d_hat = sign(nat_pred - F_prev), F_prev = USDA's
previous report (JAN uses NOV; NOV 2013 and 2025 use SEP). JAN uses the NOV cutoff's forecast.
**Trade** against the predicted yield move (d_hat = +1, USDA will raise yield -> short): close of the day
before the release -> close on the release day. P&L = -d_hat x return; hit if gross P&L > 0; net = gross - 10 bp.
**Bias correction** (past-only): bc(Y) = mean(nat_pred - January truth) over test years < Y, same model,
crop and report (3+ years, else 0).

| Signal | What it is |
|---|---|
| B2D_bc | **PRIMARY** (pre-registered): XGBoost on rule-3b histograms, bias-corrected |
| ENS_bc | secondary: CNN + B2D average, bias-corrected |
| B1, B0 | benchmarks (linear NDVI; the trend line) |
| B_COND | public-information benchmark: sign of the change in national % Good + Excellent between the last ratings before the previous and this report (SEP-NOV only; no trade when unchanged) |
| ORACLE | actual county anomalies through our national formula: a ceiling, **not tradable** |
| `_raw` | the same without bias correction |

**Pre-registered primary test (one test, everything else is INFO):** B2D_bc, futures returns with the new
roll rule (drop an event only if its release day is a roll day = a contract's last trading day or the next
day), pooled over corn + soy and SEP/OCT/NOV/JAN 2008-2025, one-sided binomial test of the return hit rate vs 50%.

**The revision is only a proxy for the market surprise**: what the trade expected just before a report
(analyst consensus) is not in our data.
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
from src import features, signals

RESULTS = "results"
FIGURES = "results/figures"
os.makedirs(FIGURES, exist_ok=True)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"B2D_bc": "#f2a600", "B_COND": "#7b3fc4", "B0_bc": "#9c9c9c"}   # B2D and B0 as in notebook 05
DASH = {"B0_bc": ":"}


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


def fmt(table, pct=("hit_rate", "h", "rate", "expected_return_hit", "actual_return_hit", "hit_share",
                    "acre_share_dropped"), bp=("mean_gross_bp", "mean_net_bp", "total_net_bp")):
    """For display: rates as %, bp to 1 decimal, p to 3 decimals."""
    table = table.copy()
    for col in table.columns:
        if col in pct:
            table[col] = table[col].map(lambda v: f"{v:.1%}" if pd.notna(v) else "")
        elif col in bp:
            table[col] = table[col].map(lambda v: f"{v:+.1f}" if pd.notna(v) else "")
        elif col == "p" or col.startswith("p_"):
            table[col] = table[col].map(lambda v: f"{v:.3f}" if pd.notna(v) else "")
    return table


inputs = signals.load_inputs()
events = signals.event_rows(inputs)
signals.save_events(events)
features.print_checks(signals.run_tests(events, inputs["dates"]))
print(f"events: {len(events)} ({events['report'].isin(signals.TRADED).sum()} traded + "
      f"{(events['report'] == 'AUG').sum()} AUG INFO); primary sample: {events['primary_sample'].sum()}")
''')

md("""
## 1. PRIMARY TEST

B2D_bc, futures, new roll rule, pooled corn + soy, SEP/OCT/NOV/JAN 2008-2025. The bar is the smallest
hit count with one-sided binomial p < 0.05 for this n.
""")

code('''
primary = signals.primary_test(events)
primary.to_csv(f"{RESULTS}/06_primary.csv", index=False)
p = primary.iloc[0]
print(f"n = {p['n']}, hits = {p['hits']}, hit rate = {p['hit_rate']:.1%}")
print(f"bar = {p['bar']} hits ({p['bar'] / p['n']:.1%}) for one-sided p < 0.05")
print(f"one-sided binomial p = {p['p']:.3f}")
print(f"mean P&L per trade: gross {p['mean_gross_bp']:+.1f} bp, net {p['mean_net_bp']:+.1f} bp (after 10 bp round trip)")
fmt(primary)
''')

md("""
## 2. Year-clustered check of the primary

Trades in the same year share the same season, so they are not independent. One value per year
(mean net P&L, hit share), then a one-sided t-test across years. Also the Phase 3 holdout years 2014-2025 only.
""")

code('''
primary_trades = signals.trades(signals.primary_sample(events), signals.PRIMARY)
tests, per_years = [], []
for label, years in [("2008-2025", None), ("2014-2025", signals.HOLDOUT)]:
    per_year, test = signals.year_clustered(primary_trades, years)
    tests.append({"set": label, **test})
    per_years.append(per_year.assign(set=label))
clustered = pd.DataFrame(tests)
clustered.to_csv(f"{RESULTS}/06_year_clustered_test.csv", index=False)
pd.concat(per_years).to_csv(f"{RESULTS}/06_year_clustered.csv", index=False)
display(fmt(per_years[0]).set_index("year").T)
fmt(clustered).round(3)
''')

code('''
per_year = per_years[0]
fig, ax = plt.subplots(figsize=(10, 3.8))
colors = [COLOR["B2D_bc"] if v > 0 else "#bdbdbd" for v in per_year["mean_net_bp"]]
ax.bar(per_year["year"], per_year["mean_net_bp"], color=colors, width=0.7, edgecolor="white", linewidth=2)
ax.axhline(0, color=INK_2, linewidth=0.8)
for x, v, n in zip(per_year["year"], per_year["mean_net_bp"], per_year["n"]):
    ax.text(x, v + (6 if v >= 0 else -6), f"n {n}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7, color=INK_2)
style(ax, f"Primary (B2D_bc): mean net P&L per trade by year; t-test across years p = {clustered['p_net'].iloc[0]:.2f}",
      "net P&L per trade (bp)")
ax.set_xticks(per_year["year"])
ax.tick_params(axis="x", labelsize=8)
fig.tight_layout()
fig.savefig(f"{FIGURES}/06_year_net_pnl.png", dpi=130)
plt.show()
''')

md("""
## 3. Link 1: does the signal call USDA's revision direction?

Hit rate h of d_hat vs sign(F_r - F_prev), per signal x report, crops pooled, all traded events with a
nonzero yield revision (prices not needed, so no roll filter). B_COND's n is its trade count (it skips
unchanged ratings and JAN).
""")

code('''
link1 = signals.link1_table(events)
link1.to_csv(f"{RESULTS}/06_link1.csv", index=False)
link1["cell"] = [f"{k}/{n} = {h:.0%} (p {p:.3f})" for k, n, h, p in zip(link1["hits"], link1["n"], link1["h"], link1["p"])]
link1.pivot(index="signal", columns="report", values="cell").reindex(signals.LABELS)[["ALL"] + signals.TRADED]
''')

md("""
### 3b. Check the link

If the market moved against USDA's revision 69% of the time (Phase 1) and nothing else mattered, a signal
with revision hit rate h would have a return hit rate of 0.69 h + 0.31 (1 - h) = 0.31 + 0.38 h.
Both on the primary sample.
""")

code('''
check = signals.link_check(events)
check.to_csv(f"{RESULTS}/06_link_check.csv", index=False)
fmt(check)
''')

md("""
## 4. Link 2: return hit rate and P&L

Primary sample (futures, new roll rule). n = trades (B_COND trades only SEP-NOV events with a changed rating).
ORACLE is a ceiling, not tradable. Multiple signals and cells: only section 1 is a test.
""")

code('''
link2 = signals.link2_table(events)
link2.to_csv(f"{RESULTS}/06_link2.csv", index=False)
link2["cell"] = [f"{k}/{n} = {r:.0%}, net {b:+.0f}" if n else "" for k, n, r, b in
                 zip(link2["hits"], link2["n"], link2["hit_rate"], link2["mean_net_bp"])]
print("pooled:")
display(fmt(link2[link2["group"] == "ALL"].drop(columns=["group", "cell"])).set_index("signal"))
print("per report and crop (hits/n = hit rate, mean net bp):")
link2.pivot(index="signal", columns="group", values="cell").reindex(signals.LABELS)[signals.TRADED + signals.CROPS]
''')

md("""
## 5. Satellite vs conditions

Primary-sample events where both B2D_bc and B_COND trade. Where they disagree, who is right, on the
return and on the revision direction?
""")

code('''
versus = signals.satellite_vs_conditions(events)
versus.to_csv(f"{RESULTS}/06_cond_vs_b2d.csv", index=False)
fmt(versus)
''')

md("""
## 6. Robustness

**6a. Prices and roll rules.** ETF returns (CORN from 2010, SOYB from 2011) have no roll jumps. The SEP rows
matter because SEP events trade the expiring September contract, which a real trader would not hold
(new-crop news trades in Dec corn / Nov soy); the ETF holds later contracts.
""")

code('''
robust = signals.robustness_returns(events)
robust.to_csv(f"{RESULTS}/06_robustness_returns.csv", index=False)
fmt(robust.drop(columns=["total_net_bp"]))
''')

md("""
**6b. Production instead of yield (weak spot 2).** SEP/OCT/NOV 2012-2025 (QuickStats has monthly production
forecasts only from 2012; no JAN first release). Link 1 with the production revision, and Phase 1's
"futures move against the revision" rate re-run with each revision, on the primary sample.
""")

code('''
robust_prod = signals.robustness_production(events)
robust_prod.to_csv(f"{RESULTS}/06_robustness_production.csv", index=False)
fmt(robust_prod)
''')

md("""
## 7. Cumulative net P&L

Primary sample in release order, net of 10 bp per trade; no trade adds 0 (B_COND trades about half the events).
""")

code('''
cumulative = signals.cumulative_pnl(events)
cumulative.to_csv(f"{RESULTS}/06_cumulative.csv", index=False)
fig, ax = plt.subplots(figsize=(10, 4.5))
x = pd.to_datetime(cumulative["release_date"])
for label in ["B2D_bc", "B0_bc", "B_COND"]:
    y = cumulative[f"{label}_cum_net_bp"] / 100
    ax.plot(x, y, color=COLOR[label], linestyle=DASH.get(label, "-"), linewidth=2, label=label)
    ax.annotate(f"{label} {y.iloc[-1]:+.1f}%", (x.iloc[-1], y.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=INK)
ax.axhline(0, color=INK_2, linewidth=0.8)
style(ax, "Cumulative net P&L, primary sample (sum of per-trade returns, 10 bp cost)", "cumulative net P&L (%)")
ax.legend(frameon=False, loc="upper left")
ax.set_xlim(x.iloc[0], x.iloc[-1] + pd.Timedelta(days=650))
fig.tight_layout()
fig.savefig(f"{FIGURES}/06_cumulative_pnl.png", dpi=130)
plt.show()
''')

md("""
## 8. Phase 4b: can public USDA news be traded after release?

If the market under-reacts at the noon release, the price should keep drifting the way USDA's revision points.
**signal = -sign(F_r - F_prev)** (USDA cut yield -> buy, raised -> sell, zero revision -> no trade).
**Entry:** release-day close (the number is public). **Primary (pre-registered):** exit at the close 5 trading
days later, futures, pooled corn + soy, SEP/OCT/NOV/JAN 2008-2025, one-sided binomial test of the hit rate vs 50%.
INFO: exits at +1 and +10, ETF version, crops separately. Futures events are dropped if the release day is a
roll day or a roll day falls inside the holding window (release close -> exit close]. The contrast row is the
report-day return (previous close -> release close) of the same events with the same signal: how much of the
move happened at release. Cost 10 bp round trip.
""")

code('''
drift = signals.drift_table(events, inputs)
drift.to_csv(f"{RESULTS}/06b_drift_events.csv", index=False, float_format="%.10g")
print(f"traded events: {len(drift)}; zero revisions (no trade): {(drift['signal'] == 0).sum()}")
for k in signals.DRIFT_HORIZONS:
    dropped = drift["roll_in_window"] | drift[f"roll_in_hold_{k}"]
    print(f"+{k}: futures events dropped by the roll rule (release day or holding window): {dropped.sum()} of {len(drift)}; "
          f"by crop x report: {drift[dropped].groupby(['crop', 'report']).size().to_dict()}")
drift_res = signals.drift_results(drift)
drift_res.to_csv(f"{RESULTS}/06b_drift_results.csv", index=False)
p4b = drift_res.iloc[0]
day0 = drift_res.iloc[1]
print(f"\\nPRIMARY (+5, futures): n = {p4b['n']}, hits = {p4b['hits']} ({p4b['hit_rate']:.1%}), bar {p4b['bar']}, "
      f"one-sided p = {p4b['p']:.3f}; mean gross {p4b['mean_gross_bp']:+.1f} bp, net {p4b['mean_net_bp']:+.1f} bp; "
      f"year-clustered t = {p4b['t_years']:.2f}, p = {p4b['p_years']:.3f}")
print(f"report day, same events: {day0['hits']}/{day0['n']} ({day0['hit_rate']:.1%}), mean gross {day0['mean_gross_bp']:+.1f} bp")
fmt(drift_res)
''')

code('''
path = signals.event_path(drift, inputs)
path.to_csv(f"{RESULTS}/06b_event_path.csv", index=False)
mean_path = path.groupby(["revision", "day"])["cum_ret"].agg(["mean", "sem", "count"]).reset_index()
fig, ax = plt.subplots(figsize=(9, 4.5))
PATH_COLOR = {"USDA cut": "#257de0", "USDA raised": "#d6336c"}
for revision, g in mean_path.groupby("revision"):
    ax.fill_between(g["day"], 100 * (g["mean"] - g["sem"]), 100 * (g["mean"] + g["sem"]), color=PATH_COLOR[revision],
                    alpha=0.12, linewidth=0)
    ax.plot(g["day"], 100 * g["mean"], color=PATH_COLOR[revision], linewidth=2, marker="o", markersize=5,
            label=f"{revision} (n {g['count'].iloc[0]})")
    ax.annotate(f"{revision} {100 * g['mean'].iloc[-1]:+.2f}%", (g["day"].iloc[-1], 100 * g["mean"].iloc[-1]),
                xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
ax.axhline(0, color=INK_2, linewidth=0.8)
ax.axvline(0, color="#bdbdbd", linewidth=0.8, linestyle="--")
ax.text(0.1, ax.get_ylim()[1] * 0.92, "release day", fontsize=8, color=INK_2)
style(ax, "Futures around USDA releases: mean cumulative return from the day -1 close (band = 1 SE)",
      "cumulative return (%)")
ax.set_xlabel("trading days from the release (0 = release-day close)", color=INK_2)
ax.set_xticks(list(signals.PATH_DAYS))
ax.set_xlim(-1.3, 12.5)
ax.legend(frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(f"{FIGURES}/06b_event_path.png", dpi=130)
plt.show()
print("events: no roll day from day -1 to day +10, nonzero revision")
mean_path.pivot(index="day", columns="revision", values="mean").mul(100).round(2)
''')

md("""
## 9. Limitation: master's 10-year series filter

`build_master` keeps only county-crop series with 10+ yield years in 2003-2025, a look-ahead in sample
selection. Not rebuilt (user, STOP 1). Cheap bound: per crop x test year, the acre share of county-years the
filter drops (raw county yields); worst-case national shift = share x 10 bu/acre. A primary event is
**knife-edge** if |nat_pred_bc - F_prev| is below that shift (the rebuild could flip its d_hat).
""")

code('''
shares, edges = signals.knife_edge(events)
shares.to_csv(f"{RESULTS}/06_master_filter_bound.csv", index=False)
edges.to_csv(f"{RESULTS}/06_knife_edge.csv", index=False)
n_edge = int(edges["knife_edge"].sum())
print(f"rows dropped in test years: {int(shares['rows_dropped'].sum())}; acre share per crop x year: "
      f"max {shares['acre_share_dropped'].max():.2%} -> worst shift {shares['max_shift_bu'].max():.3f} bu/acre")
print(f"smallest |nat_pred_bc - F_prev| in the primary sample: {edges['margin_bu'].min():.3f} bu/acre")
print(f"knife-edge events: {n_edge} of {len(edges)} ({n_edge / len(edges):.1%})"
      + (" -> under 5%: the limitation cannot change the verdict" if n_edge / len(edges) < 0.05 else ""))
display(shares.groupby("crop")[["acre_share_dropped", "max_shift_bu"]].agg(["mean", "max"]).round(4))
''')

md("""
## 10. Phase 4 verdict (README table)

First 3 pass -> PASS (a tradable signal, before frictions beyond the cost assumption). Hit rate above 50% but
not significant -> WEAK. Hit rate <= 50% -> FAIL.
""")

code('''
verdict_table, verdict = signals.verdict_table(primary, clustered.iloc[0], robust, link2)
verdict_table.to_csv(f"{RESULTS}/06_verdict.csv", index=False)
print("Verdict:", verdict)
verdict_table
''')

nb = new_notebook(cells=cells)
nb.metadata = {"kernelspec": {"display_name": "crop-yield-alpha", "language": "python", "name": "crop-yield-alpha"},
               "language_info": {"name": "python", "version": "3.12.1"}}
OUTPUT = sys.argv[1] if len(sys.argv) > 1 else "notebooks/06_trading.ipynb"
nbformat.write(nb, OUTPUT)
print("wrote", OUTPUT, "with", len(cells), "cells")
