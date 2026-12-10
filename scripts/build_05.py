"""Builds notebooks/05_cnn.ipynb (Phase 3 Step 4), unexecuted. Run from the repo root:
  .venv/bin/python scripts/build_05.py [output path]
then execute it with the crop-yield-alpha kernel (jupyter nbconvert --execute --inplace)."""
import sys

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

cells = []
md = lambda s: cells.append(new_markdown_cell(s.strip()))
code = lambda s: cells.append(new_code_cell(s.strip()))

md("""
# 05 CNN and Gate 2

Phase 3, Step 4: the out-of-sample scoreboard of the histogram CNN against the baselines, and Gate 2.
This notebook **loads** `results/predictions/*.csv` and **scores** them with `src/evaluate.py`; no model is
trained here (training is `src/cnn.py`). Section 4 loads the saved corn SEP weights and only runs them forward.

| Model | What it is |
|---|---|
| CNN | histogram CNN (10 bands x K steps x 32 bins, steps from June 1, rule 3b on every cell), E = 14 epochs, mean of 5 seeds |
| ENS | plain average of CNN and B2D per county row (no fitted weights) |
| CNN_L | INFO: CNN - m(CNN) + m(B1) per crop x report x year (m = acre-weighted mean prediction): the CNN's county ranking with B1's year level |
| B2D | XGBoost on rule-3b histograms from June 1 (the county bar) |
| B1, B1T, B0 | Phase 2 baselines |

Test years 2008-2025 (expanding window). **Dev** folds 2008-2013 were used to pick E and the seed count;
**holdout** folds 2014-2025 were run once with the frozen design. Gate 2 is judged on CNN only, over all 18
years and over the holdout alone. JAN = copies of NOV, so tables show AUG to NOV.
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
FIT_REPORTS = ["AUG", "SEP", "OCT", "NOV"]   # JAN = NOV copies
MODELS = ["CNN", "ENS", "CNN_L", "B2D", "B1", "B1T", "B0"]
HOLDOUT = list(range(2014, 2026))
DEV = list(range(2008, 2014))
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"CNN": "#7b3fc4", "CNN_L": "#7b3fc4", "ENS": "#d6336c", "B1": "#257de0", "B1T": "#f47230",
         "B2D": "#f2a600", "USDA": "#ee7fac", "ORACLE": "#008a17", "B0": "#9c9c9c"}
DASH = {"CNN_L": "--", "B0": ":"}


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


def line(ax, x, y, model, label=None):
    """One model's line with markers at the points."""
    ax.plot(x, y, color=COLOR[model], linestyle=DASH.get(model, "-"), linewidth=1.6, marker="o",
            markersize=4.5, label=label or model)


def wide(table, value, models, drop_jan=True):
    """crop x report rows, one column per model, reports in release order."""
    table = table[table["model"].isin(models)]
    out = table.pivot_table(index=["crop", "report"], columns="model", values=value, aggfunc="first", sort=False)
    out = out[[m for m in models if m in out.columns]]
    return out.drop(index="JAN", level="report") if drop_jan else out


everything = evaluate.load_predictions()
evaluate.check_same_rows(everything)   # rule 4: every model on the same rows, raises if not
preds = everything[everything["model"].isin(MODELS)].reset_index(drop=True)
print("models in results/predictions:", sorted(everything["model"].unique()))
print("rows per model:", preds.groupby("model").size().iloc[0], "| test years:",
      preds["test_year"].min(), "-", preds["test_year"].max())
''')

md("""
## 1. County scoreboard

Per crop x report, pooled over the years in the set: county RMSE (bu/acre), OOS R2 (1 - SSE / SSE_B0),
median within-year r, and years in which the model has a lower county RMSE than B2D (one-sided binomial p).
Two versions: all 18 years, and the 2014-2025 holdout (baselines scored on the same years).
""")

code('''
def scoreboard(subset, label):
    """County scores of MODELS on a subset of years, with years beating B2D."""
    scores = evaluate.county_scores(subset)
    by_year = evaluate.county_year_scores(subset)
    heads = pd.concat([evaluate.years_better(by_year, m, "B2D") for m in MODELS if m != "B2D"])
    heads = heads.rename(columns={"model": "model", "wins": "beats_b2d_k", "n": "beats_b2d_n", "p": "beats_b2d_p"})
    scores = scores.merge(heads[["model", "crop", "report", "beats_b2d_k", "beats_b2d_n", "beats_b2d_p"]],
                          on=["model", "crop", "report"], how="left")
    scores["years_set"] = label
    return evaluate.sort_reports(scores)


score_all = scoreboard(preds, "all 2008-2025")
score_hold = scoreboard(preds[preds["test_year"].isin(HOLDOUT)], "holdout 2014-2025")
score_dev = scoreboard(preds[preds["test_year"].isin(DEV)], "dev 2008-2013")
pd.concat([score_all, score_hold, score_dev]).to_csv(f"{RESULTS}/05_county_scoreboard.csv", index=False)

for scores in [score_all, score_hold]:
    label = scores["years_set"].iloc[0]
    print(f"=== {label} ===")
    print("County RMSE (bu/acre):")
    display(wide(scores, "rmse", MODELS).round(2))
    print("County OOS R2:")
    display(wide(scores, "oos_r2", MODELS).round(3))
    print("Median within-year r:")
    display(wide(scores, "within_year_r", [m for m in MODELS if m != "B0"]).round(3))
    scores["beats_b2d"] = [f"{int(k)}/{int(n)} (p={p:.3f})" if k == k else "" for k, n, p in
                           zip(scores["beats_b2d_k"], scores["beats_b2d_n"], scores["beats_b2d_p"])]
    print("Years with a lower county RMSE than B2D:")
    display(wide(scores, "beats_b2d", [m for m in MODELS if m not in ("B2D",)]))
''')

md("""
### 1b. Gate 2 cells: CNN county RMSE below B2D

The 8 cells are corn and soy x AUG, SEP, OCT, NOV. Pass: >= 6 of 8 on all years (including corn SEP and
OCT) and >= 6 of 8 on the holdout. Fail: <= 2 of 8.
""")

code('''
cells = []
for scores in [score_all, score_hold, score_dev]:
    s = scores.set_index(["model", "crop", "report"])
    for crop in ["corn", "soy"]:
        for report in FIT_REPORTS:
            cnn, b2d = s.loc[("CNN", crop, report)], s.loc[("B2D", crop, report)]
            cells.append({"years_set": scores["years_set"].iloc[0], "crop": crop, "report": report,
                          "cnn_rmse": cnn["rmse"], "b2d_rmse": b2d["rmse"], "cnn_oos_r2": cnn["oos_r2"],
                          "b2d_oos_r2": b2d["oos_r2"], "cnn_below_b2d": cnn["rmse"] < b2d["rmse"],
                          "years_cnn_beats_b2d": f"{int(cnn['beats_b2d_k'])}/{int(cnn['beats_b2d_n'])}",
                          "binom_p": cnn["beats_b2d_p"]})
cells = pd.DataFrame(cells)
cells.to_csv(f"{RESULTS}/05_gate2_cells.csv", index=False)
display(cells.round(3))
gate_counts = cells.groupby("years_set", sort=False)["cnn_below_b2d"].sum()
print("CNN county RMSE below B2D, cells of 8:", gate_counts.to_dict())
''')

md("""
### 1c. Bias and drift

Mean county error (pred - actual, bu/acre) and the slope of each year's mean error against the test year
(bu/acre per year), with and without 2012 (the drought sits early in the window and tilts every slope).
""")

code('''
bias = evaluate.bias_table(preds)
bias.to_csv(f"{RESULTS}/05_bias.csv", index=False)
for value in ["mean_error", "error_slope_per_year", "error_slope_no2012"]:
    print(value + ":")
    display(wide(bias, value, MODELS).round(2))
''')

md("""
### 1d. ENS, the Phase 4 secondary model: same tests as the CNN

ENS (plain average of CNN and B2D, defined before the holdout run) goes to Phase 4 as a secondary model, so it
gets the CNN's tests: years beating B2D per cell with binomial p (all years and holdout), and the correlation
between CNN and B2D county errors (pooled per cell). An average of two forecasts beats both when their errors
are similar in size and not too correlated.
""")

code('''
ens_rows = []
for scores in [score_all, score_hold]:
    s = scores.set_index(["model", "crop", "report"])
    for crop in ["corn", "soy"]:
        for report in FIT_REPORTS:
            e, b = s.loc[("ENS", crop, report)], s.loc[("B2D", crop, report)]
            ens_rows.append({"years_set": scores["years_set"].iloc[0], "crop": crop, "report": report,
                             "ens_rmse": e["rmse"], "b2d_rmse": b["rmse"], "ens_below_b2d": e["rmse"] < b["rmse"],
                             "ens_beats_b2d_years": f"{int(e['beats_b2d_k'])}/{int(e['beats_b2d_n'])}",
                             "binom_p": e["beats_b2d_p"]})
ens_table = pd.DataFrame(ens_rows)

errors = preds[preds["model"].isin(["CNN", "B2D"])].assign(err=lambda d: d["pred_anomaly"] - d["actual_anomaly"])
errors = errors.pivot_table(index=evaluate.ROW_KEY, columns="model", values="err").reset_index()
corr_rows = []
for label, years in [("all 2008-2025", range(2008, 2026)), ("holdout 2014-2025", HOLDOUT)]:
    for (crop, report), g in errors[errors["test_year"].isin(years)].groupby(["crop", "report"]):
        if report == "JAN":
            continue
        corr_rows.append({"years_set": label, "crop": crop, "report": report,
                          "error_corr_cnn_b2d": np.corrcoef(g["CNN"], g["B2D"])[0, 1],
                          "error_sd_cnn": g["CNN"].std(), "error_sd_b2d": g["B2D"].std()})
corr = pd.DataFrame(corr_rows)
ens_table = evaluate.sort_reports(ens_table.merge(corr, on=["years_set", "crop", "report"]))
ens_table.to_csv(f"{RESULTS}/05_ens_tests.csv", index=False)
display(ens_table.round(3))
''')

md("""
## 2. National forecasts

Shaded years in the figure = holdout. Note: CNN_L's national forecast equals B1's exactly (same acre-weighted
level by construction). Acre-weighted belt anomaly applied to the national trend, scored against the January Annual Summary as first
released (`evaluate.national_forecasts`). The bar's national column is the best Phase 2 model per cell
(`results/04_cnn_bar.csv`). ORACLE (actual county anomalies through the same formula) is the aggregation floor.
""")

code('''
nat_annual, usda = evaluate.load_national_inputs()
nat = evaluate.national_forecasts(preds, nat_annual, usda)
nat.to_csv(f"{RESULTS}/05_national_forecasts.csv", index=False)
bar = pd.read_csv(f"{RESULTS}/04_cnn_bar.csv").set_index(["crop", "report"])
nat_tables = []
for label, years in [("all 2008-2025", range(2008, 2026)), ("holdout 2014-2025", HOLDOUT)]:
    ns = evaluate.national_scores(nat[nat["test_year"].isin(years)])
    ns["years_set"] = label
    nat_tables.append(ns)
    table = wide(ns, "rmse", MODELS + ["ORACLE", "USDA"]).round(2)
    if label.startswith("all"):
        table["bar_model"] = bar["national_model"]
        table["bar_rmse"] = bar["national_rmse"].round(2)
        table["CNN_below_bar"] = table["CNN"] < table["bar_rmse"]
        table["ENS_below_bar"] = table["ENS"] < table["bar_rmse"]
        nat_all = table
    print(f"=== national RMSE (bu/acre), {label} ===")
    display(table)
lost = nat_all[~nat_all["ENS_below_bar"]].drop(index="JAN", level="report", errors="ignore")
print("National cells where ENS does not beat the bar (bu/acre):")
display(lost[["ENS", "bar_model", "bar_rmse", "USDA"]])
nat_scores = pd.concat(nat_tables)
nat_scores.to_csv(f"{RESULTS}/05_national_scoreboard.csv", index=False)
ns = nat_tables[0]
ns["beats_usda"] = [f"{int(k)}/{n}" if k == k else "n/a" for k, n in zip(ns["beats_usda_k"], ns["beats_usda_n"])]
print("Years closer than USDA (all years):")
display(wide(ns, "beats_usda", ["CNN", "ENS", "CNN_L", "B2D", "B1"]))
''')

code('''
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
for ax, crop in zip(axes, ["corn", "soy"]):
    for model in ["USDA", "B1", "B2D", "CNN", "CNN_L"]:
        g = nat[(nat["model"] == model) & (nat["crop"] == crop) & (nat["report"] == "SEP")]
        line(ax, g["test_year"], g["error"], model)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.axvspan(2013.5, 2025.5, color="#f4f4f4", zorder=0)
    style(ax, f"{crop}, SEP: national forecast error", "bu/acre")
    ax.set_xticks(range(2008, 2026, 2))
axes[0].legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(f"{FIGURES}/05_national_error_sep.png", dpi=150)
plt.show()
''')

md("""
## 3. Per-year county RMSE, CNN vs B2D (2025 shown separately)

In the figure the shaded years are the holdout; 2025 is right of the dotted line.

2025's NIR is off its usual relation with yield (possible Terra sun-angle effect), so 2025 is reported on its
own: the CNN's 2025 RMSE against its typical year (median of 2008-2024).
""")

code('''
by_year = evaluate.county_year_scores(preds)
yearly = by_year[by_year["model"].isin(["CNN", "B2D", "ENS", "CNN_L", "B1", "B0"])]
yearly.to_csv(f"{RESULTS}/05_county_by_year.csv", index=False)
for crop in ["corn", "soy"]:
    print(f"{crop}: county RMSE per year (bu/acre), CNN vs B2D")
    t = yearly[(yearly["crop"] == crop) & yearly["model"].isin(["CNN", "B2D"])
               & yearly["report"].isin(FIT_REPORTS)]
    display(t.pivot_table(index="test_year", columns=["report", "model"], values="rmse", sort=False).round(2))

rows = []
for (crop, report), g in by_year[by_year["model"] == "CNN"].groupby(["crop", "report"]):
    if report == "JAN":
        continue
    g = g.set_index("test_year")["rmse"]
    if 2025 not in g.index:   # no October report in 2025 (shutdown)
        continue
    b2d = by_year[(by_year["model"] == "B2D") & (by_year["crop"] == crop) & (by_year["report"] == report)]
    b2d = b2d.set_index("test_year")["rmse"]
    rows.append({"crop": crop, "report": report, "cnn_2025": g[2025], "cnn_median_2008_2024": g.drop(2025).median(),
                 "cnn_2025_rank_of_18": int(g.rank(ascending=False)[2025]), "b2d_2025": b2d[2025],
                 "b2d_median_2008_2024": b2d.drop(2025).median()})
y2025 = evaluate.sort_reports(pd.DataFrame(rows))
y2025["cnn_2025_vs_typical"] = y2025["cnn_2025"] / y2025["cnn_median_2008_2024"]
y2025.to_csv(f"{RESULTS}/05_2025.csv", index=False)
print("2025 (rank 1 = the worst year of 18):")
display(y2025.round(2))
''')

code('''
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
for ax, crop in zip(axes, ["corn", "soy"]):
    for model in ["B0", "B2D", "CNN"]:
        g = yearly[(yearly["model"] == model) & (yearly["crop"] == crop) & (yearly["report"] == "SEP")]
        line(ax, g["test_year"], g["rmse"], model)
    ax.axvspan(2013.5, 2025.5, color="#f4f4f4", zorder=0)
    ax.axvline(2024.5, color=INK_2, linewidth=0.8, linestyle=":")
    style(ax, f"{crop}, SEP: county RMSE by year", "bu/acre")
    ax.set_xticks(range(2008, 2026, 2))
axes[0].legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(f"{FIGURES}/05_rmse_by_year.png", dpi=150)
plt.show()
''')

md("""
### 3b. Seed agreement on the year level (label-free)

Per fold, the SD across the 5 seeds of the acre-weighted mean prediction (bu/acre), from
`src/cnn.py finish`. Median per crop x report, dev folds vs holdout folds. Expected beforehand: smaller in the
holdout (more training years, 2012 already seen).
""")

code('''
seed_sd = pd.read_csv(f"{RESULTS}/05_seed_level_sd.csv")
table = seed_sd.groupby(["crop", "report", "set"])["level_sd"].median().unstack("set").reset_index()
display(evaluate.sort_reports(table)[["crop", "report", "dev", "holdout"]].round(2))
''')

md("""
## 4. What the CNN uses (corn SEP, saved weights)

For each of the 18 folds, the saved weights of the 5 seeds are run on the fold's test tensors (rebuilt with
`cnn.build_tensors`, no training) with one band, or one calendar month of steps, set to 0. After rule 3b and
scaling, 0 means "on trend for this county", so this asks how much OOS R2 is lost if that input looks normal.
Reported: drop in pooled OOS R2 (corn SEP, 2008-2025). At SEP the last usable step starts in late August,
so there are no September steps. Expected: NDVI / NIR and July-August matter most.
""")

code('''
import torch
from src import cnn, features

data = cnn.load_data()
base_r2_rows, band_rows, month_rows, check_rows = [], [], [], []
actual, base_pred = [], []
variants = {f"band {features.SHORT_BANDS[b]}": ("band", b) for b in range(cnn.N_BANDS)}
variants.update({f"month {m}": ("month", m) for m in [6, 7, 8]})   # SEP has no September steps
var_pred = {name: [] for name in variants}
cnn_csv = preds[(preds["model"] == "CNN") & (preds["crop"] == "corn") & (preds["report"] == "SEP")]
cnn_csv = cnn_csv.set_index(["test_year", "fips"])["pred_anomaly"]
for year in range(2008, 2026):
    _, _, x_te, test, sc = cnn.build_tensors(data, "corn", "SEP", year)
    months = np.array([features.step_start(year, s).month for s in sc["steps"]])
    models = []
    for seed in cnn.SEEDS:
        model = cnn.make_model(len(sc["steps"])).to(cnn.DEVICE)
        model.load_state_dict(torch.load(cnn.weights_file(year, seed)))
        models.append(model)
    run = lambda x: np.mean([cnn.predict(m, x) for m in models], axis=0) * sc["y_std"]
    base = run(x_te)
    check_rows.append(float(np.abs(base - cnn_csv.loc[year].loc[test["fips"]].to_numpy()).max()))
    actual.append(test["anomaly"].to_numpy())
    base_pred.append(base)
    for name, (kind, which) in variants.items():
        x = x_te.copy()
        if kind == "band":
            x[:, which] = 0.0
        else:
            x[:, :, months == which] = 0.0
        var_pred[name].append(run(x) if kind == "band" or (months == which).any() else base)
actual, base_pred = np.concatenate(actual), np.concatenate(base_pred)
print(f"saved weights reproduce CNN.csv corn SEP: max |diff| {max(check_rows):.2e} bu/acre over 18 folds")
base_r2 = evaluate.oos_r2(actual, base_pred)
ablation = pd.DataFrame([{"input_set_to_0": name, "kind": kind,
                          "oos_r2": evaluate.oos_r2(actual, np.concatenate(var_pred[name])),
                          "drop_in_oos_r2": base_r2 - evaluate.oos_r2(actual, np.concatenate(var_pred[name]))}
                         for name, (kind, _) in variants.items()])
ablation.to_csv(f"{RESULTS}/05_ablation_corn_sep.csv", index=False)
print(f"corn SEP pooled OOS R2 with every input: {base_r2:.3f}")
display(ablation.round(3))
''')

code('''
fig, axes = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw={"width_ratios": [10, 3]})
for ax, kind, title in [(axes[0], "band", "one band set to 0"), (axes[1], "month", "one month set to 0")]:
    t = ablation[ablation["kind"] == kind]
    names = [n.split(" ", 1)[1] for n in t["input_set_to_0"]]
    names = [{"6": "Jun", "7": "Jul", "8": "Aug"}.get(n, n) for n in names]
    ax.bar(names, t["drop_in_oos_r2"], color=COLOR["CNN"], width=0.6)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    style(ax, title, "OOS R2 lost (corn SEP)")
fig.tight_layout()
fig.savefig(f"{FIGURES}/05_ablation_corn_sep.png", dpi=150)
plt.show()
''')

md("""
## 5. Direction preview (INFO; the trading test is Phase 4)

Sign of (national forecast - USDA's previous report) vs the sign of USDA's next revision, k of n with binomial p.
""")

code('''
events = evaluate.direction_events(nat, usda)
preview = evaluate.direction_preview(events)
preview = preview[preview["model"].isin(["CNN", "ENS", "CNN_L", "B2D", "B1", "ORACLE"])]
preview.to_csv(f"{RESULTS}/05_direction_preview.csv", index=False)
preview["hits_text"] = [f"{k}/{n} (p={p:.3f})" for k, n, p in zip(preview["hits"], preview["n"], preview["p"])]
display(wide(preview, "hits_text", ["CNN", "ENS", "CNN_L", "B2D", "B1", "ORACLE"], drop_jan=False))
''')

md("""
## 6. Gate 2 summary

The leakage row comes from `python -m src.cnn test` (Step 1), not from this notebook. The verdict rule did
not say which cell-count row counts, so the stricter one decides (decided 2026-12-10, after STOP 2): the
2014-2025 holdout was the untouched test. Phase 4: B2D is the primary model, ENS a secondary model,
B0 and B1 benchmarks; no best-per-cell picking.
""")

code('''
cs = score_all.set_index(["model", "crop", "report"])
n_all, n_hold = int(gate_counts["all 2008-2025"]), int(gate_counts["holdout 2014-2025"])
corn_sep_oct = all(cells[(cells["years_set"] == "all 2008-2025") & (cells["crop"] == "corn")
                         & cells["report"].isin(["SEP", "OCT"])]["cnn_below_b2d"])
corn_sep = cs.loc[("CNN", "corn", "SEP")]
nat_cells = int(nat_all["CNN_below_bar"].drop(index="JAN", level="report").sum())
ens_vs = {m: int((wide(score_all, "rmse", ["ENS", m])["ENS"] < wide(score_all, "rmse", ["ENS", m])[m]).sum())
          for m in ["CNN", "B2D"]}
gate = pd.DataFrame([
    ("CNN county RMSE below B2D, 8 cells, all years", ">= 6 of 8, incl. corn SEP and OCT", "<= 2 of 8",
     f"{n_all} of 8; corn SEP and OCT both below: {corn_sep_oct}"),
    ("Same, holdout 2014-2025", ">= 6 of 8", "<= 2 of 8", f"{n_hold} of 8"),
    ("Leakage test (CNN tensors) + planted-leak control", "exact match, leak caught", "any mismatch",
     "22/22 identical, leak caught 22/22 (src.cnn test)"),
    ("CNN beats B2D in k of n years, corn SEP (binomial p)", "info", "info",
     f"{int(corn_sep['beats_b2d_k'])}/{int(corn_sep['beats_b2d_n'])} (p = {corn_sep['beats_b2d_p']:.3f})"),
    ("National: CNN vs the bar's national column, per cell", "info", "info", f"CNN below the bar in {nat_cells} of 8"),
    ("ENS vs CNN and B2D (county RMSE, cells of 8)", "info", "info",
     f"ENS below CNN in {ens_vs['CNN']}, below B2D in {ens_vs['B2D']} (all years); below B2D in "
     f"{int(ens_table[ens_table['years_set'] == 'holdout 2014-2025']['ens_below_b2d'].sum())} (holdout)"),
    ("CNN 2025 error vs its typical year", "info", "info",
     "; ".join(f"{c} {r} {v:.2f}x" for c, r, v in zip(y2025["crop"], y2025["report"], y2025["cnn_2025_vs_typical"]))),
], columns=["Check", "Pass", "Fail", "Got"])
gate.to_csv(f"{RESULTS}/05_gate2.csv", index=False)
def band(n):
    """PASS / GREY / FAIL for one row's cell count (of 8)."""
    return "PASS" if n >= 6 else "FAIL" if n <= 2 else "GREY"


# The verdict rule did not say which row counts, so the stricter row decides (user, 2026-12-10): the
# holdout was the untouched test. PASS also needs corn SEP and OCT on all years.
rows = [band(n_all) if (corn_sep_oct or n_all < 6) else "GREY", band(n_hold)]
verdict = "FAIL" if "FAIL" in rows else "GREY" if "GREY" in rows else "PASS"
print(f"Verdict: {verdict} (all years {n_all}/8 -> {rows[0]}; holdout {n_hold}/8 -> {rows[1]}; the stricter row decides)")
display(gate)
''')

nb = new_notebook(cells=cells)
nb.metadata = {"kernelspec": {"display_name": "crop-yield-alpha", "language": "python", "name": "crop-yield-alpha"},
               "language_info": {"name": "python", "version": "3.12.1"}}
OUTPUT = sys.argv[1] if len(sys.argv) > 1 else "notebooks/05_cnn.ipynb"
nbformat.write(nb, OUTPUT)
print("wrote", OUTPUT, "with", len(cells), "cells")
