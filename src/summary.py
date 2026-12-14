"""Final write-up tables (notebook 08). Reads saved results only: no training, no new tests.

    .venv/bin/python -m src.summary           # results/08_headline.csv, 08_power.csv, 08_trading_tests.csv,
                                              # 08_national.csv (reads saved results only, about 1 s)
    .venv/bin/python -m src.summary leakage   # results/08_leakage.csv: re-runs the Phase 2 leakage test on v1
                                              # (features.leakage_test, about 3 s), so the headline can cite a file

v1 = the headline (every pre-registered test was run and reviewed on v1); v2 = robustness check
(master without the 10-year series filter, results/v2/). Verdicts are the ones recorded in the README;
every number next to them is read from a results/ file, named in the "source" column.
"""
import numpy as np
import pandas as pd
from scipy.stats import binom, norm

R = "results"
REPORTS = ["AUG", "SEP", "OCT", "NOV"]
MODELS = ["B0", "B1", "B1T", "B2D", "CNN", "ENS"]


def read(name):
    return pd.read_csv(f"{R}/{name}")


def three(values):
    """0.4381, 0.468 -> '0.438 / 0.468'"""
    return " / ".join(f"{v:.3f}" for v in values)


# ---------- row builders, one per pre-registered test ----------

def gate1():
    pooled = read("02_pooled_ndvi_vs_anomaly.csv")
    v1 = pooled[(pooled.crop == "corn") & (pooled.month == 8) & (pooled.version == "demeaned")].iloc[0]
    g = read("v2/compare_gate1.csv")
    v2 = g[(g.master == "new") & (g.crop == "corn")].iloc[0]
    return dict(test="Gate 1: county-demeaned Aug NDVI vs corn yield anomaly (pooled r)",
                bar="r >= 0.3, p < 0.05 (set before the run: Gate 1 result, docs/phase_log.md)",
                v1=f"r {v1.pearson_r:.3f} (n {v1.n:,})", v2=f"r {v2.pearson_r:.3f} (n {v2.n:,})",
                verdict="PASS", source="02_pooled_ndvi_vs_anomaly.csv; v2/compare_gate1.csv")


def phase2():
    """The full pre-registered Phase 2 checkpoint: B1 OOS R2 > 0 at SEP/OCT/NOV/JAN (both crops), B1 beats B0
    by year for corn SEP+ (binomial p < 0.05), leakage test. v1 from Phase 2's own files, v2 from results/v2/."""
    s1 = read("04_county_scoreboard.csv")
    s1 = s1[s1.model == "B1"].set_index(["crop", "report"])
    leak = read("08_leakage.csv")
    s2 = read("v2/compare_phase2.csv").set_index(["crop", "report"])
    late = ["SEP", "OCT", "NOV", "JAN"]

    def fmt(s, fits, same):
        r2 = f"OOS R2 corn {three(s.loc['corn'].loc[late].oos_r2)}; soy {three(s.loc['soy'].loc[late].oos_r2)}"
        corn = s.loc["corn"].loc[["SEP", "OCT", "NOV"]]
        beats = ", ".join(f"{k}/{n}" for k, n in zip(corn.beats_b0_k, corn.beats_b0_n))
        return f"{r2}. Beats B0, corn SEP/OCT/NOV: {beats} (max p {corn.beats_b0_p.max():.0e}). Leakage {same}/{fits} identical"

    v1 = fmt(s1, int(leak.fits.sum()), int(min(leak.same_matrix.sum(), leak.same_coef.sum())))
    v2 = fmt(s2, int(s2.leakage_fits.iloc[0]), int(s2.leakage_identical.iloc[0]))
    return dict(test="Phase 2 checkpoint: B1 (linear NDVI) county OOS R2 at SEP / OCT / NOV / JAN; B1 beats B0; leakage test",
                bar="OOS R2 > 0 at all 4, both crops; beats B0 binomial p < 0.05; leakage exact match",
                v1=v1, v2=v2, verdict="PASS",
                source="04_county_scoreboard.csv; 08_leakage.csv; v2/compare_phase2.csv")


def gate2():
    c = read("05_gate2_cells.csv")
    k = lambda ys: int(c[c.years_set == ys].cnn_below_b2d.sum())
    g = read("v2/compare_gate2.csv").set_index(["version", "years_set"]).cnn_below_b2d
    return dict(test="Gate 2: CNN county RMSE below B2D (XGBoost), 8 cells (2 crops x AUG-NOV)",
                bar=">= 6/8 incl. corn SEP and OCT, all years AND holdout 2014-25",
                v1=f"all years {k('all 2008-2025')}/8, holdout {k('holdout 2014-2025')}/8",
                v2=f"all years {g[('new', 'all 2008-2025')]}, holdout {g[('new', 'holdout 2014-2025')]}",
                verdict="FAIL", source="05_gate2_cells.csv; v2/compare_gate2.csv")


def ens():
    """v1 from the Phase 3 scoreboard (05_county_scoreboard.csv), v2 from results/v2/."""
    c = read("05_county_scoreboard.csv")
    c = c[c.report.isin(REPORTS) & c.model.isin(["ENS", "B2D"])]
    rm = c.pivot_table(index=["years_set", "crop", "report"], columns="model", values="rmse")
    k = (rm.ENS < rm.B2D).groupby(level="years_set").sum()
    g = read("v2/compare_gate2.csv").set_index(["version", "years_set"]).ens_below_b2d
    return dict(test="INFO (not a gate): ENS = (CNN + B2D) / 2, county RMSE below B2D",
                bar="info", v1=f"all years {k['all 2008-2025']}/8, holdout {k['holdout 2014-2025']}/8",
                v2=f"all years {g[('new', 'all 2008-2025')]}, holdout {g[('new', 'holdout 2014-2025')]}",
                verdict="stable: 8/8 in both", source="05_county_scoreboard.csv; v2/compare_gate2.csv")


def national_table():
    """Per crop x report (AUG-NOV, all years): national RMSE of USDA, B2D, ENS and the best of MODELS, v1;
    plus the best model's RMSE on v2. Written to results/08_national.csv."""
    n1 = read("05_national_scoreboard.csv")
    n1 = n1[(n1.years_set == "all 2008-2025") & n1.report.isin(REPORTS)]
    wide = n1.pivot_table(index=["crop", "report"], columns="model", values="rmse")
    out = wide[["USDA", "B2D", "ENS"]].rename(columns=lambda m: f"{m}_rmse")
    out["best_model"] = wide[MODELS].idxmin(axis=1)
    out["best_rmse"] = wide[MODELS].min(axis=1)
    n2 = read("v2/compare_scores.csv")
    n2 = n2[n2.model.isin(MODELS) & n2.report.isin(REPORTS)]
    out["best_model_v2"] = n2.loc[n2.groupby(["crop", "report"]).nat_rmse_new.idxmin()].set_index(["crop", "report"]).model
    out["best_rmse_v2"] = n2.groupby(["crop", "report"]).nat_rmse_new.min()
    out["best_below_usda"] = out.best_rmse < out.USDA_rmse
    out["best_below_usda_v2"] = out.best_rmse_v2 < out.USDA_rmse
    out = out.reindex(pd.MultiIndex.from_product([["corn", "soy"], REPORTS], names=["crop", "report"]))
    return out.reset_index().reindex(columns=["crop", "report", "USDA_rmse", "B2D_rmse", "ENS_rmse", "best_model",
                                              "best_rmse", "best_below_usda", "best_model_v2", "best_rmse_v2",
                                              "best_below_usda_v2"])


def national():
    """Cells (AUG-NOV x 2 crops) where the best model's national RMSE is below USDA's at the same report."""
    t = national_table().set_index(["crop", "report"])
    nov = t.loc[("corn", "NOV")]
    v1 = f"{int(t.best_below_usda.sum())}/8 cells; corn NOV {nov.best_rmse:.2f} vs USDA {nov.USDA_rmse:.2f} bu/acre"
    v2 = f"{int(t.best_below_usda_v2.sum())}/8 cells; corn NOV {nov.best_rmse_v2:.2f} vs USDA {nov.USDA_rmse:.2f} bu/acre"
    return dict(test="Phase 2 (info): national yield RMSE, best model vs USDA's own forecast",
                bar="below USDA (info)", v1=v1, v2=v2, verdict="INFO: worse than USDA in 7/8 cells",
                source="08_national.csv (from 05_national_scoreboard.csv; v2/compare_scores.csv)")


def phase4():
    p1 = read("06_primary.csv").iloc[0]
    p = read("v2/compare_phase4.csv")
    p2 = p[(p.version == "new") & (p.signal == "B2D_bc")].iloc[0]
    f = lambda r: f"{r.hits}/{r.n} = {100 * r.hit_rate:.1f}%, p {r.p:.3f}"
    return dict(test="Phase 4: B2D_bc calls USDA's revision -> report-day futures hit rate",
                bar=f"one-sided binomial p < 0.05 (bar {p1.bar}/{p1.n})", v1=f(p1), v2=f(p2),
                verdict="WEAK (not significant)", source="06_primary.csv; v2/compare_phase4.csv")


def phase4b():
    d = read("06b_drift_results.csv")
    r = d[d.test == "PRIMARY"].iloc[0]
    return dict(test="Phase 4b: trade WITH USDA's revision after release, hold 5 days (futures)",
                bar=f"one-sided binomial p < 0.05 (bar {r.bar}/{r.n})",
                v1=f"{r.hits}/{r.n} = {100 * r.hit_rate:.1f}%, p {r.p:.3f}", v2="n/a (no model)",
                verdict="FAIL (no drift)", source="06b_drift_results.csv")


def sa_gate0():
    q = read("sa0_q2.csv")
    q = q[(q["sample"] == "main") & (q.price == "fut")].set_index("crop")
    f = lambda c: f"{c} {q.loc[c].against}/{q.loc[c].n} = {100 * q.loc[c].against / q.loc[c].n:.1f}% (p {q.loc[c].p_one_sided:.3f})"
    return dict(test="South America Gate 0: futures move against USDA's Brazil+Argentina revision",
                bar="> 60% and p < 0.05 (stop <= 55%)", v1=f"{f('soy')}; {f('corn')}", v2="n/a (no model)",
                verdict="STOP", source="sa0_q2.csv")


def idea2():
    r = read("07_idea2_verdict.csv").iloc[0]
    return dict(test="Idea 2: model gap predicts the SIZE of the report-day move (b > 0, clustered OLS)",
                bar="one-sided p < 0.05", v1=f"b {r.b:+.3f}, p {r.p_one_sided:.3f} (n {r.n})",
                v2=idea2_v2(), verdict="NOT PASSED", source="07_idea2_verdict.csv; v2/compare_idea2.csv")


def idea2_v2():
    r = read("v2/compare_idea2.csv")
    r = r[r.version.str.startswith("v2")].iloc[0]
    return f"b {r.b:+.3f}, p {r.p_one_sided:.3f} (n {r.n})"


def idea3():
    d = read("07_idea3_results.csv")
    r = d[d.test.str.startswith("PRIMARY")].iloc[0]
    return dict(test="Idea 3: fade the release-day move, NASS cash prices 1985-2007",
                bar=f"one-sided binomial p < 0.05 (bar {r.bar_hits}/{r.n})",
                v1=f"{r.hits}/{r.n} = {100 * r.hit_rate:.1f}%, p {r.p_one_sided:.3f}", v2="n/a (no model)",
                verdict="FAIL", source="07_idea3_results.csv")


def headline():
    rows = [gate1(), phase2(), gate2(), ens(), national(), phase4(), phase4b(), sa_gate0(), idea2(), idea3()]
    return pd.DataFrame(rows)[["test", "bar", "v1", "v2", "verdict", "source"]]


# ---------- power of the Phase 4 primary ----------

def bar_hits(n, alpha=0.05):
    """Smallest k with one-sided binomial P(X >= k | 0.5) < alpha."""
    k = int(binom.isf(alpha, n, 0.5))
    while binom.sf(k - 1, n, 0.5) >= alpha:
        k += 1
    return k


def power(n, p):
    return binom.sf(bar_hits(n) - 1, n, p)


def events_for_80(p):
    """First n where the exact test reaches 80% power (power is a sawtooth in n; this is the first crossing)."""
    n = 50
    while power(n, p) < 0.8:
        n += 1
    return n


def power_table():
    n = 133
    rates = np.round(np.arange(0.50, 0.7001, 0.005), 3)
    p80 = next(p for p in rates if power(n, p) >= 0.8)
    rows = [dict(item="events n", value=n), dict(item="bar hits (one-sided p < 0.05)", value=bar_hits(n)),
            dict(item="bar hit rate", value=round(bar_hits(n) / n, 4)),
            dict(item="true hit rate for 80% power (first on a 0.5% grid)", value=p80)]
    for p, label in [(70 / 133, "v1 estimate 70/133"), (74 / 133, "v2 estimate 74/133")]:
        rows.append(dict(item=f"power if true rate = {label} ({100 * p:.1f}%)", value=round(power(n, p), 3)))
        rows.append(dict(item=f"events needed for 80% power at {label}", value=events_for_80(p)))
    return pd.DataFrame(rows)


# ---------- every trading test as one hit rate ----------

def wilson(k, n, level=0.95):
    """Wilson score interval for a binomial share (no statsmodels in the venv)."""
    z = norm.ppf(0.5 + level / 2)
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


def trading_tests():
    p4 = read("06_primary.csv").iloc[0]
    v2 = read("v2/compare_phase4.csv")
    v2 = v2[(v2.version == "new") & (v2.signal == "B2D_bc")].iloc[0]
    d = read("06b_drift_results.csv")
    p4b = d[d.test == "PRIMARY"].iloc[0]
    q = read("sa0_q2.csv")
    q = q[(q["sample"] == "main") & (q.price == "fut")].set_index("crop")
    i3 = read("07_idea3_results.csv")
    i3 = i3[i3.test.str.startswith("PRIMARY")].iloc[0]
    # SA period from the events themselves (main sample, futures, nonzero revision)
    e = read("sa0_events.csv")
    e = e[e["main"] & e.fut_against.notna() & (e.sa_rev != 0)]
    sa = f"{e.release_date.min()[:4]}-{e.release_date.max()[:4]}"
    rows = [("Phase 4: model's revision call, futures 2008-2025", p4.hits, p4.n, "06_primary.csv"),
            ("Phase 4, master v2 (robustness), futures 2008-2025", v2.hits, v2.n, "v2/compare_phase4.csv"),
            ("Phase 4b: follow USDA 5 days, futures 2008-2025", p4b.hits, p4b.n, "06b_drift_results.csv"),
            (f"South America soy, futures {sa}", q.loc["soy"].against, q.loc["soy"].n, "sa0_q2.csv; sa0_events.csv"),
            (f"South America corn, futures {sa}", q.loc["corn"].against, q.loc["corn"].n, "sa0_q2.csv; sa0_events.csv"),
            ("Idea 3 fade, cash 1985-2007", i3.hits, i3.n, "07_idea3_results.csv")]
    out = pd.DataFrame(rows, columns=["test", "hits", "n", "source"])
    out["label"] = [f"{t}, n {n}" for t, n in zip(out.test, out.n)]
    out["hit_rate"] = out.hits / out.n
    out["ci_low"], out["ci_high"] = zip(*[wilson(k, n) for k, n in zip(out.hits, out.n)])
    out["one_sided_p"] = [binom.sf(k - 1, n, 0.5) for k, n in zip(out.hits, out.n)]
    return out[["test", "label", "hits", "n", "hit_rate", "ci_low", "ci_high", "one_sided_p", "source"]]


def leakage():
    """Re-run the Phase 2 leakage test on v1 (master.csv) and save it: the headline cites a file, not a log."""
    from src import features
    table = pd.DataFrame(features.leakage_test())
    table.to_csv(f"{R}/08_leakage.csv", index=False)
    print(table.to_string(index=False))


def main():
    for name, table in [("08_national", national_table()), ("08_headline", headline()),
                        ("08_power", power_table()), ("08_trading_tests", trading_tests())]:
        table.to_csv(f"{R}/{name}.csv", index=False)
        print(f"== {name}")
        print(table.to_string(index=False))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["leakage"]:
        leakage()
    else:
        main()
