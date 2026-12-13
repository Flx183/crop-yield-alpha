"""Idea 2: does our model know WHEN a big USDA surprise is coming? (size, not direction)

Events: results/06_events.csv, primary_sample (US corn + soy, SEP/OCT/NOV/JAN 2008-2025, Phase 4 roll
rule): n = 133.
  S_model = |nat_pred_bc - F_prev| / F_prev  (B2D_bc; ENS_bc as INFO), in %: how far our forecast is from
            USDA's previous number. If the model knows the size of the coming surprise, a big gap should
            come before a big price move, whatever its direction.
  RV20    = SD of the 20 daily futures returns before entry (entry = close before the release; daily
            returns on roll days skipped), in %/day: the market's own sense of how jumpy things are.
  target  = |report-day futures return| in % (primary); |F_r - F_prev| / F_prev in % (INFO).
PRIMARY (pre-registered): OLS |ret| = a + b*S_model + c*RV20 + report dummies (OCT, NOV, JAN; SEP =
  base), SEs clustered by crop year; one-sided test b > 0, t with G - 1 df. Pass p < 0.05, fail b <= 0.

Run from the repo root:  .venv/bin/python -m src.ideas.idea2   (writes results/07_idea2_*.csv)
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.roll_timing import roll_days

EVENTS_FILE = "results/06_events.csv"
FUTURES_FILE = "data/raw/futures.csv"
REPORTS = ["SEP", "OCT", "NOV", "JAN"]
RV_DAYS = 20
ALPHA = 0.05


# ---------------------------------------------------------------- OLS with clustered SEs
def ols_cluster(y, X, groups, names):
    """OLS with cluster-robust SEs (CR1: G/(G-1) * (n-1)/(n-k), as Stata), t with G - 1 df.
    One row per coefficient: b, se, t, one-sided p (b > 0), two-sided p."""
    y, X, groups = np.asarray(y, float), np.asarray(X, float), np.asarray(groups)
    n, k = X.shape
    bread = np.linalg.inv(X.T @ X)
    beta = bread @ X.T @ y
    resid = y - X @ beta
    meat = np.zeros((k, k))
    clusters = np.unique(groups)
    for g in clusters:
        score = X[groups == g].T @ resid[groups == g]
        meat += np.outer(score, score)
    G = len(clusters)
    cov = G / (G - 1) * (n - 1) / (n - k) * bread @ meat @ bread
    se = np.sqrt(np.diag(cov))
    t = beta / se
    r2 = 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean()))
    return pd.DataFrame({"term": names, "b": beta, "se": se, "t": t,
                         "p_one_sided": stats.t.sf(t, G - 1), "p_two_sided": 2 * stats.t.sf(np.abs(t), G - 1),
                         "n": n, "clusters": G, "r2": r2})


# ---------------------------------------------------------------- features
def rv20(prices, entry_day, rolls):
    """SD (%/day) of the last RV_DAYS daily returns up to entry_day, skipping returns on roll days."""
    returns = prices.pct_change().dropna()
    returns = returns[(returns.index <= pd.Timestamp(entry_day)) & ~returns.index.isin(list(rolls))]
    last = returns.iloc[-RV_DAYS:]
    return 100 * last.std() if len(last) == RV_DAYS else np.nan


def last_nonzero_revision(all_events):
    """|last nonzero USDA revision| (% of the number it revised) before each report, same crop year.
    AUG counts as a revision from the trend line, so SEP looks back to AUG - trend."""
    e = all_events.sort_values(["crop", "year", "release_date"]).copy()
    e["rev_pct"] = 100 * (e["F_r"] - e["F_prev"]) / e["F_prev"]
    nonzero = e["rev_pct"].where(e["rev_pct"].round(10) != 0)
    # shift(1): only reports released before this one
    e["last_rev_abs"] = nonzero.groupby([e["crop"], e["year"]]).transform(lambda s: s.shift(1).ffill()).abs()
    return e.set_index(["crop", "year", "report"])["last_rev_abs"]


def event_table():
    all_events = pd.read_csv(EVENTS_FILE)
    events = all_events[all_events["primary_sample"]].copy()
    futures = pd.read_csv(FUTURES_FILE, parse_dates=["date"]).set_index("date")
    for crop in ["corn", "soy"]:
        prices, rolls = futures[crop].dropna(), roll_days(crop)
        rows = events["crop"] == crop
        events.loc[rows, "rv20"] = [rv20(prices, day, rolls) for day in events.loc[rows, "fut_prev_day"]]
    events["abs_ret"] = 100 * events["fut_ret"].abs()
    events["abs_rev"] = 100 * (events["F_r"] - events["F_prev"]).abs() / events["F_prev"]
    for model in ["B2D", "ENS"]:
        events[f"S_{model}"] = 100 * (events[f"{model}_nat_pred_bc"] - events["F_prev"]).abs() / events["F_prev"]
    # Crop conditions: |change in national % G+E| between the ratings before the previous and this report.
    # Undefined only in JAN (no ratings in winter): set to 0, and the JAN report dummy absorbs it.
    events["S_cond"] = (events["ge_now"] - events["ge_prev"]).abs().fillna(0)
    events["last_rev_abs"] = last_nonzero_revision(all_events).reindex(
        pd.MultiIndex.from_frame(events[["crop", "year", "report"]])).to_numpy()
    for report in REPORTS[1:]:
        events[f"d_{report}"] = (events["report"] == report).astype(float)
    return events


# ---------------------------------------------------------------- tests
def fit(events, target, regressors, label):
    names = ["const"] + regressors
    X = np.column_stack([np.ones(len(events))] + [events[r] for r in regressors])
    table = ols_cluster(events[target], X, events["year"], names)
    return table.assign(model=label, target=target)


DUMMIES = ["d_OCT", "d_NOV", "d_JAN"]


def regressions(events):
    specs = [
        ("PRIMARY: |ret| ~ S_B2D + RV20 + reports", "abs_ret", ["S_B2D", "rv20"] + DUMMIES),
        ("INFO: ENS_bc instead of B2D_bc", "abs_ret", ["S_ENS", "rv20"] + DUMMIES),
        ("INFO: + S_cond + |last nonzero revision|", "abs_ret", ["S_B2D", "rv20", "S_cond", "last_rev_abs"] + DUMMIES),
        ("INFO: target |F_r - F_prev| / F_prev", "abs_rev", ["S_B2D", "rv20"] + DUMMIES),
        ("INFO: S_B2D alone + reports (no RV20)", "abs_ret", ["S_B2D"] + DUMMIES),
    ]
    tables = [fit(events, t, r, label) for label, t, r in specs]
    # Is b carried by 2012 (the drought year has the biggest model-vs-USDA gaps)?
    tables.append(fit(events[events["year"] != 2012], "abs_ret", ["S_B2D", "rv20"] + DUMMIES,
                      "INFO: primary without 2012"))
    return pd.concat(tables, ignore_index=True)


def terciles(events):
    """Mean |ret| and |revision| by S tercile (within the pooled sample)."""
    rows = []
    for model in ["B2D", "ENS"]:
        groups = pd.qcut(events[f"S_{model}"], 3, labels=["low", "mid", "high"])
        for name, g in events.groupby(groups, observed=True):
            rows.append({"model": f"{model}_bc", "tercile": name, "n": len(g),
                         "S_range_pct": f"{g[f'S_{model}'].min():.2f}-{g[f'S_{model}'].max():.2f}",
                         "mean_abs_ret_pct": g["abs_ret"].mean(),
                         "se_abs_ret": g["abs_ret"].std() / np.sqrt(len(g)),
                         "mean_abs_rev_pct": g["abs_rev"].mean(), "mean_rv20": g["rv20"].mean()})
    return pd.DataFrame(rows)


def correlations(events):
    rows = []
    for x in ["S_B2D", "S_ENS", "rv20", "S_cond", "last_rev_abs"]:
        for y in ["abs_rev", "abs_ret"]:
            ok = events[[x, y]].dropna()
            r, p = stats.spearmanr(ok[x], ok[y])
            rows.append({"x": x, "y": y, "n": len(ok), "spearman": r, "p_two_sided": p})
    return pd.DataFrame(rows)


def run_tests(events):
    rows = []

    def add(check, expected, got, ok):
        rows.append({"check": check, "expected": expected, "got": got, "result": "PASS" if ok else "FAIL"})

    add("events = Phase 4 primary sample", 133, len(events), len(events) == 133)
    add("no NaN in primary inputs", 0, int(events[["abs_ret", "S_B2D", "rv20", "S_ENS"]].isna().sum().sum()),
        events[["abs_ret", "S_B2D", "rv20", "S_ENS"]].notna().all().all())
    rng = np.random.default_rng(0)
    X = np.column_stack([np.ones(200), rng.normal(size=200), rng.normal(size=200)])
    y = X @ [1.0, 2.0, -0.5] + rng.normal(size=200)
    groups = np.repeat(np.arange(20), 10)
    table = ols_cluster(y, X, groups, ["c", "x1", "x2"])
    lstsq = np.linalg.lstsq(X, y, rcond=None)[0]
    add("OLS b = numpy lstsq", "max diff < 1e-10", f"{np.abs(table.b - lstsq).max():.1e}", np.abs(table.b - lstsq).max() < 1e-10)
    # One observation per cluster: CR1 must equal HC1 = n/(n-k) (X'X)^-1 X' diag(u^2) X (X'X)^-1
    single = ols_cluster(y, X, np.arange(200), ["c", "x1", "x2"])
    u = y - X @ lstsq
    bread = np.linalg.inv(X.T @ X)
    hc1 = np.sqrt(np.diag(200 / 197 * bread @ (X.T * u ** 2) @ X @ bread))
    add("singleton clusters = HC1 SEs", "max diff < 1e-10", f"{np.abs(single.se - hc1).max():.1e}", np.abs(single.se - hc1).max() < 1e-10)
    # Planted signal: a regressor that contains the target must give b > 0 with a tiny p
    planted = events.assign(S_B2D=events["abs_ret"] + rng.normal(scale=0.5, size=len(events)))
    p = fit(planted, "abs_ret", ["S_B2D", "rv20"] + DUMMIES, "planted").set_index("term").loc["S_B2D", "p_one_sided"]
    add("planted signal (S = |ret| + noise) caught", "p < 0.001", f"{p:.1e}", p < 0.001)
    # rv20 by hand for one event: 20 returns, no roll day among them
    e = events.iloc[0]
    prices = pd.read_csv(FUTURES_FILE, parse_dates=["date"]).set_index("date")[e["crop"]].dropna()
    rets = prices.pct_change()
    rolls = roll_days(e["crop"])
    window = rets[(rets.index <= pd.Timestamp(e["fut_prev_day"])) & ~rets.index.isin(list(rolls))].dropna().iloc[-20:]
    add("rv20 hand check (first event)", round(100 * window.std(), 10), round(e["rv20"], 10),
        abs(100 * window.std() - e["rv20"]) < 1e-12 and not window.index.isin(list(rolls)).any())
    add("last_rev_abs defined for every event", 0, int(events["last_rev_abs"].isna().sum()), events["last_rev_abs"].notna().all())
    return pd.DataFrame(rows)


def verdict(reg):
    row = reg[(reg.model.str.startswith("PRIMARY")) & (reg.term == "S_B2D")].iloc[0]
    if row.b > 0 and row.p_one_sided < ALPHA:
        result = "PASS"
    elif row.b <= 0:
        result = "FAIL"
    else:
        result = "NOT SIGNIFICANT (b > 0, p >= 0.05)"
    return pd.DataFrame([{"test": "Idea 2: b > 0 on S_model (clustered, one-sided)", "result": result,
                          "b": row.b, "se": row.se, "t": row.t, "p_one_sided": row.p_one_sided, "n": row.n,
                          "clusters": row.clusters}])


def run():
    events = event_table()
    reg = regressions(events)
    tables = {"07_idea2_events": events[["crop", "year", "report", "release_date", "fut_ret", "abs_ret",
                                         "abs_rev", "S_B2D", "S_ENS", "rv20", "S_cond", "last_rev_abs"]],
              "07_idea2_regressions": reg, "07_idea2_terciles": terciles(events),
              "07_idea2_spearman": correlations(events), "07_idea2_tests": run_tests(events),
              "07_idea2_verdict": verdict(reg)}
    for name, table in tables.items():
        table.to_csv(f"results/{name}.csv", index=False, float_format="%.6g")
    return tables


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    for name, table in run().items():
        if name != "07_idea2_events":
            print(f"\n== {name}\n{table.to_string(index=False, float_format=lambda x: f'{x:.4f}')}")
