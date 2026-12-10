"""Phase 4: trading signals from the national forecasts, one event per crop x year x report.

The test in two links (see README, Phase 4):
  d_hat   = sign(nat_pred - F_prev): +1 = we expect USDA to raise its yield, -1 = to cut it
  F_prev  = USDA's previous report (JAN uses NOV; NOV 2013 and 2025 use SEP: no October report);
            AUG (INFO only) uses the national trend, since USDA's July number is not in our data
  Link 1  hit if d_hat = sign(F_r - F_prev)               (revision direction)
  Link 2  trade against the predicted yield move: P&L = -d_hat * return, return = close on the day before
          the release -> close on the release day. Hit if gross P&L > 0. Cost 10 bp round trip (net).

Past-only bias correction (weak spot 4, one number per model x crop x report x year, nothing fitted):
  bc(Y) = mean of (nat_pred - truth) over test years t < Y, same model, crop and report; truth = January
          Annual Summary yield (released in January of t + 1, before any report of year Y). 3+ past
          years needed, else bc = 0.  nat_pred_bc = nat_pred - bc(Y).

Models: B2D (primary), ENS (secondary), B1 and B0 (benchmarks), ORACLE (actual county anomalies: a
ceiling, not tradable), and B_COND (public-information benchmark: sign of the change in national % Good +
Excellent from the last rating before the previous report to the last rating before this one; not for
JAN or AUG).

Run from the repo root:  .venv/bin/python -m src.signals   (Step 1 checks, tests, saves the event table)
"""
import numpy as np
import pandas as pd
from scipy import stats

from src import evaluate, features
from src.load_condition import OUTPUT as CONDITION_FILE
from src.load_etf import OUTPUT as ETF_FILE
from src.load_futures import OUTPUT as FUTURES_FILE
from src.load_production import OUTPUT as PRODUCTION_FILE
from src.roll_timing import ROLL_OFFSETS, roll_days, roll_in_window
from src.rolls import is_near_roll

MODELS = ["B2D", "ENS", "B1", "B0"]           # prediction files used
SIGNAL_MODELS = MODELS + ["ORACLE"]           # ORACLE comes from evaluate.national_forecasts
TRADED = ["SEP", "OCT", "NOV", "JAN"]         # the primary test's reports; AUG is INFO
REPORTS = ["AUG"] + TRADED
CROPS = ["corn", "soy"]
TEST_YEARS = range(2008, 2026)
MIN_PAST_YEARS = 3       # bias correction needs 3+ past test years, else bc = 0
COST_BP = 10.0           # 0.10% round trip
ALPHA = 0.05
EVENTS_FILE = "results/06_events.csv"


# ---------- small pieces (each has a hand test in run_tests) ----------

def bias_correction(years, errors, year):
    """Past-only bias: mean error over test years < year (3+ of them, else 0). Returns (bc, years used)."""
    years, errors = np.asarray(years), np.asarray(errors, dtype=float)
    past = years < year
    if past.sum() < MIN_PAST_YEARS:
        return 0.0, []
    return float(errors[past].mean()), sorted(years[past].tolist())


def direction(value, f_prev):
    """+1 if value is above USDA's previous number, -1 if below, 0 if equal (no trade)."""
    return int(np.sign(round(value - f_prev, 10)))


def trade(d_hat, ret):
    """Trade against the predicted yield move. Returns (gross_bp, net_bp, hit); d_hat = 0 means no trade
    (all NaN). Hit = gross P&L > 0, i.e. the return had the sign we bet on."""
    if pd.isna(d_hat) or d_hat == 0 or pd.isna(ret):
        return np.nan, np.nan, np.nan
    gross = -d_hat * ret * 1e4
    return gross, gross - COST_BP, bool(gross > 0)


def binomial_bar(n):
    """Smallest k with one-sided binomial P(X >= k | n, 0.5) < ALPHA."""
    k = int(np.ceil(n / 2))
    while evaluate.binom_p(k, n) >= ALPHA:
        k += 1
    return k


def day_return(prices, release_day):
    """(previous trading day, return from its close to the release-day close). prices: Series by date with
    no gaps (NaN dropped). NaN return if there is no close on the release day."""
    release_day = pd.Timestamp(release_day)
    before = prices[prices.index < release_day]
    if release_day not in prices.index or len(before) == 0:
        return pd.NaT, np.nan
    return before.index[-1], float(prices[release_day] / before.iloc[-1] - 1)


def last_rating(condition, crop, year, before_day):
    """The crop's last national condition rating of that season released before before_day (a calendar
    day earlier), or None."""
    rows = condition[(condition["crop"] == crop) & (condition["year"] == year)
                     & (condition["release_date"] < pd.Timestamp(before_day))]
    if len(rows) == 0:
        return None
    return rows.sort_values("release_date").iloc[-1]


# ---------- inputs ----------

def load_inputs():
    """Everything the event table needs, read once."""
    nat_annual, usda = evaluate.load_national_inputs()
    preds = evaluate.load_predictions(MODELS)
    nat = evaluate.national_forecasts(preds, nat_annual, usda)
    futures = pd.read_csv(FUTURES_FILE, parse_dates=["date"]).set_index("date")
    etf = pd.read_csv(ETF_FILE, parse_dates=["date"]).set_index("date")
    condition = pd.read_csv(CONDITION_FILE, parse_dates=["week_ending", "release_date"])
    production = pd.read_csv(PRODUCTION_FILE)
    return {"usda": usda, "nat": nat, "dates": features.load_report_dates(),
            "futures": {crop: futures[crop].dropna() for crop in CROPS},
            "etf": {crop: etf[crop].dropna() for crop in CROPS},
            "rolls": {crop: roll_days(crop) for crop in CROPS},
            "condition": condition,
            "production": production.set_index(["crop", "year", "report"])}


def bias_table(nat):
    """Per model x crop x report x year: nat_pred, bc, nat_pred_bc, and the past years bc used."""
    rows = []
    for (model, crop, report), g in nat[nat["model"].isin(SIGNAL_MODELS)].groupby(["model", "crop", "report"]):
        for year, nat_pred in zip(g["test_year"], g["nat_pred"]):
            bc, used = bias_correction(g["test_year"], g["error"], year)
            rows.append({"model": model, "crop": crop, "report": report, "year": year, "nat_pred": nat_pred,
                         "bc": bc, "nat_pred_bc": nat_pred - bc, "bc_n": len(used),
                         "bc_last_year": max(used) if used else np.nan})
    return pd.DataFrame(rows)


# ---------- the event table ----------

def event_rows(inputs):
    """One row per crop x year x report (2008-2025, AUG..JAN, reports that happened)."""
    usda, dates, nat = inputs["usda"], inputs["dates"], inputs["nat"]
    bias = bias_table(nat).set_index(["model", "crop", "report", "year"])
    nat_trend = nat[nat["model"] == "B0"].set_index(["crop", "report", "test_year"])["nat_trend"]
    production, condition = inputs["production"], inputs["condition"]
    rows = []
    for crop in CROPS:
        for year in TEST_YEARS:
            for report in REPORTS:
                if (crop, year, report) not in usda:
                    continue   # no October report in 2013 and 2025
                row = {"crop": crop, "year": year, "report": report, "release_date": dates[(year, report)],
                       "nat_trend": nat_trend[(crop, report, year)], "F_r": usda[(crop, year, report)]}
                if report == "AUG":
                    row.update(prev_report="TREND", prev_release_date=pd.NaT, F_prev=row["nat_trend"])
                else:
                    prev_report, f_prev = evaluate.previous_usda(usda, crop, year, report)
                    row.update(prev_report=prev_report, prev_release_date=dates[(year, prev_report)], F_prev=f_prev)
                # Yields have one decimal: round so float noise does not hide a zero revision
                row["yield_rev"] = round(row["F_r"] - row["F_prev"], 1) if report != "AUG" else np.nan

                # Production and harvested-acres revisions (SEP..NOV, 2012 on; million bu and thousand acres)
                now, before = (crop, year, report), (crop, year, row["prev_report"])
                if now in production.index and before in production.index:
                    row["prod_prev"] = production.loc[before, "production"] / 1e6
                    row["prod_r"] = production.loc[now, "production"] / 1e6
                    row["prod_rev"] = row["prod_r"] - row["prod_prev"]
                    row["acres_rev"] = (production.loc[now, "harvested_acres"]
                                        - production.loc[before, "harvested_acres"]) / 1e3

                # Returns: futures (with both roll rules) and the ETF
                prev_day, row["fut_ret"] = day_return(inputs["futures"][crop], row["release_date"])
                row["fut_prev_day"] = prev_day
                row["roll_in_window"] = roll_in_window(prev_day, row["release_date"], inputs["rolls"][crop])
                row["near_roll_old"] = is_near_roll(row["release_date"], crop) or is_near_roll(prev_day, crop)
                etf_prev_day, row["etf_ret"] = day_return(inputs["etf"][crop], row["release_date"])
                row["etf_prev_day"] = etf_prev_day

                # Model signals, raw and bias-corrected
                for model in SIGNAL_MODELS:
                    b = bias.loc[(model, crop, report, year)]
                    row[f"{model}_nat_pred"] = b["nat_pred"]
                    row[f"{model}_bc"] = b["bc"]
                    row[f"{model}_nat_pred_bc"] = b["nat_pred_bc"]
                    row[f"{model}_bc_n"] = b["bc_n"]
                    row[f"{model}_bc_last_year"] = b["bc_last_year"]
                    row[f"{model}_d_hat_raw"] = direction(b["nat_pred"], row["F_prev"])
                    row[f"{model}_d_hat_bc"] = direction(b["nat_pred_bc"], row["F_prev"])

                # B_COND: change in G+E between the last ratings before the previous and this report
                if report in ["SEP", "OCT", "NOV"]:
                    before_prev = last_rating(condition, crop, year, row["prev_release_date"])
                    before_now = last_rating(condition, crop, year, row["release_date"])
                    if before_prev is not None and before_now is not None:
                        row.update(cond_prev_week=before_prev["week_ending"],
                                   cond_prev_release=before_prev["release_date"], ge_prev=before_prev["ge"],
                                   cond_week=before_now["week_ending"], cond_release=before_now["release_date"],
                                   ge_now=before_now["ge"])
                        row["B_COND_d_hat"] = direction(before_now["ge"], before_prev["ge"])
                rows.append(row)
    events = pd.DataFrame(rows)
    events["primary_sample"] = events["report"].isin(TRADED) & ~events["roll_in_window"]
    return events


def add_trades(events, signal, price="fut_ret"):
    """For one signal column (e.g. 'B2D_d_hat_bc'): gross_bp, net_bp, hit against the `price` return."""
    out = [trade(d, r) for d, r in zip(events[signal], events[price])]
    return pd.DataFrame(out, columns=["gross_bp", "net_bp", "hit"], index=events.index)


def signal_column(label):
    """'B2D_bc' -> 'B2D_d_hat_bc', 'B2D_raw' -> 'B2D_d_hat_raw', 'B_COND' -> 'B_COND_d_hat'."""
    if label == "B_COND":
        return "B_COND_d_hat"
    model, kind = label.rsplit("_", 1)
    return f"{model}_d_hat_{kind}"


# ---------- Step 3 results ----------

LABELS = [f"{m}_{kind}" for m in SIGNAL_MODELS for kind in ["bc", "raw"]] + ["B_COND"]
PRIMARY = "B2D_bc"
HOLDOUT = range(2014, 2026)   # Phase 3 holdout years
MARKET_LINK = 0.69            # Phase 1: futures move against USDA's revision 69% of the time


def trades(events, label, price="fut_ret"):
    """One row per event the signal trades (d_hat not 0 or NaN, return known): d_hat, ret, P&L, hit."""
    out = events[["crop", "year", "report", "release_date", "yield_rev"]].copy()
    out["d_hat"] = events[signal_column(label)]
    out["ret"] = events[price]
    out[["gross_bp", "net_bp", "hit"]] = add_trades(events, signal_column(label), price)
    return out[out["hit"].notna()].assign(hit=lambda t: t["hit"].astype(bool))


def summary(trade_rows, **labels):
    """n, hits, hit rate, the binomial bar for this n, one-sided p, mean gross / net P&L per trade (bp)."""
    n, k = len(trade_rows), int(trade_rows["hit"].sum()) if len(trade_rows) else 0
    return {**labels, "n": n, "hits": k, "hit_rate": k / n if n else np.nan,
            "bar": binomial_bar(n) if n else np.nan, "p": evaluate.binom_p(k, n),
            "mean_gross_bp": trade_rows["gross_bp"].mean(), "mean_net_bp": trade_rows["net_bp"].mean(),
            "total_net_bp": trade_rows["net_bp"].sum()}


def primary_sample(events):
    """The pre-registered sample: SEP/OCT/NOV/JAN 2008-2025, no roll day in the return window."""
    return events[events["primary_sample"]]


def primary_test(events):
    """Section 1: the one pre-registered test (B2D_bc, futures, new roll rule, pooled)."""
    return pd.DataFrame([summary(trades(primary_sample(events), PRIMARY), signal=PRIMARY, sample="primary")])


def year_clustered(trade_rows, years=None):
    """Section 2: per-year n, hit share and mean net P&L; one-sided t-tests across years
    (mean net > 0, hit share > 0.5). Returns (per-year table, test row)."""
    if years is not None:
        trade_rows = trade_rows[trade_rows["year"].isin(years)]
    per_year = trade_rows.groupby("year").agg(n=("hit", "size"), hits=("hit", "sum"),
                                              mean_net_bp=("net_bp", "mean")).reset_index()
    per_year["hit_share"] = per_year["hits"] / per_year["n"]
    net = stats.ttest_1samp(per_year["mean_net_bp"], 0, alternative="greater")
    hit = stats.ttest_1samp(per_year["hit_share"], 0.5, alternative="greater")
    test = {"years": f"{per_year['year'].min()}-{per_year['year'].max()}", "n_years": len(per_year),
            "n_trades": int(per_year["n"].sum()), "mean_of_year_net_bp": per_year["mean_net_bp"].mean(),
            "sd_of_year_net_bp": per_year["mean_net_bp"].std(), "t_net": net.statistic, "p_net": net.pvalue,
            "years_net_positive": int((per_year["mean_net_bp"] > 0).sum()),
            "mean_of_year_hit_share": per_year["hit_share"].mean(), "t_hit": hit.statistic, "p_hit": hit.pvalue}
    return per_year, test


def revision_hits(events, label, revision="yield_rev"):
    """Link 1 rows: events with a signal and a nonzero revision; hit if d_hat = sign(revision)."""
    d_hat = events[signal_column(label)]
    keep = d_hat.notna() & (d_hat != 0) & events[revision].notna() & (events[revision] != 0)
    out = events.loc[keep, ["crop", "year", "report"]].copy()
    out["hit"] = (d_hat[keep] == np.sign(events.loc[keep, revision])).to_numpy()
    return out


def link1_table(events):
    """Section 3: revision hit rate h per signal x report (pooled crops) and all reports, on every traded
    event with a nonzero yield revision (prices are not needed, so the roll rule does not apply)."""
    traded = events[events["report"].isin(TRADED)]
    rows = []
    for label in LABELS:
        hits = revision_hits(traded, label)
        for report in ["ALL"] + TRADED:
            part = hits if report == "ALL" else hits[hits["report"] == report]
            if len(part) == 0:
                continue
            k, n = int(part["hit"].sum()), len(part)
            rows.append({"signal": label, "report": report, "n": n, "hits": k, "h": k / n,
                         "p": evaluate.binom_p(k, n)})
    return pd.DataFrame(rows)


def link_check(events):
    """Section 3b: expected return hit = 0.31 + 0.38 h (if the market follows the revision 69% of the
    time and nothing else) vs the actual return hit rate, both on the primary sample."""
    sample = primary_sample(events)
    rows = []
    for label in LABELS:
        rev = revision_hits(sample, label)
        ret = trades(sample, label)
        h = rev["hit"].mean()
        rows.append({"signal": label, "n_rev": len(rev), "h": h,
                     "expected_return_hit": (1 - MARKET_LINK) + (2 * MARKET_LINK - 1) * h,
                     "n_trades": len(ret), "actual_return_hit": ret["hit"].mean()})
    return pd.DataFrame(rows)


def link2_table(events, price="fut_ret", sample=None):
    """Section 4: return hit rate and P&L per signal, pooled, per report and per crop (with trade counts)."""
    sample = primary_sample(events) if sample is None else sample
    rows = []
    for label in LABELS:
        t = trades(sample, label, price)
        rows.append(summary(t, signal=label, group="ALL"))
        for report in TRADED:
            if (t["report"] == report).any():
                rows.append(summary(t[t["report"] == report], signal=label, group=report))
        for crop in CROPS:
            rows.append(summary(t[t["crop"] == crop], signal=label, group=crop))
    return pd.DataFrame(rows)


def satellite_vs_conditions(events):
    """Section 5: B2D_bc vs B_COND on the primary-sample events where both trade. Who is right on the
    events where they disagree (return hit and revision direction)?"""
    sample = primary_sample(events)
    both = sample[sample["B_COND_d_hat"].notna() & (sample["B_COND_d_hat"] != 0)].copy()
    sat, cond = trades(both, PRIMARY), trades(both, "B_COND")
    rows = [summary(sat, signal=PRIMARY, events="both trade"), summary(cond, signal="B_COND", events="both trade")]
    disagree = both[both["B2D_d_hat_bc"] != both["B_COND_d_hat"]]
    agree = both[both["B2D_d_hat_bc"] == both["B_COND_d_hat"]]
    for name, part in [("disagree", disagree), ("agree", agree)]:
        for label in [PRIMARY, "B_COND"]:
            row = summary(trades(part, label), signal=label, events=name)
            rev = revision_hits(part, label)
            row.update(rev_n=len(rev), rev_hits=int(rev["hit"].sum()), rev_h=rev["hit"].mean() if len(rev) else np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def robustness_returns(events, labels=(PRIMARY, "ENS_bc", "B0_bc")):
    """Section 6a: the return test under other prices and roll rules, and the SEP-only futures vs ETF rows."""
    traded = events[events["report"].isin(TRADED)]
    with_etf = traded[traded["etf_ret"].notna()]
    sep = with_etf[with_etf["report"] == "SEP"]
    samples = [  # (name, events, price)
        ("primary: futures, new roll rule", primary_sample(events), "fut_ret"),
        ("futures, ETF years, new roll rule", with_etf[~with_etf["roll_in_window"]], "fut_ret"),
        ("ETF, same events", with_etf[~with_etf["roll_in_window"]], "etf_ret"),
        ("ETF, every event with ETF data", with_etf, "etf_ret"),
        ("futures, old roll rule (+-2 days of the 15th)", traded[~traded["near_roll_old"]], "fut_ret"),
        ("futures, no roll filter", traded, "fut_ret"),
        ("SEP only: futures, ETF years, new roll rule", sep[~sep["roll_in_window"]], "fut_ret"),
        ("SEP only: ETF, same events", sep[~sep["roll_in_window"]], "etf_ret"),
        ("SEP only: ETF, every SEP with ETF data", sep, "etf_ret"),
    ]
    rows = []
    for name, part, price in samples:
        for label in labels:
            rows.append(summary(trades(part, label, price), sample=name, signal=label))
    return pd.DataFrame(rows)


def robustness_production(events, labels=(PRIMARY, "ENS_bc", "B0_bc", "ORACLE_bc")):
    """Section 6b: (1) link 1 with the production revision instead of the yield revision, and (2) Phase 1's
    "market moves against the revision" rate with each revision. SEP/OCT/NOV 2012-2025 (production data)."""
    sample = primary_sample(events)
    sample = sample[sample["prod_rev"].notna()]
    rows = []
    for label in labels:
        for revision in ["yield_rev", "prod_rev"]:
            rev = revision_hits(sample, label, revision)
            rows.append({"test": "link 1: d_hat vs revision sign", "signal": label, "revision": revision,
                         "n": len(rev), "hits": int(rev["hit"].sum()), "rate": rev["hit"].mean(),
                         "p": evaluate.binom_p(int(rev["hit"].sum()), len(rev))})
    for revision in ["yield_rev", "prod_rev"]:
        part = sample[(sample[revision] != 0) & (sample["fut_ret"] != 0)]
        k = int((np.sign(part["fut_ret"]) == -np.sign(part[revision])).sum())
        rows.append({"test": "market moves against the revision", "signal": "-", "revision": revision,
                     "n": len(part), "hits": k, "rate": k / len(part), "p": evaluate.binom_p(k, len(part))})
    # Does the production revision ever point the other way from the yield revision (acres moved more)?
    both = sample[(sample["yield_rev"] != 0) & (sample["prod_rev"] != 0)]
    opposite = int((np.sign(both["yield_rev"]) != np.sign(both["prod_rev"])).sum())
    rows.append({"test": "production revision opposite to yield revision", "signal": "-", "revision": "both",
                 "n": len(both), "hits": opposite, "rate": opposite / len(both), "p": np.nan})
    return pd.DataFrame(rows)


def cumulative_pnl(events, labels=(PRIMARY, "B0_bc", "B_COND")):
    """Section 7: cumulative net P&L (bp) over the primary sample in release order; no trade adds 0."""
    sample = primary_sample(events).sort_values("release_date")
    out = sample[["crop", "year", "report", "release_date"]].copy()
    for label in labels:
        net = trades(sample, label)["net_bp"].reindex(sample.index).fillna(0)
        out[f"{label}_net_bp"] = net
        out[f"{label}_cum_net_bp"] = net.cumsum()
    return out.reset_index(drop=True)


def knife_edge(events, county_file="data/raw/county_yields.csv", shift_per_share=10.0):
    """Limitation bound for the master's 10-year series filter (look-ahead in sample selection).
    From the raw county yields: per crop x test year, the acre share of county-years whose 2003-2025
    series has fewer than MIN_SERIES_YEARS yields (the rows the filter drops). Worst-case national shift
    = share x 10 bu/acre. A primary event is knife-edge if |nat_pred_bc - F_prev| < that shift.
    Returns (shares per crop x year, primary events with margin, shift and knife_edge flag)."""
    from src.build_master import MIN_SERIES_YEARS
    raw = pd.read_csv(county_file, dtype={"fips": str})
    raw = raw[(raw["year"] >= 2003) & (raw["year"] <= 2025)]
    n_years = raw.groupby(["fips", "crop"])["year"].transform("count")
    raw = raw.assign(dropped=n_years < MIN_SERIES_YEARS)
    shares = raw[raw["year"].isin(TEST_YEARS)].groupby(["crop", "year"]).apply(
        lambda g: pd.Series({"rows": len(g), "rows_dropped": int(g["dropped"].sum()),
                             "acres": g["acres"].sum(), "acres_dropped": g.loc[g["dropped"], "acres"].sum()}),
        include_groups=False).reset_index()
    shares["acre_share_dropped"] = shares["acres_dropped"] / shares["acres"]
    shares["max_shift_bu"] = shares["acre_share_dropped"] * shift_per_share
    sample = primary_sample(events)[["crop", "year", "report", "F_prev", "B2D_nat_pred_bc"]].copy()
    sample["margin_bu"] = (sample["B2D_nat_pred_bc"] - sample["F_prev"]).abs()
    sample = sample.merge(shares[["crop", "year", "max_shift_bu"]], on=["crop", "year"], how="left")
    sample["knife_edge"] = sample["margin_bu"] < sample["max_shift_bu"]
    return shares, sample


def verdict_table(primary, clustered_test, robust, link2):
    """The README Phase 4 table and the verdict (PASS / WEAK / FAIL)."""
    p = primary.iloc[0]
    etf = robust[(robust["sample"] == "ETF, every event with ETF data") & (robust["signal"] == PRIMARY)].iloc[0]
    same_sign = (np.sign(etf["hit_rate"] - 0.5) == np.sign(p["hit_rate"] - 0.5)
                 and np.sign(etf["mean_net_bp"]) == np.sign(p["mean_net_bp"]))
    get = lambda label: link2[(link2["signal"] == label) & (link2["group"] == "ALL")].iloc[0]
    b0, cond, ens = get("B0_bc"), get("B_COND"), get("ENS_bc")
    rows = [
        ("Primary: B2D_bc return hit rate, pooled (binomial, one-sided)", "p < 0.05", "hit rate <= 50%",
         f"{p['hits']}/{p['n']} = {p['hit_rate']:.1%} (bar {p['bar']}), p = {p['p']:.3f}",
         "PASS" if p["p"] < ALPHA else "FAIL"),
        ("Year-clustered mean net P&L > 0 (t-test across years)", "p < 0.05", "mean <= 0",
         f"mean of {clustered_test['n_years']} year means {clustered_test['mean_of_year_net_bp']:+.1f} bp, "
         f"t = {clustered_test['t_net']:.2f}, p = {clustered_test['p_net']:.3f}",
         "PASS" if clustered_test["p_net"] < ALPHA else "FAIL"),
        ("Net P&L per trade after 0.10% cost", "> 0", "<= 0", f"{p['mean_net_bp']:+.1f} bp (gross {p['mean_gross_bp']:+.1f})",
         "PASS" if p["mean_net_bp"] > 0 else "FAIL"),
        ("Same sign with ETF returns", "yes", "no",
         f"{'yes' if same_sign else 'no'}: ETF {etf['hits']}/{etf['n']} = {etf['hit_rate']:.1%}, net {etf['mean_net_bp']:+.1f} bp",
         "yes" if same_sign else "no"),
        ("Beats B0 and B_COND hit rate", "info", "info",
         f"B2D_bc {p['hit_rate']:.1%} (n {p['n']}) vs B0_bc {b0['hit_rate']:.1%} (n {b0['n']}), "
         f"B_COND {cond['hit_rate']:.1%} (n {cond['n']})", "info"),
        ("ENS_bc (secondary)", "info", "info",
         f"{ens['hits']}/{ens['n']} = {ens['hit_rate']:.1%}, p = {ens['p']:.3f}, net {ens['mean_net_bp']:+.1f} bp", "info"),
    ]
    table = pd.DataFrame(rows, columns=["Test", "Pass", "Fail", "Got", "Result"])
    first_three = table["Result"].iloc[:3].tolist()
    if all(r == "PASS" for r in first_three):
        verdict = "PASS"
    elif p["hit_rate"] > 0.5:
        verdict = "WEAK"
    else:
        verdict = "FAIL"
    return table, verdict


# ---------- Phase 4b: post-release drift of public USDA news ----------
# Does the price keep moving the way USDA's revision points after the number is public?
#   signal = -sign(F_r - F_prev): USDA cut yield -> buy, raised -> sell, zero revision -> no trade
#   entry  = release-day close (the report is out at noon); exit = close k trading days later
#   PRIMARY (pre-registered): k = 5, futures, pooled corn + soy, SEP/OCT/NOV/JAN 2008-2025, one-sided binomial.
#   Futures events are dropped if the release day is a roll day (the Phase 4 rule) or a roll day falls
#   inside the holding window (release close -> exit close]; the window differs per k.

DRIFT_HORIZONS = [1, 5, 10]
DRIFT_PRIMARY = 5
PATH_DAYS = range(-1, 11)   # event path for the figure: day -1 close = 0


def forward_returns(prices, release_day, horizons):
    """{k: (exit day, return from the release-day close to the close k trading days later)}; NaN if the
    series has no close on the release day or does not reach day +k."""
    release_day = pd.Timestamp(release_day)
    out = {k: (pd.NaT, np.nan) for k in horizons}
    if release_day not in prices.index:
        return out
    i = prices.index.get_loc(release_day)
    for k in horizons:
        if i + k < len(prices):
            out[k] = (prices.index[i + k], float(prices.iloc[i + k] / prices.iloc[i] - 1))
    return out


def drift_table(events, inputs):
    """One row per traded event: signal, report-day returns, and forward returns at each horizon with a
    roll-in-holding-window flag (futures). Saved as results/06b_drift_events.csv by the notebook."""
    rows = []
    for row in events[events["report"].isin(TRADED)].itertuples(index=False):
        out = {"crop": row.crop, "year": row.year, "report": row.report, "release_date": row.release_date,
               "yield_rev": row.yield_rev, "signal": -int(np.sign(row.yield_rev)),
               "fut_ret": row.fut_ret, "roll_in_window": row.roll_in_window, "etf_ret": row.etf_ret}
        fut = forward_returns(inputs["futures"][row.crop], row.release_date, DRIFT_HORIZONS)
        etf = forward_returns(inputs["etf"][row.crop], row.release_date, DRIFT_HORIZONS)
        for k in DRIFT_HORIZONS:
            exit_day, out[f"fut_ret_{k}"] = fut[k]
            out[f"fut_exit_{k}"] = exit_day
            out[f"roll_in_hold_{k}"] = (roll_in_window(row.release_date, exit_day, inputs["rolls"][row.crop])
                                        if pd.notna(exit_day) else True)
            out[f"etf_ret_{k}"] = etf[k][1]
        rows.append(out)
    return pd.DataFrame(rows)


def futures_clean(drift, k):
    """Futures events usable at horizon k: no roll day on the release day or inside the holding window."""
    return drift[~drift["roll_in_window"] & ~drift[f"roll_in_hold_{k}"]]


def drift_trades(sample, column):
    """Trade rows for signal x return column: gross = signal x return (bp), net = gross - cost, hit = gross > 0.
    Zero revisions and missing returns are not trades."""
    t = sample[(sample["signal"] != 0) & sample[column].notna()][["crop", "year", "report", "signal"]].copy()
    t["ret"] = sample.loc[t.index, column]
    t["gross_bp"] = t["signal"] * t["ret"] * 1e4
    t["net_bp"] = t["gross_bp"] - COST_BP
    t["hit"] = t["gross_bp"] > 0
    return t


def drift_row(sample, column, **labels):
    """summary() plus the year-clustered t-test (net P&L > 0 across years)."""
    t = drift_trades(sample, column)
    row = summary(t, **labels)
    _, test = year_clustered(t)
    row.update(n_years=test["n_years"], mean_of_year_net_bp=test["mean_of_year_net_bp"],
               t_years=test["t_net"], p_years=test["p_net"])
    return row


def drift_results(drift):
    """Phase 4b table: the primary (futures, +5), INFO horizons, crops, ETF versions, and the report-day
    return of the same events (day 0: previous close -> release close) for contrast."""
    rows = []
    primary = futures_clean(drift, DRIFT_PRIMARY)
    rows.append(drift_row(primary, f"fut_ret_{DRIFT_PRIMARY}", test="PRIMARY", price="futures",
                          window=f"release close -> +{DRIFT_PRIMARY}", crop="both"))
    rows.append(drift_row(primary, "fut_ret", test="contrast: report day, same events", price="futures",
                          window="previous close -> release close", crop="both"))
    for k in DRIFT_HORIZONS:
        clean = futures_clean(drift, k)
        for crop in ["both"] + CROPS:
            part = clean if crop == "both" else clean[clean["crop"] == crop]
            if k == DRIFT_PRIMARY and crop == "both":
                continue   # already the primary row
            rows.append(drift_row(part, f"fut_ret_{k}", test="INFO", price="futures",
                                  window=f"release close -> +{k}", crop=crop))
            rows.append(drift_row(part, "fut_ret", test="contrast: report day, same events", price="futures",
                                  window=f"previous close -> release close (events of +{k})", crop=crop))
    for k in DRIFT_HORIZONS:
        with_etf = drift[drift[f"etf_ret_{k}"].notna()]
        same = futures_clean(with_etf, k)
        rows.append(drift_row(same, f"etf_ret_{k}", test="INFO", price="ETF, futures' events",
                              window=f"release close -> +{k}", crop="both"))
        rows.append(drift_row(with_etf, f"etf_ret_{k}", test="INFO", price="ETF, every event with ETF data",
                              window=f"release close -> +{k}", crop="both"))
    table = pd.DataFrame(rows)
    return table[["test", "price", "window", "crop", "n", "hits", "hit_rate", "bar", "p", "mean_gross_bp",
                  "mean_net_bp", "n_years", "mean_of_year_net_bp", "t_years", "p_years"]]


def event_path(drift, inputs):
    """Cumulative futures return from the day -1 close to each day in PATH_DAYS, per event (no roll day in
    (day -1, day +10]), with the revision sign. Long table: crop, year, report, revision, day, cum_ret."""
    rows = []
    last = max(PATH_DAYS)
    for row in drift[~drift["roll_in_window"] & ~drift[f"roll_in_hold_{last}"] & (drift["signal"] != 0)].itertuples():
        prices = inputs["futures"][row.crop]
        i = prices.index.get_loc(pd.Timestamp(row.release_date))
        if i + last >= len(prices):
            continue
        base = prices.iloc[i - 1]
        for day in PATH_DAYS:
            rows.append({"crop": row.crop, "year": row.year, "report": row.report,
                         "revision": "USDA cut" if row.yield_rev < 0 else "USDA raised",
                         "day": day, "cum_ret": float(prices.iloc[i + day] / base - 1)})
    return pd.DataFrame(rows)


# ---------- checks ----------

def check_no_lookahead(events, dates):
    """Asserted on every row: bc uses truth only from years < Y, and that truth was released before the
    event; every condition rating used was released before its report; F_prev's report came out earlier.
    Returns the number of (row, condition) checks made."""
    checks = 0
    for row in events.itertuples(index=False):
        row = row._asdict()
        for model in SIGNAL_MODELS:
            last = row[f"{model}_bc_last_year"]
            if pd.isna(last):
                assert row[f"{model}_bc"] == 0 and row[f"{model}_bc_n"] < MIN_PAST_YEARS
            else:
                assert last < row["year"], (model, row["crop"], row["year"], row["report"])
                assert dates[(int(last), "JAN")] < row["release_date"]   # truth of the last year used was out
            checks += 1
        if not pd.isna(row.get("cond_release")):
            assert row["cond_release"] < row["release_date"]
            assert row["cond_prev_release"] < row["prev_release_date"]
            checks += 1
        if row["report"] != "AUG":
            assert row["prev_release_date"] < row["release_date"]
            checks += 1
    return checks


def run_tests(events, dates):
    """Step 2 tests. Returns Check | Expected | Got | PASS rows."""
    checks = []
    # Bias-correction hand test: past errors +4, +2, +3 -> bc 3.0; raw 170 -> 167; F_prev 168
    bc, used = bias_correction([2008, 2009, 2010], [4, 2, 3], 2011)
    raw_d, bc_d = direction(170, 168), direction(170 - bc, 168)
    checks.append(("bias correction hand test", "bc 3.0, corrected 167, d_hat raw +1, bc -1",
                   f"bc {bc}, corrected {170 - bc}, d_hat raw {raw_d:+d}, bc {bc_d:+d}",
                   bc == 3.0 and 170 - bc == 167 and raw_d == 1 and bc_d == -1))
    bc2, _ = bias_correction([2008, 2009, 2011], [4, 2, 99], 2011)
    checks.append(("bc with 2 past years (2011 itself must not count)", "0.0", bc2, bc2 == 0.0))
    # Sign convention
    gross, net, hit = trade(+1, -0.01)
    checks.append(("d_hat +1, return -1.0%", "hit, gross +100 bp, net +90 bp", f"hit {hit}, gross {gross:+.0f}, net {net:+.0f}",
                   hit and round(gross, 6) == 100 and round(net, 6) == 90))
    gross, net, hit = trade(-1, -0.01)
    checks.append(("d_hat -1, return -1.0%", "miss, gross -100 bp, net -110 bp", f"hit {hit}, gross {gross:+.0f}, net {net:+.0f}",
                   (not hit) and round(gross, 6) == -100 and round(net, 6) == -110))
    # Binomial bar: n = 140 -> 81 (57.9%)
    checks.append(("binomial bar for n = 140", "81", binomial_bar(140), binomial_bar(140) == 81))
    # Roll window: a roll day on the release day is inside; on the previous day it is not
    rolls = {pd.Timestamp("2018-09-14"), pd.Timestamp("2018-09-17")}
    inside = roll_in_window("2018-09-14", "2018-09-17", rolls)
    outside = roll_in_window("2018-09-17", "2018-09-18", rolls)
    checks.append(("roll in window: release on roll day / day after", "True / False", f"{inside} / {outside}",
                   inside and not outside))
    # Roll days of Sep 2018 corn: last trading day Fri 09-14 (15th is a Saturday) -> 09-14, 09-17
    sep_2018 = sorted(d.date() for d in roll_days("corn") if d.year == 2018 and d.month == 9)
    checks.append(("corn Sep 2018 roll days", "[2018-09-14, 2018-09-17]", [str(d) for d in sep_2018],
                   [str(d) for d in sep_2018] == ["2018-09-14", "2018-09-17"]))
    # Condition release: week ending Sun 2012-09-02 -> Labor Day Monday -> released Tue 09-04
    from src.load_condition import release_dates
    got = release_dates(pd.Series(["2012-09-02", "2012-08-26"])).dt.strftime("%Y-%m-%d").tolist()
    checks.append(("Crop Progress release (Labor Day week, normal week)", "['2012-09-04', '2012-08-27']", got,
                   got == ["2012-09-04", "2012-08-27"]))
    # Real data: SEP 2012 corn uses a rating released before 2012-09-12 and one before AUG (2012-08-10)
    row = events[(events["crop"] == "corn") & (events["year"] == 2012) & (events["report"] == "SEP")].iloc[0]
    checks.append(("corn SEP 2012 condition weeks used", "prev week before 08-10, now before 09-12",
                   f"{row['cond_prev_week'].date()} (out {row['cond_prev_release'].date()}), "
                   f"{row['cond_week'].date()} (out {row['cond_release'].date()})",
                   row["cond_prev_release"] < pd.Timestamp("2012-08-10") and row["cond_release"] < pd.Timestamp("2012-09-12")))
    # No look-ahead on every row
    try:
        n_checks = check_no_lookahead(events, dates)
        ok = True
    except AssertionError as err:
        n_checks, ok = f"failed at {err}", False
    checks.append(("no look-ahead, every row (bc years, condition dates, F_prev date)", "all pass",
                   f"{n_checks} checks on {len(events)} rows", ok))
    # A planted leak must be caught: bc that uses the test year itself
    leaky = events.copy()
    leaky.loc[leaky.index[50], "B2D_bc_last_year"] = leaky.loc[leaky.index[50], "year"]
    try:
        check_no_lookahead(leaky, dates)
        caught = False
    except AssertionError:
        caught = True
    checks.append(("planted leak (bc uses year Y) is caught", "AssertionError", caught, caught))
    # Every traded event has a d_hat for every model (no zero signal by accident)
    traded = events[events["report"].isin(TRADED)]
    zeros = {m: int((traded[f"{m}_d_hat_bc"] == 0).sum()) for m in MODELS}
    checks.append(("traded events with d_hat_bc = 0", "0 for every model", zeros, all(v == 0 for v in zeros.values())))
    return checks


def step1_checks(events, inputs):
    """Step 1 data checks. Returns Check | Expected | Got | PASS rows."""
    checks = []
    etf = pd.read_csv(ETF_FILE, parse_dates=["date"])
    first = {crop: etf.loc[etf[crop].notna(), "date"].min().date() for crop in CROPS}
    checks.append(("ETF first close (CORN, SOYB)", "2010-06, 2011-09", f"{first['corn']}, {first['soy']}",
                   str(first["corn"]).startswith("2010-06") and str(first["soy"]).startswith("2011-09")))
    checks.append(("ETF rows (CORN, SOYB)", "about 4,150 and 3,830",
                   f"{etf['corn'].notna().sum()}, {etf['soy'].notna().sum()}", etf["corn"].notna().sum() > 4000))
    profile = pd.read_csv("results/06_roll_profile.csv")
    top = profile.loc[profile.groupby("crop")["spike_share"].idxmax()]
    checks.append(("roll spike offset (largest spike share)", "+1 for both crops",
                   ", ".join(f"{r.crop} {r.offset:+d} ({r.spike_share:.0%} of {r.n_expiries})" for r in top.itertuples()),
                   (top["offset"] == 1).all()))
    production = pd.read_csv(PRODUCTION_FILE)
    checks.append(("production rows (2012-2025, 4 reports, no OCT 2013/2025, 2 crops)", "108", len(production),
                   len(production) == 108))
    dates = inputs["dates"]
    same_day = all(pd.Timestamp(d) == dates[(y, r)] for y, r, d in zip(production["year"], production["report"], production["load_date"]))
    checks.append(("production load_date = report release date", "all", same_day, same_day))
    usda = inputs["usda"]
    implied = production.apply(lambda r: usda[(r["crop"], r["year"], r["report"])] * r["harvested_acres"], axis=1)
    worst = float((implied / production["production"] - 1).abs().max())
    checks.append(("yield x harvested acres = production", "within 0.5%", f"worst {worst:.3%}", worst < 0.005))
    p12 = production[production["year"] == 2012].set_index(["crop", "report"])["production"] / 1e6
    aug = production[production["report"] == "AUG"].pivot(index="year", columns="crop", values="production")
    checks.append(("2012 production cuts: AUG -> SEP (million bu)", "both crops cut; 2012 lowest corn AUG of 2012-2025",
                   f"corn {p12['corn', 'AUG']:.0f} -> {p12['corn', 'SEP']:.0f}, soy {p12['soy', 'AUG']:.0f} -> {p12['soy', 'SEP']:.0f}; "
                   f"lowest corn AUG year {aug['corn'].idxmin()}",
                   p12["corn", "SEP"] < p12["corn", "AUG"] and p12["soy", "SEP"] < p12["soy", "AUG"] and aug["corn"].idxmin() == 2012))
    condition = inputs["condition"]
    checks.append(("condition rows, years", "2003-2025, both crops, Sundays only",
                   f"{len(condition)} rows, {condition['year'].min()}-{condition['year'].max()}, "
                   f"non-Sunday {(condition['week_ending'].dt.day_of_week != 6).sum()}",
                   condition["year"].min() == 2003 and condition["year"].max() == 2025
                   and (condition["week_ending"].dt.day_of_week == 6).all()))
    season_min = condition.groupby(["crop", "year"])["ge"].min()
    parts, ok = [], True
    for crop in CROPS:
        lows = season_min[crop]
        first_2012 = condition[(condition["crop"] == crop) & (condition["year"] == 2012)]["ge"].iloc[0]
        parts.append(f"{crop} 2012 {first_2012:.0f}% -> {lows[2012]:.0f}% (lowest year {lows.idxmin()})")
        ok = ok and lows.idxmin() == 2012
    checks.append(("2012 condition collapse (G+E, first rating -> season low)", "2012 = lowest season low, both crops",
                   "; ".join(parts), ok))
    both = events.dropna(subset=["fut_ret", "etf_ret"])
    both = both[(both["fut_ret"] != 0) & (both["etf_ret"] != 0)]
    same = np.sign(both["fut_ret"]) == np.sign(both["etf_ret"])
    clean = ~both["roll_in_window"]
    checks.append(("ETF and futures report-day return, same sign", "most events",
                   f"all {same.mean():.1%} ({same.sum()}/{len(both)}); no roll in window "
                   f"{same[clean].mean():.1%} ({same[clean].sum()}/{clean.sum()}); roll in window "
                   f"{same[~clean].mean():.1%} ({same[~clean].sum()}/{(~clean).sum()})", same.mean() > 0.8))
    corr = np.corrcoef(both.loc[clean, "fut_ret"], both.loc[clean, "etf_ret"])[0, 1]
    checks.append(("ETF vs futures return r (no roll in window)", "high", f"{corr:.3f}", corr > 0.8))
    return checks


def event_counts(events):
    """Per crop x report: events, roll drops (old rule vs new rule), zero revisions, ETF return available."""
    rows = []
    for (crop, report), g in events.groupby(["crop", "report"]):
        rows.append({"crop": crop, "report": report, "events": len(g),
                     "dropped_old_rule": int(g["near_roll_old"].sum()), "dropped_new_rule": int(g["roll_in_window"].sum()),
                     "zero_yield_rev": int((g["yield_rev"] == 0).sum()), "with_etf_ret": int(g["etf_ret"].notna().sum()),
                     "with_prod_rev": int(g["prod_rev"].notna().sum()), "with_B_COND": int(g["B_COND_d_hat"].notna().sum()),
                     "B_COND_zero": int((g["B_COND_d_hat"] == 0).sum())})
    table = pd.DataFrame(rows)
    table["report"] = pd.Categorical(table["report"], REPORTS, ordered=True)
    return table.sort_values(["crop", "report"]).reset_index(drop=True)


def save_events(events):
    """Write the event table with plain dates."""
    out = events.copy()
    for col in ["release_date", "prev_release_date", "fut_prev_day", "etf_prev_day", "cond_prev_week",
                "cond_prev_release", "cond_week", "cond_release"]:
        out[col] = pd.to_datetime(out[col]).dt.strftime("%Y-%m-%d")
    out.to_csv(EVENTS_FILE, index=False, float_format="%.10g")


def main():
    """Build the event table, run the Step 1 checks and Step 2 tests, print counts, save."""
    inputs = load_inputs()
    events = event_rows(inputs)
    print("Step 1 data checks")
    features.print_checks(step1_checks(events, inputs))
    print("\nStep 2 tests")
    features.print_checks(run_tests(events, inputs["dates"]))
    counts = event_counts(events)
    print("\nEvent counts per crop x report (2008-2025)")
    print(counts.to_string(index=False))
    primary = events[events["primary_sample"]]
    print(f"\nprimary sample: {len(primary)} of {int(events['report'].isin(TRADED).sum())} traded events "
          f"(roll rule: offsets {ROLL_OFFSETS}); binomial bar {binomial_bar(len(primary))} hits "
          f"({binomial_bar(len(primary)) / len(primary):.1%})")
    save_events(events)
    print(f"saved {len(events)} rows to {EVENTS_FILE}")
    return events


if __name__ == "__main__":
    main()
