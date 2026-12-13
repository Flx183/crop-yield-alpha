"""Idea 3: fade the release-day overreaction, on years we have never looked at.

Phase 4b (futures 2008-2025, in-sample) saw prices give back much of the release-day move within 10 days.
Fresh sample: NASS "Price Reactions After USDA Crop Reports" (src/ideas/load_data.py), crop years
1985-2007, Crop Production AUG-NOV + January Annual Summary, corn + soybeans.
  Prices are AMS CASH prices from producers to first buyers (Southern Iowa), not futures.
  NASS timing: before May 1994 the reports came out at 3 pm ET, after the close, so "prior close" = the
  release-day close and "day after" = the next close. From May 1994 (8:30 ET, noon from 2013) "prior" =
  the day before and "day after" = the release-day close. Either way "day after" is the FIRST close
  after the release and "week after" is one calendar week after the release (4 trading days after the
  first close).
  fade = -sign(day_after / prior - 1); zero change -> no trade.
  P&L  = fade * (week_after / day_after - 1); hit if P&L > 0 (a zero move is a miss); net = P&L - 10 bp.
  The cent changes are printed for every row; price levels only from 1987 (corn) / 1989 (soy).
  The hit needs only the sign of week_change - day_change (cents), so it uses every row; P&L in % needs
  the level, so the P&L test uses the rows with levels.
PRIMARY (pre-registered): fade hit rate, pooled corn + soy, all 5 reports, crop years 1985-2007,
  one-sided binomial vs 50%. Also: year-clustered one-sided t-test on mean net P&L (per-year means).
INFO: futures 2000-2007 (entry = release-day close, exit 5 trading days later, drop an event with a roll
  day anywhere from the day after the prior close to the exit); NASS 2008-2025 (in-sample); futures
  2008-2025; by crop and report.

Run from the repo root:  .venv/bin/python -m src.ideas.idea3   (writes results/07_idea3_*.csv)
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.evaluate import binom_p
from src.roll_timing import roll_days
from src.signals import binomial_bar, year_clustered

NASS_FILE = "data/raw/ideas/nass_price_reactions.csv"
FUTURES_FILE = "data/raw/ideas/futures_2000.csv"
DATES_EARLY = "data/raw/ideas/report_dates_2000_2007.csv"
DATES_LATE = "data/manual/report_dates.csv"
COST_BP = 10.0
HOLD_DAYS = 5
REPORTS = ["AUG", "SEP", "OCT", "NOV", "JAN"]
FRESH = range(1985, 2008)
IN_SAMPLE = range(2008, 2026)


# ---------------------------------------------------------------- NASS trades
def nass_trades():
    t = pd.read_csv(NASS_FILE).dropna(subset=["day_change_c", "week_change_c"])   # drops Oct 2013 / 2025
    t["fade"] = -np.sign(t["day_change_c"])
    t = t[t["fade"] != 0].copy()
    # the move after entry in cents; its sign decides the hit, no price level needed
    t["after_c"] = t["week_change_c"] - t["day_change_c"]
    t["hit"] = t["fade"] * t["after_c"] > 0
    t["gross_bp"] = 1e4 * t["fade"] * (t["week_after"] / t["day_after"] - 1)   # NaN where no level
    t["net_bp"] = t["gross_bp"] - COST_BP
    t["day_move_pct"] = 100 * (t["day_after"] / t["prior"] - 1)
    t["after_move_pct"] = 100 * (t["week_after"] / t["day_after"] - 1)
    t["source"] = "NASS cash"
    return t


# ---------------------------------------------------------------- futures trades
def futures_trades(years):
    """Futures fade: signal = -sign(previous close -> first close on/after the release day), P&L = fade *
    (close HOLD_DAYS trading days after entry / entry - 1). Drop the event if a roll day falls in
    (previous close, exit]: both the signal day and the holding window must be clean."""
    dates = pd.concat([pd.read_csv(DATES_EARLY), pd.read_csv(DATES_LATE)]).drop_duplicates(["year", "report"])
    dates = dates[dates["year"].isin(years)]
    futures = pd.read_csv(FUTURES_FILE, parse_dates=["date"]).set_index("date")
    rows = []
    for crop in ["corn", "soy"]:
        prices = futures[crop].dropna()
        days = prices.index
        rolls = roll_days(crop, days)
        for _, d in dates.iterrows():
            release = pd.Timestamp(d["release_date"])
            after = np.flatnonzero(days >= release)
            row = {"crop": crop, "year": d["year"], "report": d["report"], "release_date": d["release_date"]}
            if len(after) == 0 or after[0] == 0 or after[0] + HOLD_DAYS >= len(days) or days[0] > release:
                rows.append({**row, "status": "no price"})
                continue
            i = after[0]
            if days[i] != release:   # Yahoo gap on the release day (corn JAN 2001): entry would slide
                rows.append({**row, "status": "no close on release day"})
                continue
            prior, entry, exit_ = days[i - 1], days[i], days[i + HOLD_DAYS]
            if any(prior < r <= exit_ for r in rolls):
                rows.append({**row, "status": "roll day in window"})
                continue
            day_ret = prices[entry] / prices[prior] - 1
            after_ret = prices[exit_] / prices[entry] - 1
            fade = -np.sign(day_ret)
            rows.append({**row, "status": "ok" if fade != 0 else "zero day move", "entry_day": entry.date(),
                         "fade": fade, "day_move_pct": 100 * day_ret, "after_move_pct": 100 * after_ret,
                         "gross_bp": 1e4 * fade * after_ret, "net_bp": 1e4 * fade * after_ret - COST_BP,
                         "hit": bool(fade * after_ret > 0)})
    t = pd.DataFrame(rows)
    t["source"] = "futures"
    return t


# ---------------------------------------------------------------- summaries
def summary(trades, **labels):
    """n, hits, hit rate, one-sided binomial p, the bar (hits needed), mean gross / net, plus the
    year-clustered t-test on mean net P&L (rows with a P&L)."""
    n, hits = len(trades), int(trades["hit"].sum())
    pnl = trades.dropna(subset=["net_bp"])
    row = {**labels, "n": n, "hits": hits, "hit_rate": hits / n if n else np.nan, "p_one_sided": binom_p(hits, n),
           "bar_hits": binomial_bar(n) if n else np.nan, "n_pnl": len(pnl),
           "mean_gross_bp": pnl["gross_bp"].mean(), "mean_net_bp": pnl["net_bp"].mean()}
    if pnl["year"].nunique() >= 3:
        per_year, test = year_clustered(pnl.assign(hit=pnl["hit"].astype(int)))
        row.update({"n_years": test["n_years"], "mean_of_year_net_bp": test["mean_of_year_net_bp"],
                    "t_net": test["t_net"], "p_net_one_sided": test["p_net"],
                    "years_net_positive": test["years_net_positive"]})
    return row


def results_table(nass, fut_early, fut_late):
    rows = []
    fresh, late = nass[nass["year"].isin(FRESH)], nass[nass["year"].isin(IN_SAMPLE)]
    rows.append(summary(fresh, test="PRIMARY: NASS cash 1985-2007, pooled", crop="both", report="all"))
    for crop in ["corn", "soy"]:
        rows.append(summary(fresh[fresh["crop"] == crop], test="NASS 1985-2007 by crop", crop=crop, report="all"))
    for report in REPORTS:
        rows.append(summary(fresh[fresh["report"] == report], test="NASS 1985-2007 by report", crop="both", report=report))
    for label, part in [("NASS 1985-May 1994 (3 pm release)", fresh[fresh["year"] <= 1993]),
                        ("NASS 1994-2007 (8:30 release; AUG 1994 on)", fresh[fresh["year"] >= 1994])]:
        rows.append(summary(part, test=f"INFO {label}", crop="both", report="all"))
    ok_early = fut_early[fut_early["status"] == "ok"]
    rows.append(summary(ok_early, test="INFO futures 2000-2007, +5", crop="both", report="all"))
    for crop in ["corn", "soy"]:
        rows.append(summary(ok_early[ok_early["crop"] == crop], test="INFO futures 2000-2007, +5", crop=crop, report="all"))
    nass_0007 = fresh[fresh["year"] >= 2000]
    rows.append(summary(nass_0007, test="INFO NASS cash 2000-2007 (same years as futures)", crop="both", report="all"))
    rows.append(summary(late, test="INFO in-sample NASS cash 2008-2025", crop="both", report="all"))
    ok_late = fut_late[fut_late["status"] == "ok"]
    rows.append(summary(ok_late, test="INFO in-sample futures 2008-2025, +5", crop="both", report="all"))
    return pd.DataFrame(rows)


def agreement(nass, fut_early):
    """Data check: does the NASS cash day move have the same sign as the futures release-day move?"""
    f = fut_early[fut_early["status"].isin(["ok", "zero day move"])]
    pd_nass = pd.read_csv(NASS_FILE)
    j = f.merge(pd_nass, on=["crop", "year", "report"])
    j = j[(j["day_change_c"] != 0) & (j["day_move_pct"] != 0)]
    same_day = np.sign(j["day_move_pct"]) == np.sign(j["day_change_c"])
    return pd.DataFrame([{"years": "2000-2007", "n": len(j), "same_sign_day_move": same_day.mean(),
                          "corr_day_move": np.corrcoef(j["day_move_pct"], j["day_change_c"] / j["prior"])[0, 1]}])


def phase4b_reconcile(fut_late):
    """INFO: Phase 4b's give-back was measured with the USDA revision as the signal. Price-only fade on
    Phase 4b's own clean +5 events (results/06b_drift_events.csv), split by whether the release day moved
    the way USDA's revision pointed."""
    d = pd.read_csv("results/06b_drift_events.csv")
    c = d[~d["roll_in_window"] & ~d["roll_in_hold_5"] & (d["signal"] != 0)].copy()
    c["fade_pnl"] = -np.sign(c["fut_ret"]) * c["fut_ret_5"]
    usda_way = np.sign(c["fut_ret"]) == c["signal"]
    rows = []
    for label, part in [("Phase 4b events, price-only fade", c), ("  release day moved USDA's way", c[usda_way]),
                        ("  release day moved against USDA", c[~usda_way])]:
        hits = int((part["fade_pnl"] > 0).sum())
        rows.append({"sample": label, "n": len(part), "fade_hits": hits, "fade_hit_rate": hits / len(part),
                     "mean_fade_gross_bp": 1e4 * part["fade_pnl"].mean(),
                     "phase4b_drift_hits": int((part["signal"] * part["fut_ret_5"] > 0).sum())})
    ok = fut_late[fut_late["status"] == "ok"]
    j = c.merge(ok, on=["crop", "year", "report"])
    same = np.isclose(100 * j["fut_ret"], j["day_move_pct"]) & np.isclose(100 * j["fut_ret_5"], j["after_move_pct"])
    missing = c.merge(ok, on=["crop", "year", "report"], how="left", indicator=True)
    missing = missing[missing["_merge"] == "left_only"][["crop", "year", "report"]]
    status = fut_late.merge(missing, on=["crop", "year", "report"])["status"].tolist()
    rows.append({"sample": f"check: returns equal to Phase 4b on {int(same.sum())}/{len(c)} events "
                           f"(not in this file: {missing.values.tolist()} {status})", "n": len(c)})
    return pd.DataFrame(rows)


def sample_counts(nass, fut_early, fut_late):
    raw = pd.read_csv(NASS_FILE)
    fresh = raw[raw["year"].isin(FRESH)]
    rows = [{"sample": "NASS 1985-2007", "rows": len(fresh), "cancelled (NA)": int(fresh["day_change_c"].isna().sum()),
             "zero day move (no trade)": int((fresh["day_change_c"] == 0).sum()),
             "trades": int(nass["year"].isin(FRESH).sum()),
             "trades with price level (P&L)": int(nass[nass["year"].isin(FRESH)]["net_bp"].notna().sum())}]
    for label, f in [("futures 2000-2007", fut_early), ("futures 2008-2025", fut_late)]:
        counts = f["status"].value_counts()
        rows.append({"sample": label, "rows": len(f), "no price": int(counts.get("no price", 0)),
                     "no close on release day": int(counts.get("no close on release day", 0)),
                     "roll day in window": int(counts.get("roll day in window", 0)),
                     "zero day move (no trade)": int(counts.get("zero day move", 0)), "trades": int(counts.get("ok", 0))})
    return pd.DataFrame(rows)


def run_tests(nass, fut_early):
    rows = []

    def add(check, expected, got, ok):
        rows.append({"check": check, "expected": expected, "got": got, "result": "PASS" if ok else "FAIL"})

    raw = pd.read_csv(NASS_FILE)
    add("NASS rows: 41 years x 5 reports x 2 crops", 410, len(raw), len(raw) == 410)
    lv = raw.dropna(subset=["prior", "day_after", "week_after"])
    bad = ((np.round(100 * (lv["day_after"] - lv["prior"])) != lv["day_change_c"]) |
           (np.round(100 * (lv["week_after"] - lv["prior"])) != lv["week_change_c"])).sum()
    add("NASS levels agree with printed cent changes", f"0 of {len(lv)}", int(bad), bad == 0)
    add("only cancelled reports missing (Oct 2013, Oct 2025)", "4 rows",
        str(raw[raw["day_change_c"].isna()][["year", "report"]].drop_duplicates().values.tolist()),
        raw["day_change_c"].isna().sum() == 4)
    pnl = nass.dropna(subset=["gross_bp"])
    add("hit from cents = sign of % P&L (rows with levels)", 0, int((pnl["hit"] != (pnl["gross_bp"] > 0)).sum()),
        (pnl["hit"] == (pnl["gross_bp"] > 0)).all())
    # hand case: day +5 c, week +2 c -> fade short, price fell 3 c after entry -> hit
    hand = pd.DataFrame({"fade": [-1.0], "after_c": [2 - 5]})
    add("hand case: up 5 c on day, +2 c on week -> fade wins", True, bool((hand["fade"] * hand["after_c"] > 0).iloc[0]),
        bool((hand["fade"] * hand["after_c"] > 0).iloc[0]))
    ok = fut_early[fut_early["status"] == "ok"]
    futures = pd.read_csv(FUTURES_FILE, parse_dates=["date"]).set_index("date")
    bad = 0
    for _, r in ok.iterrows():
        rolls = roll_days(r["crop"], futures[r["crop"]].dropna().index)
        days = futures[r["crop"]].dropna().index
        i = days.get_loc(pd.Timestamp(r["entry_day"]))
        bad += any(days[i - 1] < x <= days[i + HOLD_DAYS] for x in rolls)
    add("no roll day inside any futures trade window (2000-2007)", 0, bad, bad == 0)
    late = int((pd.to_datetime(ok["entry_day"]) != pd.to_datetime(ok["release_date"])).sum())
    add("futures entry = release-day close (2000-2007)", 0, late, late == 0)
    add("fresh sample has no year >= 2008", 0, int((nass[nass["year"].isin(FRESH)]["year"] >= 2008).sum()), True)
    return pd.DataFrame(rows)


def verdict(table, fut_early):
    p = table[table["test"].str.startswith("PRIMARY")].iloc[0]
    f = table[(table["test"] == "INFO futures 2000-2007, +5") & (table["crop"] == "both")].iloc[0]
    hit_result = "PASS" if p["p_one_sided"] < 0.05 else ("FAIL" if p["hit_rate"] <= 0.5 else "NOT SIGNIFICANT")
    net_result = ("PASS" if p["mean_of_year_net_bp"] > 0 and p["p_net_one_sided"] < 0.05 else
                  "FAIL" if p["mean_of_year_net_bp"] <= 0 else "NOT SIGNIFICANT")
    same = np.sign(f["mean_net_bp"]) == np.sign(p["mean_of_year_net_bp"])
    return pd.DataFrame([
        {"test": "Idea 3: fade hit rate, NASS 1985-2007 (binomial, one-sided)", "result": hit_result,
         "got": f"{p['hits']}/{p['n']} = {100 * p['hit_rate']:.1f}%, p {p['p_one_sided']:.3f}, bar {p['bar_hits']}"},
        {"test": "Idea 3: year-clustered mean net P&L", "result": net_result,
         "got": f"{p['mean_of_year_net_bp']:+.1f} bp/yr mean, t {p['t_net']:.2f}, p {p['p_net_one_sided']:.3f}, "
                f"{p['years_net_positive']}/{p['n_years']} years > 0 (n {p['n_pnl']})"},
        {"test": "Idea 3: futures 2000-2007, same sign", "result": "YES" if same else "NO",
         "got": f"futures {f['hits']}/{f['n']} = {100 * f['hit_rate']:.1f}%, mean net {f['mean_net_bp']:+.1f} bp"},
    ])


def run():
    nass = nass_trades()
    fut_early, fut_late = futures_trades(range(2000, 2008)), futures_trades(IN_SAMPLE)
    table = results_table(nass, fut_early, fut_late)
    tables = {"07_idea3_results": table, "07_idea3_sample": sample_counts(nass, fut_early, fut_late),
              "07_idea3_agreement": agreement(nass, fut_early), "07_idea3_tests": run_tests(nass, fut_early),
              "07_idea3_verdict": verdict(table, fut_early), "07_idea3_phase4b": phase4b_reconcile(fut_late),
              "07_idea3_nass_trades": nass, "07_idea3_futures_trades": pd.concat([fut_early, fut_late])}
    for name, t in tables.items():
        t.to_csv(f"results/{name}.csv", index=False, float_format="%.6g")
    return tables


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for name, t in run().items():
        if "trades" not in name:
            print(f"\n== {name}\n{t.to_string(index=False, float_format=lambda x: f'{x:.3f}')}")
