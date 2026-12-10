"""South America Gate 0: does the market react to USDA's Brazil + Argentina production revisions, and how
predictable are those revisions from public information? Market check before any satellite work.

Input: data/raw/sa/wasde_vintages.csv (src/sa/load_wasde.py), data/raw/futures.csv, data/raw/etf.csv.

Definitions (see README "South America Gate 0"):
  season year   the marketing year whose South American crop is in the ground or being harvested:
                release in Oct-Dec of year Y -> Y/Y+1, release in Jan-Sep of Y -> (Y-1)/Y.
                (Dec 2025 and Jan 2026 -> 2025/26; Jan 2025 -> 2024/25.) In Dec-Apr this is USDA's
                projection year; in May-Sep it is the year just harvested ("Est."), not the brand-new
                projection year (robustness row uses the projection year instead).
  SA revision   Brazil revision + Argentina revision (million t), same crop, season year;
                revision = this release minus the previous release. Zero -> no event.
  return        previous close -> release-day close (WASDE comes out at noon ET; in the early years
                at 8:30 ET, before the open; either way the release-day close holds the reaction). Futures ZC=F / ZS=F with the
                Phase 4 roll rule (drop the event if the release day is a roll day); ETFs CORN / SOYB
                have no roll jumps and need no filter.
  hit           price moves AGAINST the revision: return sign = -sign(revision). Zero return = miss.
  main sample   Dec and Feb-Jul releases: no new US Crop Production corn/soy numbers on those days.
  US changed    the same release changed US ending stocks of that crop for any marketing year shown in
                both releases (world table US row, million t; 1 million bushels = 0.025-0.027 t, so any
                change of >= 1 million bushels shows at 2 decimals).

Run from the repo root:  .venv/bin/python -m src.sa.gate0
Writes results/sa0_*.csv and results/figures/sa0_scatter.png; prints the check tables.
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.evaluate import binom_p
from src.roll_timing import roll_days, roll_in_window
from src.signals import day_return

VINTAGES_FILE = "data/raw/sa/wasde_vintages.csv"
RELEASES_FILE = "data/raw/sa/wasde_releases.csv"
FUTURES_FILE = "data/raw/futures.csv"
ETF_FILE = "data/raw/etf.csv"
MAIN_MONTHS = [12, 2, 3, 4, 5, 6, 7]
MONTH_NAMES = {1: "JAN", 2: "FEB", 3: "MAR", 4: "APR", 5: "MAY", 6: "JUN", 7: "JUL", 8: "AUG", 9: "SEP",
               10: "OCT", 11: "NOV", 12: "DEC"}
CROPS = ["soy", "corn"]
SA = ["Brazil", "Argentina"]
GO_SHARE, STOP_SHARE, ALPHA = 0.60, 0.55, 0.05
FIGURES = "results/figures"


# ---------------------------------------------------------------- small pieces
def season_year(date):
    """'2025/26' for a release in Oct-Dec 2025 or Jan-Sep 2026."""
    date = pd.Timestamp(date)
    start = date.year if date.month >= 10 else date.year - 1
    return f"{start}/{str(start + 1)[2:]}"


def against(revision, ret):
    """True if the price moved against the revision (production up -> price down). Zero return = miss.
    NaN if there is no event (zero revision) or no return."""
    if pd.isna(revision) or revision == 0 or pd.isna(ret):
        return np.nan
    return bool(-np.sign(revision) * ret > 0)


def load_prices(path):
    """{crop: Series of closes by date, NaN dropped} from a date,corn,soy file."""
    table = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    return {crop: table[crop].dropna() for crop in CROPS}


# ---------------------------------------------------------------- Q1
def q1_checks(vintages):
    """Check | Expected | Got | PASS/FAIL for the vintage table."""
    v = vintages
    rows = []

    def value(date_prefix, crop, country, my, column="production"):
        hit = v[v.release_date.str.startswith(date_prefix) & (v.crop == crop) & (v.country == country)
                & (v.my == my)]
        return hit[column].iloc[0] if len(hit) == 1 else np.nan

    def add(check, expected, got, ok):
        rows.append({"check": check, "expected": expected, "got": got, "result": "PASS" if ok else "FAIL"})

    for prefix, my, want in [("2026-01", "2025/26", 178.0), ("2025-12", "2025/26", 175.0),
                             ("2025-01", "2024/25", 169.0), ("2024-12", "2024/25", 169.0)]:
        got = value(prefix, "soy", "Brazil", my)
        add(f"{prefix} WASDE Brazil soy {my}", want, got, got == want)
    got = value("2025-01", "soy", "Brazil", "2024/25", "revision")
    add("Jan 2025 Brazil soy 2024/25 revision vs Dec 2024", 0.0, got, got == 0)

    # The projection year carries last month's number in the same report: it must equal our vintage
    proj = v[v.prev_production_in_report.notna() & v.prev_production.notna()]
    same = (proj.prev_production_in_report == proj.prev_production) & \
           (proj.prev_ending_in_report == proj.prev_ending_stocks)
    add("in-report 'last month' row = previous release (prod and ending stocks)", f"{len(proj)}/{len(proj)}",
        f"{int(same.sum())}/{len(proj)}", bool(same.all()))

    releases = v.drop_duplicates("release_date")
    months = pd.period_range("2010-01", "2026-11", freq="M").astype(str)
    missing = sorted(set(months) - set(releases.report_month))
    add("releases 2010-01..2026-11 (one per month, first print)", "203 months - cancelled ones",
        f"{len(releases)}; missing {', '.join(missing)}", missing == ["2013-10", "2019-01", "2025-10"])
    add("report month in the file = month of the release date", len(releases),
        int((releases.report_month == releases.release_date.str[:7]).sum()),
        bool((releases.report_month == releases.release_date.str[:7]).all()))
    add("one row per (release, crop, country, year)", 0,
        int(v.duplicated(["release_date", "crop", "country", "my"]).sum()),
        not v.duplicated(["release_date", "crop", "country", "my"]).any())
    season = v[v.my == v.release_date.map(season_year)]
    counts = season[season.country.isin(SA)].groupby("release_date").size()
    add("every release has Brazil + Argentina, both crops, season year", f"{len(releases)} x 4",
        f"{int((counts == 4).sum())} releases with 4", bool((counts == 4).all() and len(counts) == len(releases)))
    add("WASDE numbers consecutive (no release lost)", "diff = 1",
        sorted(releases.wasde_no.diff().dropna().unique().tolist()), set(releases.wasde_no.diff().dropna()) == {1})
    sa = season[season.country.isin(SA)]
    add("production in plausible range (1..250 million t)", "all", f"min {sa.production.min()}, "
        f"max {sa.production.max()}", bool(sa.production.between(1, 250).all()))
    return pd.DataFrame(rows)


def q1_coverage(vintages):
    """Per crop x country: first/last release and revision counts for the season year, all months and
    the main sample. Zero revisions counted."""
    season = vintages[vintages.my == vintages.release_date.map(season_year)].copy()
    season["month"] = pd.to_datetime(season.release_date).dt.month
    rows = []
    for (crop, country), g in season[season.country.isin(SA)].groupby(["crop", "country"]):
        for sample, part in [("all months", g), ("main (DEC, FEB-JUL)", g[g.month.isin(MAIN_MONTHS)])]:
            rev = part.revision.dropna()
            rows.append({"crop": crop, "country": country, "sample": sample,
                         "first_release": g.release_date.min(), "last_release": g.release_date.max(),
                         "n_releases": len(part), "n_revisions": len(rev), "n_zero": int((rev == 0).sum()),
                         "share_zero": (rev == 0).mean(), "n_up": int((rev > 0).sum()),
                         "n_down": int((rev < 0).sum()), "mean_abs_nonzero_pct":
                         part.loc[part.revision.fillna(0) != 0, "revision_pct"].abs().mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Q2 events
def event_table(vintages, year_rule="season"):
    """One row per (release, crop): SA revision for the chosen year, US ending-stocks change, returns."""
    v = vintages
    futures, etf = load_prices(FUTURES_FILE), load_prices(ETF_FILE)
    rolls = {crop: roll_days(crop) for crop in CROPS}
    rows = []
    for (date, crop), g in v.groupby(["release_date", "crop"]):
        if year_rule == "season":
            my = season_year(date)
        else:   # projection year = the newest year in the release
            my = g.my.max()
        sa = g[(g.my == my) & g.country.isin(SA)].set_index("country")
        if len(sa) < 2:
            continue
        us = g[(g.country == "United States") & g.ending_revision.notna()]
        row = {"release_date": date, "month": MONTH_NAMES[pd.Timestamp(date).month], "crop": crop, "my": my,
               "brazil_rev": sa.loc["Brazil", "revision"], "argentina_rev": sa.loc["Argentina", "revision"],
               "sa_prev": sa.prev_production.sum(min_count=2),
               "us_ending_rev_max_abs": us.ending_revision.abs().max() if len(us) else np.nan,
               # net US change over the years shown in both releases (old + new crop), for the INFO test
               "us_ending_rev_sum": round(us.ending_revision.sum(), 4) if len(us) else np.nan}
        row["sa_rev"] = round(row["brazil_rev"] + row["argentina_rev"], 4)
        row["sa_rev_pct"] = 100 * row["sa_rev"] / row["sa_prev"]
        row["us_changed"] = bool(row["us_ending_rev_max_abs"] > 0)
        prev_day, ret = day_return(futures[crop], date)
        row["fut_prev_day"], row["fut_ret_raw"] = prev_day, ret
        row["roll_day"] = bool(pd.notna(prev_day) and roll_in_window(prev_day, date, rolls[crop]))
        row["fut_ret"] = np.nan if row["roll_day"] else ret
        row["etf_ret"] = day_return(etf[crop], date)[1]
        rows.append(row)
    events = pd.DataFrame(rows)
    events = events[events.sa_rev.notna()].reset_index(drop=True)
    events["main"] = pd.to_datetime(events.release_date).dt.month.isin(MAIN_MONTHS)
    events["fut_against"] = [against(r, x) for r, x in zip(events.sa_rev, events.fut_ret)]
    events["etf_against"] = [against(r, x) for r, x in zip(events.sa_rev, events.etf_ret)]
    return events


def q2_row(events, price, **labels):
    """n, share against, one-sided binomial p, mean return by revision sign, signed mean return."""
    e = events[(events.sa_rev != 0) & events[price].notna()]
    hits = int((e[price.replace("_ret", "_against")] == True).sum())   # noqa: E712 (NaN-safe)
    up, down = e[e.sa_rev > 0], e[e.sa_rev < 0]
    signed = -np.sign(e.sa_rev) * e[price] * 1e4
    r = stats.spearmanr(e.sa_rev_pct, e[price])[0] if len(e) > 2 else np.nan
    return {**labels, "price": price.replace("_ret", ""), "n": len(e), "against": hits,
            "share_against": hits / len(e) if len(e) else np.nan, "p_one_sided": binom_p(hits, len(e)),
            "n_up": len(up), "mean_ret_up_bp": up[price].mean() * 1e4, "n_down": len(down),
            "mean_ret_down_bp": down[price].mean() * 1e4, "mean_against_bp": signed.mean(),
            "t_p_against": stats.ttest_1samp(signed, 0, alternative="greater").pvalue if len(e) > 2 else np.nan,
            "spearman_revpct_ret": r}


def q2_table(events, events_proj):
    rows = []
    main = events[events.main]
    for crop in CROPS:
        for price in ["fut_ret", "etf_ret"]:
            m = main[main.crop == crop]
            rows.append(q2_row(m, price, crop=crop, sample="main"))
            rows.append(q2_row(m[~m.us_changed], price, crop=crop, sample="main, US stocks unchanged"))
            rows.append(q2_row(m[m.us_changed], price, crop=crop, sample="main, US stocks changed"))
            for month in ["DEC", "FEB", "MAR", "APR", "MAY", "JUN", "JUL"]:
                rows.append(q2_row(m[m.month == month], price, crop=crop, sample=f"month {month}"))
            a = events[events.crop == crop]
            rows.append(q2_row(a, price, crop=crop, sample="INFO all months"))
            rows.append(q2_row(a[~a.main], price, crop=crop, sample="INFO JAN + AUG-NOV only"))
            p = events_proj[events_proj.main & (events_proj.crop == crop)]
            rows.append(q2_row(p, price, crop=crop, sample="INFO main, projection year instead"))
        # pooled ETF + futures would double count; one pooled-crop row per price instead
    for price in ["fut_ret", "etf_ret"]:
        rows.append(q2_row(main, price, crop="both", sample="INFO main, soy + corn pooled"))
    return pd.DataFrame(rows)


def us_competitor(events):
    """INFO, main sample, events where US ending stocks also changed: does the US change explain the move?
    US stocks up (net over years shown) -> bearish, the same direction as SA production up."""
    rows = []
    for crop in CROPS:
        for price in ["fut_ret", "etf_ret"]:
            e = events[events.main & (events.crop == crop) & (events.sa_rev != 0) & events[price].notna()
                       & (events.us_ending_rev_sum.fillna(0) != 0)]
            same = np.sign(e.us_ending_rev_sum) == np.sign(e.sa_rev)
            us_hit = -np.sign(e.us_ending_rev_sum) * e[price] > 0
            sa_hit = -np.sign(e.sa_rev) * e[price] > 0
            rows.append({"crop": crop, "price": price.replace("_ret", ""), "n": len(e),
                         "share_us_same_sign_as_sa": same.mean(),
                         "hit_against_us_change": us_hit.mean(), "p_us": binom_p(int(us_hit.sum()), len(e)),
                         "hit_against_sa_rev": sa_hit.mean(), "p_sa": binom_p(int(sa_hit.sum()), len(e)),
                         "n_signs_agree": int(same.sum()), "sa_hit_signs_agree": sa_hit[same].mean(),
                         "n_signs_differ": int((~same).sum()), "sa_hit_signs_differ": sa_hit[~same].mean()})
    return pd.DataFrame(rows)


def q2_sample_counts(events):
    """How the main sample shrinks: releases x crops -> zero revisions -> roll days -> no ETF price."""
    rows = []
    for crop in CROPS:
        m = events[events.main & (events.crop == crop)]
        nz = m[m.sa_rev != 0]
        rows.append({"crop": crop, "main_release_rows": len(m), "zero_sa_revision": int((m.sa_rev == 0).sum()),
                     "nonzero": len(nz), "futures_roll_day_dropped": int(nz.roll_day.sum()),
                     "futures_no_price": int((nz.fut_ret_raw.isna()).sum()),
                     "futures_n": int(nz.fut_ret.notna().sum()), "etf_n": int(nz.etf_ret.notna().sum()),
                     "etf_first_event": nz.loc[nz.etf_ret.notna(), "release_date"].min(),
                     "us_changed_share": nz.us_changed.mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Q3
def revision_series(vintages):
    """Revisions per (crop, series, my, release) for Brazil, Argentina and SA = Brazil + Argentina, every
    year shown (history for smoothing), with a flag for the season year."""
    v = vintages[vintages.country.isin(SA) & vintages.revision.notna()]
    sa = v.groupby(["release_date", "crop", "my"]).filter(lambda g: len(g) == 2)
    sa = sa.groupby(["release_date", "crop", "my"], as_index=False).revision.sum().assign(series="SA")
    table = pd.concat([v[["release_date", "crop", "my", "revision"]].assign(series=v.country), sa])
    table["revision"] = table.revision.round(4)
    table = table.sort_values(["crop", "series", "my", "release_date"]).reset_index(drop=True)
    # last nonzero revision sign of the same year, from earlier releases only (shift(1) = no look-ahead)
    sign = np.sign(table.revision).replace(0, np.nan)
    table["last_nonzero_sign"] = sign.groupby([table.crop, table.series, table.my]).transform(
        lambda s: s.shift(1).ffill())
    table["season"] = table.my == table.release_date.map(season_year)
    table["main"] = pd.to_datetime(table.release_date).dt.month.isin(MAIN_MONTHS)
    return table


def q3_table(series, events):
    """(a) smoothing and (b) Brazil-up hit rates on nonzero season-year revisions, plus INFO: the return
    hit if you bet on that predicted revision on the Q2 main-sample futures events."""
    rows = []
    main_events = events[events.main].set_index(["release_date", "crop"])
    for sample, flag in [("all months", None), ("main", "main")]:
        s = series[series.season & (series.revision != 0)]
        if flag:
            s = s[s[flag]]
        for (crop, name), g in s.groupby(["crop", "series"]):
            smooth = g[g.last_nonzero_sign.notna()]
            hits = int((np.sign(smooth.revision) == smooth.last_nonzero_sign).sum())
            rows.append({"rule": "(a) smoothing: same sign as last nonzero revision", "sample": sample,
                         "crop": crop, "series": name, "n": len(smooth), "hits": hits,
                         "hit_rate": hits / len(smooth), "p_one_sided": binom_p(hits, len(smooth))})
            ups = int((g.revision > 0).sum())
            rows.append({"rule": "(b) bias: revised up", "sample": sample, "crop": crop, "series": name,
                         "n": len(g), "hits": ups, "hit_rate": ups / len(g), "p_one_sided": binom_p(ups, len(g))})
    table = pd.DataFrame(rows)

    # INFO: is the public signal priced? Bet the price moves against the PREDICTED SA revision.
    info = []
    sa = series[(series.series == "SA") & series.season].set_index(["release_date", "crop"])
    for crop in CROPS:
        e = main_events.xs(crop, level="crop").copy()
        e = e[e.fut_ret.notna()]
        pred = sa.xs(crop, level="crop").reindex(e.index).last_nonzero_sign
        for rule, d in [("(a) smoothing sign", pred), ("(b) up always (bet price down)", pd.Series(1.0, e.index))]:
            ok = d.notna() & (d != 0)
            hit = (-d[ok] * e.fut_ret[ok] > 0)
            info.append({"rule": "INFO return hit, " + rule, "sample": "main futures (all releases)",
                         "crop": crop, "series": "SA", "n": int(ok.sum()), "hits": int(hit.sum()),
                         "hit_rate": hit.mean(), "p_one_sided": binom_p(int(hit.sum()), int(ok.sum()))})
    return pd.concat([table, pd.DataFrame(info)], ignore_index=True)


# ---------------------------------------------------------------- tests and verdict
def run_tests(events, series):
    """Hand tests of the small pieces + no look-ahead in the smoothing rule."""
    rows = []

    def add(check, expected, got):
        rows.append({"check": check, "expected": expected, "got": got, "result": "PASS" if expected == got else "FAIL"})

    add("season_year(2025-12-09)", "2025/26", season_year("2025-12-09"))
    add("season_year(2026-01-12)", "2025/26", season_year("2026-01-12"))
    add("season_year(2025-09-12)", "2024/25", season_year("2025-09-12"))
    add("against(+2, -0.01)", True, against(2, -0.01))
    add("against(-1, -0.01)", False, against(-1, -0.01))
    add("against(+1, 0.0) zero return = miss", False, against(1, 0.0))
    add("against(0, 0.02) no event", True, pd.isna(against(0, 0.02)))
    s = pd.DataFrame({"crop": "x", "series": "y", "my": "m", "revision": [0, 2, 0, -1, -3]})
    sign = np.sign(s.revision).replace(0, np.nan)
    last = sign.groupby([s.crop, s.series, s.my]).transform(lambda x: x.shift(1).ffill()).tolist()
    add("smoothing sign hand series [0,2,0,-1,-3]", "[nan, nan, 1, 1, -1]", str([None if pd.isna(x) else int(x) for x in last]).replace("None", "nan"))
    # Look-ahead: recompute each predicted sign from releases strictly before the event date
    sa = series[(series.series == "SA")]
    bad = 0
    for _, r in sa.sample(min(300, len(sa)), random_state=0).iterrows():
        past = sa[(sa.crop == r.crop) & (sa.my == r.my) & (sa.release_date < r.release_date) & (sa.revision != 0)]
        want = np.sign(past.revision.iloc[-1]) if len(past) else np.nan
        bad += not ((pd.isna(want) and pd.isna(r.last_nonzero_sign)) or want == r.last_nonzero_sign)
    add("smoothing sign uses only earlier releases (300 random SA rows)", 0, bad)
    add("SA revision = Brazil + Argentina (all events)", 0,
        int((abs(events.sa_rev - (events.brazil_rev + events.argentina_rev)) > 1e-9).sum()))
    fut_events = events[events.fut_ret.notna()]
    add("no futures return on a roll day", 0, int(fut_events.roll_day.sum()))
    return pd.DataFrame(rows)


def verdict(coverage, q2):
    """The README table."""
    def cell(crop):
        r = q2[(q2.crop == crop) & (q2["sample"] == "main") & (q2.price == "fut")].iloc[0]
        e = q2[(q2.crop == crop) & (q2["sample"] == "main") & (q2.price == "etf")].iloc[0]
        if r.share_against > GO_SHARE and r.p_one_sided < ALPHA:
            result = "GO"
        elif r.share_against <= STOP_SHARE:
            result = "STOP"
        else:
            result = "GREY"
        got = (f"futures {r.against}/{r.n} = {100 * r.share_against:.1f}%, p {r.p_one_sided:.3f}; "
               f"ETF {e.against}/{e.n} = {100 * e.share_against:.1f}%, p {e.p_one_sided:.3f}")
        return result, got
    soy, corn = cell("soy"), cell("corn")
    return pd.DataFrame([
        {"question": "Q1 data", "result": "GO", "got": "see sa0_q1_*"},
        {"question": "Q2 market link, soy", "result": soy[0], "got": soy[1]},
        {"question": "Q2 market link, corn", "result": corn[0], "got": corn[1]},
    ])


def scatter(events, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink_2, grid = "#191919", "#666666", "#e6e6e6"
    style = {False: ("#257de0", "o", "US ending stocks unchanged"), True: ("#d6336c", "^", "US ending stocks changed")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, crop in zip(axes, CROPS):
        e = events[events.main & (events.crop == crop) & (events.sa_rev != 0) & events.fut_ret.notna()]
        for changed, (color, marker, label) in style.items():
            part = e[e.us_changed == changed]
            ax.scatter(part.sa_rev_pct, 100 * part.fut_ret, s=36, color=color, marker=marker, alpha=0.85,
                       edgecolor="white", linewidth=0.8, label=f"{label} (n = {len(part)})")
        ax.axhline(0, color="#bdbdbd", linewidth=0.8)
        ax.axvline(0, color="#bdbdbd", linewidth=0.8)
        hits = int((e.fut_against == True).sum())   # noqa: E712
        ax.set_title(f"{crop}: price moved against the revision in {hits}/{len(e)} = {100 * hits / len(e):.0f}%",
                     loc="left", color=ink, fontsize=11)
        ax.set_xlabel("Brazil + Argentina production revision (% of previous USDA estimate)", color=ink_2)
        ax.set_ylabel(f"{'ZS=F' if crop == 'soy' else 'ZC=F'} report-day return (%)", color=ink_2)
        ax.grid(color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color("#bdbdbd")
        ax.tick_params(colors=ink_2)
        ax.legend(frameon=False, fontsize=9, labelcolor=ink_2)
    fig.suptitle("WASDE South America revisions vs futures, main sample (DEC, FEB-JUL 2010-2026, roll days "
                 "dropped). 'Against' = lower-right and upper-left quadrants.", x=0.01, ha="left", color=ink, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    vintages = pd.read_csv(VINTAGES_FILE)

    checks = q1_checks(vintages)
    coverage = q1_coverage(vintages)
    events = event_table(vintages, "season")
    events_proj = event_table(vintages, "projection")
    q2 = q2_table(events, events_proj)
    counts = q2_sample_counts(events)
    us = us_competitor(events)
    series = revision_series(vintages)
    q3 = q3_table(series, events)
    tests = run_tests(events, series)
    gate = verdict(coverage, q2)

    checks.to_csv("results/sa0_q1_checks.csv", index=False)
    coverage.to_csv("results/sa0_q1_coverage.csv", index=False, float_format="%.4g")
    events.to_csv("results/sa0_events.csv", index=False, float_format="%.6g")
    q2.to_csv("results/sa0_q2.csv", index=False, float_format="%.4g")
    counts.to_csv("results/sa0_q2_sample.csv", index=False, float_format="%.4g")
    us.to_csv("results/sa0_q2_us.csv", index=False, float_format="%.4g")
    q3.to_csv("results/sa0_q3.csv", index=False, float_format="%.4g")
    tests.to_csv("results/sa0_tests.csv", index=False)
    gate.to_csv("results/sa0_verdict.csv", index=False)
    scatter(events, f"{FIGURES}/sa0_scatter.png")

    for name, table in [("Q1 checks", checks), ("Tests", tests), ("Q1 coverage", coverage),
                        ("Q2 sample", counts), ("Q2", q2), ("Q2 US competitor (INFO)", us), ("Q3", q3), ("Verdict", gate)]:
        print(f"\n== {name}\n{table.to_string(index=False, float_format=lambda x: f'{x:.3f}')}")


if __name__ == "__main__":
    main()
