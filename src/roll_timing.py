"""Phase 4 Step 1b: when do Yahoo's continuous futures (ZC=F, ZS=F) actually switch contracts?

Corn and soybean contracts stop trading on the business day before the 15th of the contract month
(corn H K N U Z = Mar May Jul Sep Dec; soy F H K N Q U X = Jan Mar May Jul Aug Sep Nov).
Yahoo does not adjust the price when it moves to the next contract, so the switch day's 1-day return
mixes two contracts. The Teucrium ETFs (CORN, SOYB) roll gradually, so on a switch day the futures
return and the ETF return come apart: |futures return - ETF return| spikes.

Finding (2011-2025 corn, 2012-2025 soy, see main and results/06_roll_profile.csv): the gap spikes
(above 3x its window median) at +1 trading day after the last trading day in 68% of corn and 63% of soy
expiries (the typical offset), and on the last trading day itself (offset 0) in 28% / 17%: either Yahoo
switches a day early or the expiring contract parts from the rest on its last day; either way that
day's return is not a clean new-crop return. Every other offset, +2 included, is at the noise level
(1-12%). So the rule takes both days as roll days:

  roll days        = last trading day + 0 and + 1 trading day (ROLL_OFFSETS), every expiry 2003-2026
  roll_in_window() = True if a roll day falls inside an event's return window (previous close -> release
                     close]. The window holds one daily return, so this is: the release day is a roll day.

Trading days come from the futures file itself, so exchange holidays are handled (the "last trading
day" is the last futures date before the 15th).

Run from the repo root:  .venv/bin/python -m src.roll_timing
Writes results/06_roll_expiries.csv (one row per expiry) and results/06_roll_profile.csv (per offset).
"""
import numpy as np
import pandas as pd

FUTURES_FILE = "data/raw/futures.csv"
ETF_FILE = "data/raw/etf.csv"
CONTRACT_MONTHS = {
    "corn": [3, 5, 7, 9, 12],
    "soy": [1, 3, 5, 7, 8, 9, 11],
}
ROLL_OFFSETS = [0, 1]   # trading days after the last trading day that count as roll days
SEARCH = range(-10, 4)     # offsets searched for the spike (days -10 to +3)
SPIKE_FACTOR = 3           # a spike = gap above 3x the median gap of that expiry's search window
FIRST_ETF_YEAR = {"corn": 2011, "soy": 2012}   # first full year of each ETF


def trading_days(crop):
    """Sorted dates with a futures close for this crop."""
    futures = pd.read_csv(FUTURES_FILE, parse_dates=["date"])
    return pd.DatetimeIndex(futures.loc[futures[crop].notna(), "date"]).sort_values()


def last_trading_days(crop, days):
    """Last trading day of every contract in the data: the last futures date before the 15th of each
    contract month (the exchange rule is "business day before the 15th")."""
    expiries = []
    for year in range(days[0].year, days[-1].year + 1):
        for month in CONTRACT_MONTHS[crop]:
            before = days[days < pd.Timestamp(year, month, 15)]
            # Skip months the data does not reach (the series must run past the 15th)
            if len(before) and days[-1] > pd.Timestamp(year, month, 15):
                expiries.append(before[-1])
    return pd.DatetimeIndex(expiries)


def roll_days(crop, days=None):
    """Set of roll days: each last trading day plus ROLL_OFFSETS trading days."""
    if days is None:
        days = trading_days(crop)
    rolls = set()
    for expiry in last_trading_days(crop, days):
        i = days.get_loc(expiry)
        for offset in ROLL_OFFSETS:
            if i + offset < len(days):
                rolls.add(days[i + offset])
    return rolls


def roll_in_window(previous_day, release_day, rolls):
    """True if a roll day d has previous_day < d <= release_day (the return window holds its jump)."""
    previous_day, release_day = pd.Timestamp(previous_day), pd.Timestamp(release_day)
    return any(previous_day < day <= release_day for day in rolls)


def daily_gaps(crop):
    """Futures and ETF 1-day returns on days both have a close, and gap = |futures - ETF| in bp.
    Returns are taken after the join, so both cover the same two closes."""
    futures = pd.read_csv(FUTURES_FILE, parse_dates=["date"]).set_index("date")[crop]
    etf = pd.read_csv(ETF_FILE, parse_dates=["date"]).set_index("date")[crop]
    both = pd.DataFrame({"fut": futures, "etf": etf}).dropna()
    returns = both.pct_change().dropna()
    returns["gap_bp"] = (returns["fut"] - returns["etf"]).abs() * 1e4
    return returns


def expiry_table(crop):
    """One row per expiry from the ETF's first full year to 2025: the gap at every offset in SEARCH and
    the offset of the largest gap. Offsets count days of the joined futures-ETF table."""
    gaps = daily_gaps(crop)
    rows = []
    for expiry in last_trading_days(crop, trading_days(crop)):
        if not FIRST_ETF_YEAR[crop] <= expiry.year <= 2025:
            continue
        i = gaps.index.get_loc(expiry)
        window = gaps["gap_bp"].iloc[i + SEARCH[0]: i + SEARCH[-1] + 1].to_numpy()
        row = {"crop": crop, "expiry": expiry.date(), "max_offset": SEARCH[int(np.argmax(window))],
               "max_gap_bp": window.max(), "window_median_bp": np.median(window)}
        for offset, gap in zip(SEARCH, window):
            row[f"gap_{offset:+d}"] = gap
        rows.append(row)
    return pd.DataFrame(rows)


def offset_profile(expiries):
    """Per crop x offset: how often it holds the largest gap, how often it spikes, its median gap."""
    rows = []
    for crop, g in expiries.groupby("crop"):
        gaps = g[[f"gap_{o:+d}" for o in SEARCH]].to_numpy()
        spikes = gaps > SPIKE_FACTOR * np.median(gaps, axis=1, keepdims=True)
        for j, offset in enumerate(SEARCH):
            rows.append({"crop": crop, "offset": offset, "n_expiries": len(g),
                         "is_max": int((g["max_offset"] == offset).sum()),
                         "spike_share": spikes[:, j].mean(), "median_gap_bp": float(np.median(gaps[:, j]))})
    return pd.DataFrame(rows)


def main():
    """Find the spike offsets, print the profile and save both tables."""
    expiries = pd.concat([expiry_table(crop) for crop in CONTRACT_MONTHS], ignore_index=True)
    profile = offset_profile(expiries)
    expiries.to_csv("results/06_roll_expiries.csv", index=False, float_format="%.4g")
    profile.to_csv("results/06_roll_profile.csv", index=False, float_format="%.4g")
    for crop, g in profile.groupby("crop"):
        print(f"\n{crop}: {g['n_expiries'].iloc[0]} expiries")
        print(g[["offset", "is_max", "spike_share", "median_gap_bp"]].round(2).to_string(index=False))
    # How much of each expiry's largest spike lands inside the rule's days
    inside = expiries["max_offset"].isin(ROLL_OFFSETS)
    print(f"\nlargest gap on a rule day (offset {ROLL_OFFSETS}): {inside.sum()} of {len(expiries)}")


if __name__ == "__main__":
    main()
