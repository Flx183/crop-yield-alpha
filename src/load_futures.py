"""Step 5: daily corn and soybean futures closes from Yahoo Finance (yfinance).

ZC=F and ZS=F are Yahoo's continuous front-month contracts, priced in US cents per bushel.
Yahoo rolls to the next contract without adjusting, so a roll day can show a jump that is not a real move.
Output: data/raw/futures.csv with columns date (YYYY-MM-DD), corn, soy (daily Close).

Run from the repo root:  .venv/bin/python -m src.load_futures
"""
import pandas as pd
import yfinance as yf

START = "2003-01-01"
OUTPUT = "data/raw/futures.csv"
TICKERS = {"corn": "ZC=F", "soy": "ZS=F"}


def download_close(ticker):
    """Daily Close of one ticker from START, indexed by plain date (no time zone)."""
    # auto_adjust=False: keep the raw Close (futures have no dividends or splits to adjust for anyway)
    history = yf.Ticker(ticker).history(start=START, interval="1d", auto_adjust=False)
    if history.empty:
        raise RuntimeError(f"yfinance returned no data for {ticker}")
    close = history["Close"]
    # Yahoo stamps each day at midnight New York time. Drop the time zone so one row = one trading day.
    close.index = close.index.tz_localize(None).normalize()
    return close


def download_all():
    """Both tickers side by side: date, corn, soy."""
    columns = {}
    for crop, ticker in TICKERS.items():
        columns[crop] = download_close(ticker)
        print(f"{ticker}: {len(columns[crop])} days")
    # Building the table from both series keeps every date that either market has;
    # a day missing in one market shows up as an empty cell.
    table = pd.DataFrame(columns)
    table.index.name = "date"
    return table.reset_index()


def check_futures(table):
    """Step 5 checks, printed for the report."""
    dates = pd.to_datetime(table["date"])
    print("first date:", table["date"].iloc[0], "| last date:", table["date"].iloc[-1], "| rows:", len(table))
    print("duplicate dates:", table["date"].duplicated().sum(), "| weekend dates:", (dates.dt.day_of_week >= 5).sum())
    print("empty cells: corn", table["corn"].isna().sum(), "| soy", table["soy"].isna().sum())

    for crop in TICKERS:
        low = table.loc[table[crop].idxmin()]
        high = table.loc[table[crop].idxmax()]
        print(f"{crop} range (cents/bu): {low[crop]:.2f} on {low['date']} to {high[crop]:.2f} on {high['date']}")

    # 2012 drought: prices should jump from early June to a July-August peak
    year_2012 = table[dates.dt.year == 2012]
    june_start = year_2012[year_2012["date"] <= "2012-06-15"]
    summer = year_2012[(year_2012["date"] >= "2012-07-01") & (year_2012["date"] <= "2012-08-31")]
    for crop in TICKERS:
        peak = summer.loc[summer[crop].idxmax()]
        before = june_start[crop].iloc[-1]
        print(f"2012 {crop}: {before:.2f} on {june_start['date'].iloc[-1]} -> peak {peak[crop]:.2f} "
              f"on {peak['date']} ({peak[crop] / before - 1:+.0%})")

    # Biggest one-day moves: roll days or bad ticks would show up here
    for crop in TICKERS:
        change = table[crop].pct_change()
        big = table.loc[change.abs() > 0.10, "date"]
        print(f"{crop} days with a move above 10%: {len(big)} {list(big)}")


def main():
    """Download, save, check."""
    table = download_all()
    table["date"] = table["date"].dt.strftime("%Y-%m-%d")   # plain dates in the CSV
    table.to_csv(OUTPUT, index=False)
    print(f"saved {len(table)} rows to {OUTPUT}\n")
    check_futures(table)


if __name__ == "__main__":
    main()
