"""Phase 4 Step 1a: daily closes of the Teucrium corn and soybean ETFs (CORN, SOYB) from Yahoo (yfinance).

The ETFs hold several futures contracts and roll a little each day, so their 1-day returns have no roll jumps.
That makes them (1) a check on the futures report-day returns and (2) the reference for finding the days
when Yahoo's continuous futures (ZC=F, ZS=F) switch contracts (src/roll_timing.py).
CORN starts in June 2010, SOYB in September 2011.

Output: data/raw/etf.csv with columns date (YYYY-MM-DD), corn, soy (daily Close in USD; empty before launch).
Run from the repo root:  .venv/bin/python -m src.load_etf
"""
import pandas as pd

from src.load_futures import download_close   # Phase 1 helper: raw daily Close, plain dates

OUTPUT = "data/raw/etf.csv"
TICKERS = {"corn": "CORN", "soy": "SOYB"}


def download_all():
    """Both ETFs side by side: date, corn, soy. A day missing in one ETF is an empty cell."""
    columns = {}
    for crop, ticker in TICKERS.items():
        columns[crop] = download_close(ticker)
        print(f"{ticker}: {len(columns[crop])} days, first {columns[crop].index[0].date()}")
    table = pd.DataFrame(columns)
    table.index.name = "date"
    return table.reset_index()


def check_etf(table):
    """Row counts, gaps and the biggest daily moves (a split or a bad tick would show up there)."""
    print("rows:", len(table), "| first:", table["date"].iloc[0], "| last:", table["date"].iloc[-1])
    print("duplicate dates:", table["date"].duplicated().sum())
    for crop in TICKERS:
        change = table[crop].dropna().pct_change()
        big = table.loc[change[change.abs() > 0.08].index, "date"]
        print(f"{crop} ETF: {table[crop].notna().sum()} closes, days with a move above 8%: {list(big)}")


def main():
    """Download, save, check."""
    table = download_all()
    table["date"] = table["date"].dt.strftime("%Y-%m-%d")
    table.to_csv(OUTPUT, index=False)
    print(f"saved {len(table)} rows to {OUTPUT}")
    check_etf(table)


if __name__ == "__main__":
    main()
