import yfinance as yf
import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw")

# ------------------------------------------------------------
# PREDEFINED STOCK UNIVERSES (Choose what you want)
# ------------------------------------------------------------
SP500_TECH = [
    "AAPL", "MSFT", "GOOG", "AMZN", "NVDA", "META", "TSLA", "AVGO",
    "ADBE", "CSCO", "ORCL", "CRM", "INTC", "AMD", "QCOM",
]

BLUE_CHIPS = [
    "JNJ", "PG", "KO", "PEP", "WMT", "HD", "MCD", "VZ", "PFE", "CVX",
]

BANKS = [
    "JPM", "BAC", "C", "GS", "MS", "WFC",
]

ENERGY = [
    "XOM", "CVX", "COP", "SLB",
]

DEFAULT_UNIVERSE = sorted(set(SP500_TECH + BLUE_CHIPS + BANKS + ENERGY))


# ------------------------------------------------------------
# DOWNLOAD FUNCTION
# ------------------------------------------------------------
def download_stock_data(
    tickers,
    period="15y",
    interval="1d",
    ignore_existing=False
):
    """
    Downloads historical price data for a list of tickers from Yahoo Finance.

    tickers: list of ticker symbols
    ignore_existing: skip files that already exist in data/raw/
    """

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    all_data = {}

    for ticker in tickers:
        csv_path = RAW_DIR / f"{ticker}.csv"

        # Skip if data already exists
        if csv_path.exists() and not ignore_existing:
            print(f"[Skip] {ticker} already exists.")
            continue

        print(f"[Download] {ticker} ...")

        try:
            df = yf.download(ticker, period=period, interval=interval)

            if df.empty:
                print(f"[Warning] No data for {ticker}. Skipped.")
                continue

            df.to_csv(csv_path)
            all_data[ticker] = df

        except Exception as e:
            print(f"[Error] Failed to download {ticker}: {e}")

    return all_data


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
if __name__ == "__main__":
    print("Downloading full default universe of stocks...")

    data = download_stock_data(
        DEFAULT_UNIVERSE,
        period="10y",      # MUCH better for trend evaluation
        interval="1d",
        ignore_existing=False,
    )

    print("\nDownload Complete!")
    print(f"Tickers downloaded: {list(data.keys())}")
