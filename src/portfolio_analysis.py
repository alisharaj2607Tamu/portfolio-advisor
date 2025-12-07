import json
from pathlib import Path

import numpy as np
import pandas as pd

PROC_DIR = Path("data/processed")
USER_DIR = Path("data/user")


def load_user_portfolio() -> dict:
    """
    Load the current user's portfolio description.

    Expected format of data/user/portfolio.json:

    {
      "name": "Some Investor",
      "risk_preference": "medium",
      "budget": 1000,
      "sector_preferences": ["technology"],
      "explanation_level": "intermediate",
      "stocks": {
        "AAPL": 10,
        "MSFT": 5
      }
    }
    """
    path = USER_DIR / "portfolio.json"
    if not path.exists():
        raise FileNotFoundError(f"User portfolio not found at {path}")
    with open(path, "r") as f:
        return json.load(f)


def load_processed_data(tickers):
    """
    Load processed OHLCV + indicator data for each ticker.
    Assumes data/processed/{TICKER}.csv exists and has columns:
    Close, return, volatility, ma20, ma50, rsi
    """
    dfs: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        path = PROC_DIR / f"{ticker}.csv"
        if path.exists():
            df = pd.read_csv(path, parse_dates=[0], index_col=0)
            dfs[ticker] = df
    return dfs


def compute_basic_stats(df: pd.DataFrame) -> dict:
    """
    Compute summary indicators for a ticker.
    """
    stats = {
        "latest_price": float(df["Close"].iloc[-1]),
        "20d_return": float(df["return"].tail(20).mean()),
        "volatility": float(df["volatility"].iloc[-1]),
        "rsi": float(df["rsi"].iloc[-1]),
        "ma_trend": float(df["ma20"].iloc[-1] - df["ma50"].iloc[-1]),
    }
    return stats


def analyze_portfolio(user_portfolio: dict) -> dict:
    """
    For each ticker in the user's portfolio, compute basic stats.
    """
    tickers = list(user_portfolio["stocks"].keys())
    dfs = load_processed_data(tickers)

    report: dict[str, dict] = {}
    for ticker, df in dfs.items():
        report[ticker] = compute_basic_stats(df)

    return report
