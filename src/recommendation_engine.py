from pathlib import Path

import numpy as np
import pandas as pd

PROC_DIR = Path("data/processed")

# Candidate universe for recommendations.
CANDIDATE_TICKERS = ["AAPL", "MSFT", "NVDA", "GOOG", "AMZN"]


def _load_ticker_df(ticker: str) -> pd.DataFrame | None:
    path = PROC_DIR / f"{ticker}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=[0], index_col=0)


def _score_ticker(df: pd.DataFrame) -> tuple[int, dict]:
    """
    Very simple rule-based scoring:
    +1 if MA20 > MA50 (uptrend)
    +1 if 20d_return > 0
    +1 if 40 <= RSI <= 60 (healthy zone)
    +1 if RSI < 30 (oversold, possible value)
    +1 if volatility is in lower half of universe (computed later, so here we just
       leave it, will be normalized externally if needed).

    For now we compute a raw score 0–4 and return the summary stats
    for use in the dashboard and LLM.
    """
    latest_price = float(df["Close"].iloc[-1])
    r20 = float(df["return"].tail(20).mean())
    vol = float(df["volatility"].iloc[-1])
    rsi = float(df["rsi"].iloc[-1])
    ma_trend = float(df["ma20"].iloc[-1] - df["ma50"].iloc[-1])

    score = 0
    if ma_trend > 0:
        score += 1
    if r20 > 0:
        score += 1
    if 40 <= rsi <= 60:
        score += 1
    if rsi < 30:
        score += 1  # value / oversold signal

    summary = {
        "latest_price": latest_price,
        "20d_return": r20,
        "volatility": vol,
        "rsi": rsi,
        "ma_trend": ma_trend,
    }
    return score, summary


def recommend_stocks(user_portfolio: dict, top_k: int = 5) -> list[dict]:
    """
    Generate a ranked list of recommended tickers with simple scores.
    Does NOT execute trades, just surfaces candidates.

    Output example:
    [
      {
        "ticker": "NVDA",
        "score": 4,
        "latest_price": 180.1,
        "20d_return": 0.0023,
        "volatility": 0.03,
        "rsi": 45.2,
        "ma_trend": 5.1,
        "sentiment": "Neutral"
      },
      ...
    ]
    """
    # Include user holdings + candidate universe
    universe = set(CANDIDATE_TICKERS) | set(user_portfolio.get("stocks", {}).keys())

    results: list[dict] = []
    for ticker in sorted(universe):
        df = _load_ticker_df(ticker)
        if df is None:
            continue
        score, summary = _score_ticker(df)

        rec = {
            "ticker": ticker,
            "score": int(score),
            **summary,
            # Placeholder sentiment – can be upgraded to real NLP later.
            "sentiment": "Neutral",
        }
        results.append(rec)

    # Sort by score (desc), then by ticker symbol
    results.sort(key=lambda r: (-r["score"], r["ticker"]))
    return results[:top_k]
