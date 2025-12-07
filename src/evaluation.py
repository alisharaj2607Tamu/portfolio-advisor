# src/evaluation.py

from pathlib import Path
import pandas as pd
import numpy as np

PROC_DIR = Path("data/processed")


def load_df(ticker: str) -> pd.DataFrame:
    df = pd.read_csv(PROC_DIR / f"{ticker}.csv", parse_dates=[0], index_col=0)
    return df


# ------------------------------------------------------------
# PORTFOLIO RETURN
# ------------------------------------------------------------
def compute_portfolio_return(user_portfolio: dict) -> float:
    stocks = user_portfolio.get("stocks", {})
    total_initial = 0.0
    total_final = 0.0

    for ticker, shares in stocks.items():
        try:
            df = load_df(ticker)
        except FileNotFoundError:
            continue

        price_start = float(df["Close"].iloc[0])
        price_end = float(df["Close"].iloc[-1])

        total_initial += price_start * shares
        total_final += price_end * shares

    if total_initial == 0:
        return 0.0

    return (total_final - total_initial) / total_initial


# ------------------------------------------------------------
# MULTI-HORIZON TREND ACCURACY
# ------------------------------------------------------------
def compute_trend_accuracy_multi(ticker: str, horizons: list[int]) -> dict:
    """
    Returns dict: {horizon: accuracy}
    """
    try:
        df = load_df(ticker)
    except FileNotFoundError:
        return {h: None for h in horizons}

    results = {}

    for horizon in horizons:
        if len(df) <= horizon:
            results[horizon] = None
            continue

        correct = 0
        total = 0

        for i in range(len(df) - horizon):
            ma20 = float(df["ma20"].iloc[i])
            ma50 = float(df["ma50"].iloc[i])
            rsi = float(df["rsi"].iloc[i])
            daily_ret = float(df["return"].iloc[i])

            predicted_up = (ma20 > ma50) or (rsi < 30) or (daily_ret > 0)

            future_ret = (df["Close"].iloc[i + horizon] - df["Close"].iloc[i]) / df["Close"].iloc[i]
            actual_up = future_ret > 0

            if predicted_up == actual_up:
                correct += 1
            total += 1

        results[horizon] = correct / total if total > 0 else None

    return results


# ------------------------------------------------------------
# CUMULATIVE RETURNS BASED ON SIGNALS
# ------------------------------------------------------------
def compute_signal_cumulative_returns(ticker: str, horizon: int = 20):
    """
    Simulate following the signal: bullish → long, bearish → no position.
    """
    try:
        df = load_df(ticker)
    except FileNotFoundError:
        return None

    if len(df) < horizon:
        return None

    df = df.copy()
    df["signal"] = 0  # 1 = long, 0 = not long

    for i in range(len(df) - horizon):
        ma20 = df["ma20"].iloc[i]
        ma50 = df["ma50"].iloc[i]
        rsi = df["rsi"].iloc[i]
        daily_ret = df["return"].iloc[i]

        bullish = (ma20 > ma50) or (rsi < 30) or (daily_ret > 0)

        df.at[df.index[i], "signal"] = 1 if bullish else 0

    # Strategy return: signal * daily_return
    df["strategy_return"] = df["signal"] * df["return"]

    df["cumulative_strategy"] = (1 + df["strategy_return"]).cumprod()
    df["cumulative_buy_hold"] = (df["Close"] / df["Close"].iloc[0])

    return df[["cumulative_strategy", "cumulative_buy_hold"]]


# ------------------------------------------------------------
# ROLLING WINDOW ACCURACY
# ------------------------------------------------------------
def compute_rolling_accuracy(ticker: str, horizon: int = 20, window: int = 60):
    """
    Compute rolling accuracy over a fixed window.
    """
    try:
        df = load_df(ticker)
    except FileNotFoundError:
        return None

    if len(df) < horizon + window:
        return None

    acc_list = []

    for start in range(len(df) - horizon - window):
        correct = 0
        total = 0
        for i in range(start, start + window):
            ma20 = df["ma20"].iloc[i]
            ma50 = df["ma50"].iloc[i]
            rsi = df["rsi"].iloc[i]
            daily_ret = df["return"].iloc[i]

            predicted_up = (ma20 > ma50) or (rsi < 30) or (daily_ret > 0)

            future_ret = (df["Close"].iloc[i + horizon] - df["Close"].iloc[i]) / df["Close"].iloc[i]
            actual_up = future_ret > 0

            if predicted_up == actual_up:
                correct += 1
            total += 1

        acc = correct / total if total > 0 else 0
        acc_list.append(acc)

    return acc_list
