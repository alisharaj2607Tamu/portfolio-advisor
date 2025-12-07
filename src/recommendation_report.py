# src/recommendation_report.py

import numpy as np

from src.portfolio_analysis import analyze_portfolio, load_user_portfolio
from src.sector_analysis import build_sector_breakdown
from src.recommendation_engine import recommend_stocks
from src.evaluation import (
    compute_portfolio_return,
    compute_trend_accuracy_multi,
    compute_signal_cumulative_returns,
    compute_rolling_accuracy,
)


def convert_np(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: convert_np(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [convert_np(x) for x in obj]
    return obj


def build_final_report(top_k: int = 5, horizons: list[int] = [5, 10, 20]):
    user_portfolio = load_user_portfolio()
    portfolio_stats = analyze_portfolio(user_portfolio)
    sector_stats = build_sector_breakdown(user_portfolio)

    recommendations = recommend_stocks(user_portfolio, top_k=top_k)

    # ------------------------------------------------------------
    # QUANTITATIVE EVALUATION
    # ------------------------------------------------------------
    portfolio_return = compute_portfolio_return(user_portfolio)

    # Multi-horizon trend accuracy
    trend_accuracy = {
        ticker: compute_trend_accuracy_multi(ticker, horizons)
        for ticker in user_portfolio["stocks"].keys()
    }

    # ------------------------------------------------------------
    # FIXED CUMULATIVE RETURNS SECTION
    # ------------------------------------------------------------
    raw_cum = {
        ticker: compute_signal_cumulative_returns(ticker)
        for ticker in user_portfolio["stocks"].keys()
    }

    cumulative_returns = {}

    for ticker, df in raw_cum.items():
        if df is None:
            cumulative_returns[ticker] = None
            continue

        cumulative_returns[ticker] = {
            "strategy": df["cumulative_strategy"].tolist(),
            "buy_hold": df["cumulative_buy_hold"].tolist(),
        }

    # ------------------------------------------------------------
    # Rolling accuracy
    # ------------------------------------------------------------
    rolling_accuracy = {
        ticker: compute_rolling_accuracy(ticker)
        for ticker in user_portfolio["stocks"].keys()
    }

    # Add UI parameter
    user_portfolio["top_k"] = top_k

    # ------------------------------------------------------------
    # FINAL REPORT
    # ------------------------------------------------------------
    report = {
        "portfolio": portfolio_stats,
        "sector_distribution": sector_stats,
        "recommendations": recommendations,
        "user_profile": user_portfolio,
        "evaluation": {
            "portfolio_return": portfolio_return,
            "trend_accuracy_multi": trend_accuracy,
            "cumulative_returns": cumulative_returns,  # FIXED
            "rolling_accuracy": rolling_accuracy,
        },
    }

    return convert_np(report)
