from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

PROC_DIR = Path("data/processed")


def load_price_history(ticker: str) -> pd.DataFrame:
    df = pd.read_csv(PROC_DIR / f"{ticker}.csv", parse_dates=[0], index_col=0)
    return df


def plot_price_chart(ticker: str):
    df = load_price_history(ticker)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["Close"],
            mode="lines",
            name=f"{ticker} Close",
        )
    )

    fig.update_layout(
        title=f"{ticker} - Price History",
        xaxis_title="Date",
        yaxis_title="Price",
        template="plotly_white",
    )
    return fig


def plot_indicator_chart(ticker: str):
    df = load_price_history(ticker)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["ma20"],
            mode="lines",
            name="MA20",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["ma50"],
            mode="lines",
            name="MA50",
        )
    )

    fig.update_layout(
        title=f"{ticker} - Moving Averages",
        xaxis_title="Date",
        yaxis_title="Value",
        template="plotly_white",
    )
    return fig


def plot_sector_pie(sector_distribution: dict):
    labels = list(sector_distribution.keys())
    values = list(sector_distribution.values())

    fig = go.Figure(
        data=[
            go.Pie(labels=labels, values=values, hole=0.3)
        ]
    )
    fig.update_layout(
        title="Portfolio Sector Allocation",
        template="plotly_white",
    )
    return fig


def plot_portfolio_value(user_stocks: dict):
    """
    user_stocks: {ticker: share_count}
    """
    total_series = None

    for ticker, shares in user_stocks.items():
        df = load_price_history(ticker)
        value_series = df["Close"] * float(shares)
        total_series = value_series if total_series is None else total_series.add(
            value_series, fill_value=0
        )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=total_series.index,
            y=total_series.values,
            mode="lines",
            name="Portfolio Value",
        )
    )

    fig.update_layout(
        title="Total Portfolio Value Over Time",
        xaxis_title="Date",
        yaxis_title="Value ($)",
        template="plotly_white",
    )
    return fig

import plotly.graph_objects as go


def plot_cumulative_returns(curves):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=curves["cumulative_strategy"],
        mode="lines",
        name="Strategy (Signal Following)"
    ))
    fig.add_trace(go.Scatter(
        y=curves["cumulative_buy_hold"],
        mode="lines",
        name="Buy & Hold"
    ))
    fig.update_layout(title="Cumulative Returns Comparison")
    return fig


def plot_rolling_accuracy(accuracy_list):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=accuracy_list,
        mode="lines",
        name="Rolling Accuracy"
    ))
    fig.update_layout(title="Rolling Accuracy Over Time")
    return fig


def plot_multi_horizon_accuracy_all_stocks(trend_accuracy_multi):
    """
    Create one combined multi-horizon chart per stock.

    trend_accuracy_multi structure:
    {
        "AAPL": {5:0.61, 10:0.64, 20:0.58},
        "MSFT": {5:0.72, 10:0.70, 20:0.67},
        ...
    }
    """

    figs = {}

    for ticker, horizon_dict in trend_accuracy_multi.items():
        if not horizon_dict:
            figs[ticker] = None
            continue

        horizons = list(horizon_dict.keys())
        values = list(horizon_dict.values())

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=horizons,
                y=values,
                mode="lines+markers",
                name=f"{ticker} accuracy",
            )
        )

        fig.update_layout(
            title=f"Trend Accuracy Across Horizons — {ticker}",
            xaxis_title="Horizon (days)",
            yaxis_title="Accuracy",
            yaxis=dict(range=[0, 1]),
        )

        figs[ticker] = fig

    return figs


# ------------------------------------------------------------
# Combined Rolling Accuracy Plot for All Stocks
# ------------------------------------------------------------

def plot_combined_rolling_accuracy(rolling_dict):
    """
    rolling_dict: {ticker: [accuracy_list]}
    Returns a single plotly Figure.
    """
    fig = go.Figure()

    any_data = False

    for ticker, acc_list in rolling_dict.items():
        if acc_list is None or len(acc_list) == 0:
            continue

        any_data = True

        x_axis = list(range(len(acc_list)))

        fig.add_trace(go.Scatter(
            x=x_axis,
            y=acc_list,
            mode="lines",
            name=ticker,
        ))

    if not any_data:
        return None

    fig.update_layout(
        title="Rolling Accuracy Over Time (All Stocks)",
        xaxis_title="Days Since Start of Data",
        yaxis_title="Accuracy (0–1)",
        legend_title="Stock",
        height=500,
    )

    return fig




