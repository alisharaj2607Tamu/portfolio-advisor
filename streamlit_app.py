# streamlit_app.py

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.llm_reasoner import generate_recommendation
from src.recommendation_report import build_final_report
from src.visualizations import (
    plot_indicator_chart,
    plot_portfolio_value,
    plot_price_chart,
    plot_sector_pie,
    plot_cumulative_returns,
    plot_rolling_accuracy,
    plot_multi_horizon_accuracy_all_stocks,
    plot_combined_rolling_accuracy,
)

from pathlib import Path

def get_all_available_tickers():
    processed_dir = Path("data/processed")
    tickers = []

    for file in processed_dir.glob("*.csv"):
        ticker = file.stem   # filename without .csv
        tickers.append(ticker)

    return sorted(tickers)


# ------------------------------------------------------------
# Helpers for JSON-safe LLM context
# ------------------------------------------------------------
def safe_json(obj):
    """Recursively convert numpy / pandas / complex types into JSON-safe values."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    if isinstance(obj, pd.Series):
        return obj.to_list()
    if isinstance(obj, dict):
        return {k: safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [safe_json(x) for x in obj]
    return obj


# ------------------------------------------------------------
# LLM helper functions
# ------------------------------------------------------------
def ask_llm_why(report, ticker):
    """Explain why a particular stock was recommended."""
    mini_prompt = (
        "Explain in simple terms WHY this stock was recommended, "
        "based ONLY on the following structured data. "
        "Return plain text only (no JSON). "
        f"\n\nTICKER: {ticker}\n"
        f"\nPortfolio Analysis:\n{json.dumps(report['portfolio'], indent=2)}"
        f"\nRecommendations:\n{json.dumps(report['recommendations'], indent=2)}"
    )

    from src.llm_reasoner import client, MODEL_NAME

    resp = client.messages.create(
        model=MODEL_NAME,
        max_tokens=400,
        temperature=0.4,
        messages=[{"role": "user", "content": mini_prompt}],
    )

    return resp.content[0].text


def ask_llm_anything(report, user_profile, question: str) -> str:
    """
    Compact, token-safe Q&A function.
    Reduces the JSON context to only high-level summaries.
    """

    from src.llm_reasoner import client, MODEL_NAME

    portfolio = report.get("portfolio", {})
    evaluation = report.get("evaluation", {})
    recommendations = report.get("recommendations", [])

    # ---- Summaries instead of full data ----
    # Portfolio summary (only tickers + 3 key indicators)
    compact_portfolio = {
        t: {
            "latest_price": v.get("latest_price"),
            "20d_return": v.get("20d_return"),
            "volatility": v.get("volatility"),
            "rsi": v.get("rsi"),
        }
        for t, v in portfolio.items()
    }

    # Trend accuracy summary (averages per stock)
    trend_multi = evaluation.get("trend_accuracy_multi", {})
    compact_trend = {
        t: {
            "avg_accuracy": (
                sum([x for x in acc.values() if isinstance(x, (int, float))])
                / max(1, len([x for x in acc.values() if isinstance(x, (int, float))]))
            )
        }
        for t, acc in trend_multi.items()
    }

    # Cumulative returns summary (only final values)
    cumulative = evaluation.get("cumulative_returns", {})
    compact_cumulative = {
        t: {
            "final_strategy_return": curves["strategy"][-1] if curves and curves.get("strategy") else None,
            "final_buy_hold_return": curves["buy_hold"][-1] if curves and curves.get("buy_hold") else None,
        }
        for t, curves in cumulative.items()
    }

    # Rolling accuracy (just averages)
    rolling = evaluation.get("rolling_accuracy", {})
    compact_rolling = {
        t: (sum(v)/len(v) if v else None)
        for t, v in rolling.items()
    }

    # Recommendations summary
    compact_recs = [
        {"ticker": r["ticker"], "score": r["score"]}
        for r in recommendations
    ]

    compact_context = {
        "portfolio_summary": compact_portfolio,
        "recommendation_scores": compact_recs,
        "trend_accuracy_avg": compact_trend,
        "cumulative_returns_final": compact_cumulative,
        "rolling_accuracy_avg": compact_rolling,
        "user_profile": {
            "budget": user_profile.get("budget"),
            "risk_preference": user_profile.get("risk_preference"),
            "sector_preferences": user_profile.get("sector_preferences"),
        },
    }

    prompt = (
        "You are a financial assistant LLM. Answer the user's question ONLY using "
        "the structured summary below. Do NOT hallucinate values or invent metrics.\n\n"
        f"SUMMARY DATA:\n{json.dumps(compact_context, indent=2)}\n\n"
        f"USER QUESTION:\n{question}\n\n"
        "Provide a clear and concise answer."
    )

    resp = client.messages.create(
        model=MODEL_NAME,
        max_tokens=400,
        temperature=0.4,
        messages=[{"role": "user", "content": prompt}],
    )

    return resp.content[0].text



def ask_llm_compare(report, user_profile, ticker1: str, ticker2: str) -> str:
    """Compact comparison prompt with token-safe structure."""

    from src.llm_reasoner import client, MODEL_NAME

    portfolio = report.get("portfolio", {})
    evaluation = report.get("evaluation", {})
    trend_multi = evaluation.get("trend_accuracy_multi", {})
    cumulative = evaluation.get("cumulative_returns", {})
    rolling = evaluation.get("rolling_accuracy", {})

    def summarize_stock(ticker):
        stats = portfolio.get(ticker, {})

        # Trend accuracy summary (not full dict)
        tacc = trend_multi.get(ticker, {})
        avg_tacc = (
            sum([x for x in tacc.values() if isinstance(x, (float, int))]) /
            max(1, len([x for x in tacc.values() if isinstance(x, (float, int))]))
        ) if tacc else None

        # Cumulative returns summary
        cum = cumulative.get(ticker)
        if cum and isinstance(cum, dict):
            strategy_final = cum["strategy"][-1] if cum["strategy"] else None
            buyhold_final = cum["buy_hold"][-1] if cum["buy_hold"] else None
        else:
            strategy_final = None
            buyhold_final = None

        # Rolling accuracy summary
        roll = rolling.get(ticker)
        avg_roll = (
            sum(roll) / len(roll)
        ) if roll else None

        return {
            "indicator_stats": stats,
            "avg_trend_accuracy": avg_tacc,
            "final_strategy_return": strategy_final,
            "final_buyhold_return": buyhold_final,
            "avg_rolling_accuracy": avg_roll,
        }

    compact_context = {
        "ticker1": summarize_stock(ticker1),
        "ticker2": summarize_stock(ticker2),
        "user_profile": {
            "budget": user_profile.get("budget"),
            "risk_preference": user_profile.get("risk_preference"),
            "sector_preferences": user_profile.get("sector_preferences"),
        },
    }

    prompt = (
        "You are an expert financial advisor. Compare these two stocks BY USING ONLY "
        "the provided structured metrics. Do NOT infer or hallucinate values.\n\n"
        "For each stock, compare:\n"
        "- Risk (volatility, average trend accuracy, rolling accuracy)\n"
        "- Fit with user budget\n"
        "- Fit with user sector preferences\n"
        "- Technical indicators (RSI, moving averages, 20d return)\n"
        "- Strategy vs buy & hold performance (final cumulative values)\n\n"
        "Then produce a short conclusion recommending one for this specific user.\n\n"
        f"STRUCTURED DATA:\n{json.dumps(compact_context, indent=2)}\n\n"
        "Now provide the comparison in clear, concise paragraphs."
    )

    resp = client.messages.create(
        model=MODEL_NAME,
        max_tokens=500,
        temperature=0.3,
        messages=[{"role": "user", "content": prompt}],
    )

    return resp.content[0].text


def ask_llm_score_explanation(report, ticker, score):
    """Explain how the score was computed without sending huge data."""

    from src.llm_reasoner import client, MODEL_NAME

    # Extract ONLY the needed information
    recommendations = report.get("recommendations", [])
    portfolio = report.get("portfolio", {})

    # Get this specific stock's stats
    ticker_stats = portfolio.get(ticker, {})

    # Build a minimal context to avoid token explosion
    context = {
        "ticker": ticker,
        "score": score,
        "ticker_stats": ticker_stats,
        "other_scores": {
            rec["ticker"]: rec["score"]
            for rec in recommendations
            if rec["ticker"] != ticker
        },
    }

    prompt = (
        "You are a financial model interpretation assistant.\n\n"
        "Explain how the system computed the score for this stock.\n"
        "Use ONLY the structured data below. DO NOT hallucinate metrics not present.\n"
        "Explain which indicators contributed to this score.\n"
        "Keep the answer short and focused.\n\n"
        f"STRUCTURED DATA:\n{json.dumps(context, indent=2)}\n\n"
        "Now explain in simple terms why this score was assigned."
    )

    resp = client.messages.create(
        model=MODEL_NAME,
        max_tokens=300,
        temperature=0.2,
        messages=[{"role": "user", "content": prompt}],
    )

    return resp.content[0].text




# ------------------------------------------------------------
# Streamlit config & sidebar
# ------------------------------------------------------------
st.set_page_config(page_title="Portfolio Advisor", layout="wide")

st.sidebar.title("Portfolio Advisor Settings")

top_k = st.sidebar.slider(
    "Number of Recommendations",
    min_value=1,
    max_value=10,
    value=5,
    step=1,
)

user_budget = st.sidebar.slider(
    "Adjust Budget",
    min_value=200,
    max_value=5000,
    value=1000,
    step=100,
)

explanation_mode = st.sidebar.selectbox(
    "Explanation Style",
    ["Beginner", "Technical", "Concise", "Detailed"],
)

horizons = st.sidebar.multiselect(
    "Prediction Horizons (days into future)",
    options=[5, 10, 20, 30, 60],
    default=[5, 10, 20],
)

run_button = st.sidebar.button("Generate Recommendation")


# ------------------------------------------------------------
# Title
# ------------------------------------------------------------
st.title("📈 Personalized Portfolio Advisor")
st.write(
    "This dashboard analyzes your portfolio and generates LLM-driven investment "
    "recommendations based on quantitative indicators and your preferences."
)


# ============================================================
# SECTION 0 — VIEW / EDIT portfolio.json (JSON editor)
# ============================================================
st.header("🧾 User Portfolio (Edit JSON)")

portfolio_path = Path("data/user/portfolio.json")

# Initialize editor text in session_state
if "portfolio_text" not in st.session_state:
    try:
        st.session_state["portfolio_text"] = portfolio_path.read_text()
    except FileNotFoundError:
        # minimal default skeleton if file missing
        default_portfolio = {
            "stocks": {"AAPL": 10},
            "budget": 1000,
            "risk_preference": "medium",
            "sector_preferences": ["technology"],
        }
        st.session_state["portfolio_text"] = json.dumps(default_portfolio, indent=2)

with st.expander("View / Edit portfolio.json", expanded=False):
    edited_text = st.text_area(
        "Edit your portfolio JSON and click **Save Portfolio** to apply changes.",
        value=st.session_state["portfolio_text"],
        height=260,
        key="portfolio_editor",
    )

    col_save, col_reload = st.columns(2)
    with col_save:
        if st.button("💾 Save Portfolio", key="save_portfolio"):
            try:
                parsed = json.loads(edited_text)

                if "stocks" not in parsed or not isinstance(parsed["stocks"], dict):
                    st.error("JSON must contain a 'stocks' object mapping tickers to quantities.")
                else:
                    # Write back to file
                    portfolio_path.write_text(json.dumps(parsed, indent=2))
                    st.session_state["portfolio_text"] = edited_text
                    st.success("Portfolio saved. Dashboard updated with new holdings.")
            except json.JSONDecodeError as e:
                st.error(f"Invalid JSON: {e}")

    with col_reload:
        if st.button("⟳ Reload from File", key="reload_portfolio"):
            try:
                st.session_state["portfolio_text"] = portfolio_path.read_text()
                st.success("Reloaded portfolio.json from disk.")
                st.experimental_rerun()
            except FileNotFoundError:
                st.error("portfolio.json not found on disk.")


# ============================================================
# Load structured report (uses the latest portfolio.json)
# ============================================================
report = build_final_report(top_k=top_k, horizons=horizons)
portfolio = report["portfolio"]
recommendations = report["recommendations"]
user_profile_base = report["user_profile"]
evaluation = report.get("evaluation", {})


# ============================================================
# SECTION 1 — PORTFOLIO OVERVIEW
# ============================================================
st.header("Your Portfolio Overview")

cols = st.columns(len(portfolio) or 1)

for idx, (ticker, stats) in enumerate(portfolio.items()):
    with cols[idx]:
        st.subheader(ticker)
        st.metric("Latest Price", f"{stats['latest_price']:.2f}")
        st.metric("20D Return", f"{stats['20d_return']:.4f}")
        st.metric("Volatility", f"{stats['volatility']:.4f}")
        st.metric("RSI", f"{stats['rsi']:.2f}")

        st.plotly_chart(
            plot_price_chart(ticker),
            width="stretch",
            key=f"portfolio_price_{ticker}",
        )
        st.plotly_chart(
            plot_indicator_chart(ticker),
            width="stretch",
            key=f"portfolio_indicator_{ticker}",
        )

st.subheader("Sector Allocation")
st.plotly_chart(
    plot_sector_pie(report["sector_distribution"]),
    width="stretch",
    key="sector_pie",
)

st.subheader("Total Portfolio Value Over Time")
st.plotly_chart(
    plot_portfolio_value(user_profile_base["stocks"]),
    width="stretch",
    key="portfolio_value",
)

with st.expander("Show Raw Portfolio Data"):
    st.json(portfolio)

# ============================================================
# SECTION 2 — ADVANCED MODEL EVALUATION
# ============================================================
st.header("🔬 Advanced Model Evaluation")

if evaluation:
    # -------------------------------
    # Portfolio Return
    # -------------------------------
    portfolio_ret = evaluation.get("portfolio_return", 0.0)
    st.subheader("Historical Portfolio Return (Return on user's portfolio from start of data)")
    st.metric("Return", f"{portfolio_ret * 100:.2f}%")

    # -------------------------------
    # Multi-Horizon Trend Accuracy — One Graph per Stock
    # -------------------------------
    st.subheader("📈 Multi-Horizon Trend Accuracy (All Horizons in One Graph per Stock)")

    trend_multi = evaluation.get("trend_accuracy_multi", {})

    if not trend_multi:
        st.write("No trend accuracy data available.")
    else:
        figs = plot_multi_horizon_accuracy_all_stocks(trend_multi)

        cols = st.columns(2)
        i = 0
        for ticker, fig in figs.items():
            with cols[i % 2]:
                st.write(f"### {ticker}")
                if fig:
                    st.plotly_chart(fig, use_container_width=True, key=f"mh_stock_{ticker}")
                else:
                    st.write("Not enough data.")
            i += 1

    # ========================================================
    # CUMULATIVE RETURNS — STRATEGY VS BUY & HOLD
    # ========================================================
    st.subheader("📊 Cumulative Returns — Strategy vs Buy & Hold")

    st.write(
        "This chart compares your model’s trend-following strategy against a simple "
        "**buy-and-hold baseline**. It shows how each approach grows $1 invested on the "
        "first day."
    )

    cums = evaluation.get("cumulative_returns", {})

    # Build combined plot for ALL stocks
    import plotly.graph_objects as go

    combined_fig = go.Figure()
    any_data = False

    for ticker, curves in cums.items():
        if curves is None or curves.get("buy_hold") is None:
            continue

        any_data = True

        # X-axis = time index
        x_axis = list(range(len(curves["buy_hold"])))

        # -----------------------
        # Buy & Hold curve
        # -----------------------
        combined_fig.add_trace(go.Scatter(
            x=x_axis,
            y=curves["buy_hold"],
            mode="lines",
            name=f"{ticker} – Buy & Hold",
            line=dict(dash="dash")
        ))

        # -----------------------
        # Strategy curve
        # -----------------------
        combined_fig.add_trace(go.Scatter(
            x=x_axis,
            y=curves["strategy"],
            mode="lines",
            name=f"{ticker} – Strategy",
        ))

    if any_data:
        combined_fig.update_layout(
            title="Combined Cumulative Returns for All Stocks",
            xaxis_title="Days Since Start of Data",
            yaxis_title="Growth of $1 (Cumulative Return)",
            legend_title="Stock / Strategy",
            height=600,
        )
        st.plotly_chart(combined_fig, use_container_width=True)
    else:
        st.write("Not enough data to compute cumulative returns.")

    # # ========================================================
    # # INDIVIDUAL STOCK PLOTS (Optional to keep)
    # # ========================================================
    # st.write("### Individual Stock Return Curves")

    # for ticker, curves in cums.items():
    #     st.write(f"**{ticker}**")
    #     if curves is None:
    #         st.write("Not enough data.")
    #         continue
    #     st.plotly_chart(
    #         plot_cumulative_returns(curves),
    #         use_container_width=True,
    #         key=f"cum_{ticker}",
    #     )

    # -------------------------------
    # Rolling Accuracy
    # -------------------------------
    st.subheader("📉 Rolling Accuracy Over Time (window=60)")

    rolls = evaluation.get("rolling_accuracy", {})

    # ---- Combined Graph ----
    combined_roll_fig = plot_combined_rolling_accuracy(rolls)
    if combined_roll_fig:
        st.plotly_chart(combined_roll_fig, use_container_width=True, key="combined_roll_accuracy")
    else:
        st.write("Not enough data to plot combined rolling accuracy.")

    # ---- Individual Graphs ----
    # st.write("### Individual Rolling Accuracy (per stock)")
    # for ticker, rlist in rolls.items():
    #     if rlist is None:
    #         st.write(f"**{ticker}**: Not enough data.")
    #         continue
    #     st.plotly_chart(
    #         plot_rolling_accuracy(rlist),
    #         use_container_width=True,
    #         key=f"roll_{ticker}",
    #     )


else:
    st.write("No evaluation metrics available.")



# ============================================================
# SECTION 3 — MODEL RECOMMENDATIONS
# ============================================================
st.header("Top Model-Based Recommendations")

for rec in recommendations:
    ticker = rec["ticker"]
    st.subheader(f"{ticker} — Score: {rec['score']}")
    st.write(f"Latest Price: {rec['latest_price']:.2f}")
    st.write(f"Sentiment: {rec.get('sentiment', 'Neutral')}")

    # NEW BUTTON: Explain Score
    if st.button(f"How is {ticker}'s score calculated?", key=f"score_explain_{ticker}"):
        with st.spinner(f"Explaining how {ticker}'s score was computed..."):
            score_explanation = ask_llm_score_explanation(report, ticker, rec['score'])
        st.write(score_explanation)

    if st.button(f"Why {ticker}?", key=f"why_{ticker}"):
        with st.spinner(f"Analyzing why {ticker} was recommended..."):
            explanation = ask_llm_why(report, ticker)
        st.write(explanation)

    st.plotly_chart(
        plot_price_chart(ticker),
        width="stretch",
        key=f"rec_price_{ticker}",
    )


# ============================================================
# SECTION 4 — GLOBAL LLM RECOMMENDATION
# ============================================================
if run_button:
    st.header("🤖 LLM Recommendation")

    with st.spinner("Your LLM Agent is analyzing your portfolio..."):
        user_profile = dict(user_profile_base)
        user_profile["budget"] = user_budget
        user_profile["explanation_mode"] = explanation_mode

        llm_out = generate_recommendation(report, user_profile)

    st.session_state["llm_output"] = llm_out

if "llm_output" in st.session_state:
    llm_out = st.session_state["llm_output"]

    st.header("🤖 LLM Recommendation")

    st.subheader("Summary")
    st.write(llm_out["summary"])

    st.subheader("Rationale")
    for line in llm_out["rationale"].split("\n"):
        if line.strip():
            st.write("• " + line.strip())

    st.subheader("Suggested Allocations")
    st.json(llm_out["allocations"])

    st.subheader("Confidence")
    st.write(f"{llm_out['confidence']}%")

    with st.expander("Show Raw LLM JSON"):
        st.json(llm_out)


# ============================================================
# SECTION 5 — ASK Your LLM Agent ANYTHING
# ============================================================
st.header("🔍 Ask Your LLM Agent Anything About Your Portfolio or Metrics")

qa_question = st.text_area(
    "Ask a question about your portfolio, model behavior, or metrics "
    "(e.g., 'Is my portfolio too risky?', 'Explain rolling accuracy', "
    "'What does RSI mean?'):",
    key="qa_question",
)

if st.button("Ask Your LLM Agent", key="ask_Your LLM Agent_anything"):
    if qa_question.strip():
        with st.spinner("Your LLM Agent is thinking..."):
            qa_profile = dict(user_profile_base)
            qa_profile["budget"] = user_budget
            qa_profile["explanation_mode"] = explanation_mode

            answer = ask_llm_anything(report, qa_profile, qa_question)
        st.session_state["qa_answer"] = answer
    else:
        st.warning("Please enter a question before asking Your LLM Agent.")

if "qa_answer" in st.session_state:
    st.subheader("Your LLM Agent's Answer")
    st.write(st.session_state["qa_answer"])


# ============================================================
# SECTION 6 — TWO-STOCK COMPARISON MODE
# ============================================================
st.header("📊 Compare Two Stocks with Your LLM Agent")

available_tickers = get_all_available_tickers()

if available_tickers:
    col1, col2 = st.columns(2)
    with col1:
        comp_ticker1 = st.selectbox(
            "First stock",
            options=available_tickers,
            key="compare_t1",
        )
    with col2:
        comp_ticker2 = st.selectbox(
            "Second stock",
            options=available_tickers,
            key="compare_t2",
        )

    if st.button("Compare Stocks", key="compare_stocks_button"):
        if comp_ticker1 == comp_ticker2:
            st.warning("Please select two different stocks to compare.")
        else:
            with st.spinner(f"Comparing {comp_ticker1} vs {comp_ticker2}..."):
                compare_profile = dict(user_profile_base)
                compare_profile["budget"] = user_budget
                compare_profile["explanation_mode"] = explanation_mode

                comparison = ask_llm_compare(
                    report, compare_profile, comp_ticker1, comp_ticker2
                )
            st.session_state["compare_answer"] = comparison

    if "compare_answer" in st.session_state:
        st.subheader("Your LLM Agent's Comparison")
        st.write(st.session_state["compare_answer"])
else:
    st.write("No tickers available to compare.")

