from collections import Counter
from typing import Dict

# Simple hardcoded sector mapping for the main FAANG/large-cap tech names.
# You can extend this if you add more tickers later.
SECTOR_MAP: Dict[str, str] = {
    "AAPL": "Technology",
    "MSFT": "Technology",
    "NVDA": "Technology",
    "GOOG": "Technology",
    "AMZN": "Consumer Cyclical",
}


def build_sector_breakdown(user_portfolio: dict) -> dict:
    """
    Build a simple sector distribution for the user's current holdings.

    Output example:
    {
        "Technology": 2,
        "Consumer Cyclical": 1,
        "Unknown": 1
    }
    """
    stocks = user_portfolio.get("stocks", {})
    counter: Counter = Counter()

    for ticker in stocks.keys():
        sector = SECTOR_MAP.get(ticker, "Unknown")
        counter[sector] += 1

    return dict(counter)
