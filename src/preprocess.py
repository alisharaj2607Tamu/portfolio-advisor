import pandas as pd
from pathlib import Path
import ta

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
PROC_DIR.mkdir(parents=True, exist_ok=True)

def engineer_features(df):

    # Convert to numeric
    numeric_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with missing close
    df = df.dropna(subset=["Close"]).copy()

    # Feature engineering
    df.loc[:, 'return'] = df['Close'].pct_change(fill_method=None)
    df.loc[:, 'volatility'] = df['return'].rolling(20).std()

    df.loc[:, 'ma20'] = df['Close'].rolling(20).mean()
    df.loc[:, 'ma50'] = df['Close'].rolling(50).mean()

    df.loc[:, 'rsi'] = ta.momentum.RSIIndicator(df['Close']).rsi()

    return df


def preprocess_all():
    for file in RAW_DIR.glob("*.csv"):
        print(f"Processing {file.name}")

        # Explicit date format removes warnings
        df = pd.read_csv(
            file,
            index_col=0,
            parse_dates=[0],
            date_format="%Y-%m-%d"
        )

        df = engineer_features(df)

        df.to_csv(PROC_DIR / file.name)


if __name__ == "__main__":
    preprocess_all()
