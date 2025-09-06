import os
from datetime import datetime
import yfinance as yf
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)


def download_ticker(ticker: str, start: str = "2015-01-01", end: str = None, interval: str = "1d"):
    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")
    print(f"Downloading {ticker} from {start} to {end}...")
    df = yf.download(ticker, start=start, end=end, interval=interval, progress=False)
    if df.empty:
        raise RuntimeError("No data downloaded; check ticker or date range.")

    df.index = pd.to_datetime(df.index)
    file_path = os.path.join(DATA_DIR, f"{ticker}.csv")
    df.to_csv(file_path)
    print(f"Saved to {file_path}")
    return file_path


if __name__ == "__main__":
    download_ticker("AAPL", start="2018-01-01", end=None)
