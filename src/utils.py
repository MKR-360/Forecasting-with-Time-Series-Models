import os
import pandas as pd
from datetime import datetime


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_series_from_csv(path: str):
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    if "Adj Close" in df.columns:
        return df["Adj Close"].rename("price")
    return df["Close"].rename("price")
