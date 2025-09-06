import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib

ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(ROOT, "data")
MODELS_DIR = os.path.join(ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def load_data(ticker: str, use_col: str = "Adj Close"):
    path = os.path.join(DATA_DIR, f"{ticker}.csv")
    df = pd.read_csv(path, parse_dates=True, index_col=0)
    df = df[[c for c in df.columns if use_col in c or c == use_col or "Adj Close" in c]]
    if "Adj Close" in df.columns:
        series = df["Adj Close"].rename("price")
    else:
        series = df["Close"].rename("price")
    series = series.dropna()
    return series


def resample_series(series: pd.Series, rule: str = "1D", method: str = "ffill"):
    sr = series.resample(rule).last()
    if method == "ffill":
        sr = sr.ffill()
    elif method == "bfill":
        sr = sr.bfill()
    return sr


def create_supervised(series: np.ndarray, n_lags: int = 20):
    X, y = [], []
    for i in range(len(series) - n_lags):
        X.append(series[i : i + n_lags])
        y.append(series[i + n_lags])
    X = np.array(X)
    y = np.array(y)
    return X.reshape((X.shape[0], X.shape[1], 1)), y


def train_test_split_series(series: pd.Series, test_size: float = 0.2):
    n = len(series)
    split = int(n * (1 - test_size))
    train = series.iloc[:split]
    test = series.iloc[split:]
    return train, test


def scale_series(train_values: np.ndarray, test_values: np.ndarray, scaler_path: str = None):
    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_values.reshape(-1, 1)).flatten()
    test_scaled = scaler.transform(test_values.reshape(-1, 1)).flatten()
    if scaler_path:
        joblib.dump(scaler, scaler_path)
    return train_scaled, test_scaled, scaler
