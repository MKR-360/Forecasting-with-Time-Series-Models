import os
import joblib
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
import pmdarima as pm

ROOT = os.path.dirname(os.path.dirname(__file__))
MODELS_DIR = os.path.join(ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def find_order(series: pd.Series, seasonal: bool = True, m: int = 5):
    print("Running auto_arima to find good (p,d,q)(P,D,Q)m ... this may take a while")
    model = pm.auto_arima(series, seasonal=seasonal, m=m, stepwise=True, suppress_warnings=True, error_action="ignore")
    print("Found:", model.order, model.seasonal_order)
    return model.order, model.seasonal_order


def train_and_save(series: pd.Series, order=(1, 1, 1), seasonal_order=(0, 0, 0, 0), save_name="sarima_aapl"):
    model = SARIMAX(series, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    save_path = os.path.join(MODELS_DIR, f"{save_name}.pkl")
    joblib.dump(res, save_path)
    print(f"SARIMA model saved to {save_path}")
    return res


def forecast(res, steps: int = 30):
    pred = res.get_forecast(steps=steps)
    mean = pred.predicted_mean
    conf = pred.conf_int()
    return mean, conf


if __name__ == "__main__":
    from preprocess import load_data, train_test_split_series
    s = load_data("AAPL")
    train, test = train_test_split_series(s, test_size=0.2)
    order, seasonal_order = find_order(train, seasonal=True, m=5)
    res = train_and_save(train, order=order, seasonal_order=seasonal_order, save_name="sarima_demo")
    mean, conf = forecast(res, steps=len(test))
    print("Forecast done.")
