import os
import numpy as np
import pandas as pd
from pathlib import Path

from src.data_loader import download_ticker
from src.preprocess import (
    load_data,
    train_test_split_series,
    create_supervised,
    scale_series,
)
from src.sarima_model import find_order, train_and_save, forecast
from src.lstm_model import train_lstm, predict
from src.evaluate import mae, rmse, mape, plot_results


TICKER = "AAPL"
N_LAGS = 20
EPOCHS = 30
BATCH_SIZE = 32

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
PLOTS_DIR = MODELS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    csv_path = DATA_DIR / f"{TICKER}.csv"
    if not csv_path.exists():
        download_ticker(TICKER, start="2018-01-01")

    series = load_data(TICKER)
    train, test = train_test_split_series(series, test_size=0.2)

    order, seasonal_order = find_order(train, seasonal=True, m=5)
    sarima_res = train_and_save(
        train, order=order, seasonal_order=seasonal_order, save_name=f"sarima_{TICKER}"
    )
    sarima_mean, _ = forecast(sarima_res, steps=len(test))

    print("\n--- SARIMA Evaluation ---")
    print("MAE:", mae(test, sarima_mean))
    print("RMSE:", rmse(test, sarima_mean))
    print("MAPE:", mape(test, sarima_mean))
    plot_results(test.index, test.values, sarima_mean.values,
                 title=f"SARIMA Forecast ({TICKER})",
                 save_path=PLOTS_DIR / f"sarima_{TICKER}.png")

    train_vals = train.values
    test_vals = test.values
    train_scaled, test_scaled, scaler = scale_series(
        train_vals, test_vals, scaler_path=str(MODELS_DIR / f"{TICKER}_scaler.save")
    )

    X_train, y_train = create_supervised(train_scaled, n_lags=N_LAGS)
    split = int(len(X_train) * 0.8)
    X_tr, X_val = X_train[:split], X_train[split:]
    y_tr, y_val = y_train[:split], y_train[split:]

    lstm_model, _ = train_lstm(
        X_tr, y_tr, X_val, y_val,
        name=f"lstm_{TICKER}",
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )

    full_scaled = np.concatenate([train_scaled, test_scaled])
    X_full, y_full = create_supervised(full_scaled, n_lags=N_LAGS)
    X_test = X_full[-len(test):]
    preds_scaled = predict(lstm_model, X_test)
    preds = scaler.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()

    print("\n--- LSTM Evaluation ---")
    print("MAE:", mae(test_vals, preds))
    print("RMSE:", rmse(test_vals, preds))
    print("MAPE:", mape(test_vals, preds))
    plot_results(test.index, test_vals, preds,
                 title=f"LSTM Forecast ({TICKER})",
                 save_path=PLOTS_DIR / f"lstm_{TICKER}.png")


if __name__ == "__main__":
    main()
