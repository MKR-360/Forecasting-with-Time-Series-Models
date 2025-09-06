import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error


def mae(true, pred):
    return mean_absolute_error(true, pred)


def rmse(true, pred):
    return mean_squared_error(true, pred, squared=False)


def mape(true, pred):
    true = np.array(true)
    pred = np.array(pred)
    mask = true != 0
    return np.mean(np.abs((true[mask] - pred[mask]) / true[mask])) * 100


def plot_results(dates, true, pred, title="Forecast vs Actual", save_path=None):
    plt.figure(figsize=(10, 5))
    plt.plot(dates, true, label="Actual")
    plt.plot(dates, pred, label="Forecast")
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()
