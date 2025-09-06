import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import joblib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(__file__))
MODELS_DIR = os.path.join(ROOT, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def build_lstm(n_lags: int = 20, lstm_units: int = 64, dropout: float = 0.1):
    model = Sequential([
        LSTM(lstm_units, input_shape=(n_lags, 1)),
        Dropout(dropout),
        Dense(32, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def train_lstm(X_train, y_train, X_val, y_val, name="lstm_aapl", epochs=50, batch_size=32):
    model = build_lstm(n_lags=X_train.shape[1])
    ckpt_path = os.path.join(MODELS_DIR, f"{name}.h5")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        ModelCheckpoint(ckpt_path, save_best_only=True, monitor="val_loss")
    ]
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2
    )
    # save model
    model.save(ckpt_path)
    print(f"Saved LSTM model to {ckpt_path}")
    # return model and history
    return model, history


def predict(model, X):
    preds = model.predict(X).flatten()
    return preds
