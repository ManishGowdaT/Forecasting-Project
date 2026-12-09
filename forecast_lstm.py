"""Chronological inputs for LSTM fitting and validation."""

import numpy as np
from sklearn.preprocessing import MinMaxScaler


def lstm_training_inputs(values, horizon, lookback):
    """Split before fitting the scaler, including for early-stopping validation."""
    raw = np.asarray(values, dtype=float).reshape(-1, 1)
    if horizon < 1 or lookback < 1:
        raise ValueError("horizon and lookback must be positive")
    history = raw[:-horizon]
    if not np.isfinite(history).all():
        raise ValueError("LSTM training observations must be finite")
    n_windows = len(history) - lookback
    n_train = int(n_windows * 0.9)
    if n_train < 1:
        raise ValueError("Not enough history for LSTM training and early stopping")
    scaler = MinMaxScaler().fit(history[:lookback + n_train])
    scaled = scaler.transform(history)
    x = np.stack([scaled[i:i + lookback] for i in range(n_windows)])
    y = scaled[lookback:, 0]
    return scaler, scaled[-lookback:], x[:n_train], y[:n_train], x[n_train:], y[n_train:]
