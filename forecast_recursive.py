"""Evaluate a multi-step model without handing it future observations."""

import pandas as pd


def recursive_predictions(history, dates, predict_one):
    """Pass only training history and previous predictions to each step."""
    if history.empty or not history.index.is_monotonic_increasing or not history.index.is_unique:
        raise ValueError("Training history must have a non-empty, ordered, unique index")
    if (not dates.is_monotonic_increasing or not dates.is_unique
            or (len(dates) and dates[0] <= history.index[-1])):
        raise ValueError("Forecast dates must be unique and after training history")
    observed_or_predicted = history.copy()
    forecasts = []
    for date in dates:
        prediction = float(predict_one(observed_or_predicted, date))
        forecasts.append(prediction)
        observed_or_predicted = pd.concat([observed_or_predicted, pd.Series([prediction], index=[date])])
    return pd.Series(forecasts, index=dates, dtype=float)
