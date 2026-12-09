"""Shared XGBoost feature definitions for fitting and recursive evaluation."""

import numpy as np
import pandas as pd


FEATURES = [
    "lag_1", "lag_4", "lag_52",
    "rolling_mean_4", "rolling_mean_12", "rolling_std_4",
    "week_of_year", "month", "quarter", "year", "is_holiday",
]


def next_features(history, date):
    """Construct one row with the same definitions as the training features."""
    if len(history) < 52 or date <= history.index[-1]:
        raise ValueError("Next-week features require 52 earlier observations")
    values = history.to_numpy()
    return pd.DataFrame([[
        values[-1], values[-4], values[-52],
        np.mean(values[-4:]), np.mean(values[-12:]), np.std(values[-4:], ddof=1),
        date.isocalendar().week, date.month, (date.month - 1) // 3 + 1, date.year, 0,
    ]], columns=FEATURES, index=[date])


def build_features(series, state):
    out = pd.DataFrame({"y": series}, index=series.index)
    out["lag_1"]  = out["y"].shift(1)
    out["lag_4"]  = out["y"].shift(4)
    out["lag_52"] = out["y"].shift(52)

    base = out["y"].shift(1)
    out["rolling_mean_4"]  = base.rolling(4).mean()
    out["rolling_mean_12"] = base.rolling(12).mean()
    out["rolling_std_4"]   = base.rolling(4).std()

    out["week_of_year"] = out.index.isocalendar().week.astype(int)
    out["month"]        = out.index.month
    out["quarter"]      = out.index.quarter
    out["year"]         = out.index.year
    # Preserve the existing training definition until an actual holiday calendar is available.
    out["is_holiday"]   = 0
    out["state"]        = state
    return out.dropna()
