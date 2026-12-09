import unittest

import numpy as np
import pandas as pd

from forecast_features import FEATURES, build_features, next_features


class FeatureParityTests(unittest.TestCase):
    def test_recursive_features_match_training_including_holiday_month_and_std(self):
        dates = pd.date_range("2024-01-07", periods=53, freq="W")
        series = pd.Series(np.arange(53, dtype=float) ** 2, index=dates)
        fit = build_features(series, "Example")[FEATURES].iloc[-1]
        inferred = next_features(series.iloc[:-1], dates[-1]).iloc[0]
        pd.testing.assert_series_equal(inferred.astype(float), fit.astype(float))
