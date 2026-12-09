import unittest

import pandas as pd

from forecast_recursive import recursive_predictions


class RecursiveForecastTests(unittest.TestCase):
    def test_predictions_feed_the_next_step_without_holdout_actuals(self):
        dates = pd.date_range("2026-01-04", periods=5, freq="W")
        full = pd.Series([1, 2, 3, 1000, 2000], index=dates)
        def predict_one(history, date):
            self.assertLess(history.index[-1], date)
            return history.iloc[-1] + 1
        actual = recursive_predictions(full.iloc[:-2], dates[-2:], predict_one)
        pd.testing.assert_series_equal(actual, pd.Series([4.0, 5.0], index=dates[-2:]))

    def test_rejects_overlap(self):
        dates = pd.date_range("2026-01-04", periods=3, freq="W")
        with self.assertRaises(ValueError):
            recursive_predictions(pd.Series([1, 2], index=dates[:2]), dates[1:], lambda *_: 0)
