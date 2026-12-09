import unittest

import pandas as pd

from forecast_baseline import evaluate, seasonal_naive


class BaselineTests(unittest.TestCase):
    def test_only_training_values_are_used(self):
        dates = pd.date_range("2026-01-04", periods=6, freq="W")
        # Saved artifact timestamps can use microseconds while date_range uses ns.
        dates = dates.as_unit("us")
        series = pd.Series([3, 5, 7, 9, 300, 500], index=dates)
        preds = seasonal_naive(series.iloc[:-2], dates[-2:], season=4)
        self.assertEqual(list(preds), [3, 5])
        row, = evaluate({"Example": series}, horizon=2, season=4)
        self.assertAlmostEqual(row["mape"], 99.0)

    def test_short_history_reported_without_substitute_score(self):
        dates = pd.date_range("2026-01-04", periods=3, freq="W")
        row, = evaluate({"Example": pd.Series([1, 2, 3], index=dates)}, horizon=2, season=4)
        self.assertEqual(row["status"], "unavailable")
        self.assertNotIn("mape", row)
