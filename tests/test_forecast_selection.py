import unittest

import pandas as pd

from forecast_selection import stored_selection


class SelectionTests(unittest.TestCase):
    def test_wrong_window_wrong_values_and_invalid_scores_cannot_win(self):
        expected = pd.Series([10, 20], index=pd.date_range("2026-01-04", periods=2, freq="W"))
        def result(actual, mape):
            return dict(actual=actual, forecast=actual * .9, mae=1.5, rmse=1.6, mape=mape)
        cases = {
            "Matching": {"State": result(expected, 10)},
            "Shifted": {"State": result(expected.shift(1, freq="W"), 1)},
            "OtherActual": {"State": result(expected + 1, 0)},
            "Invalid": {"State": result(expected, float("nan"))},
        }
        winners = stored_selection({"State": expected, "Uncovered": expected}, cases, horizon=2)
        self.assertEqual(list(winners), ["State"])
        self.assertEqual(winners["State"]["best_model"], "Matching")
