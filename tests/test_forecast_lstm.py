import unittest

import numpy as np

from forecast_lstm import lstm_training_inputs


class LSTMInputTests(unittest.TestCase):
    def test_holdout_cannot_change_inputs_and_internal_validation_cannot_fit_scaler(self):
        history = [1, 2, 3, 4, 5, 1000]
        a = lstm_training_inputs(history + [20, 30], horizon=2, lookback=2)
        b = lstm_training_inputs(history + [-900, 8000], horizon=2, lookback=2)
        self.assertEqual(a[0].data_max_[0], 5)
        self.assertEqual(len(a[2]), 3)
        self.assertEqual(len(a[4]), 1)
        self.assertGreater(a[5][0], 1)
        for first, second in zip(a[1:], b[1:]):
            np.testing.assert_array_equal(first, second)

    def test_rejects_insufficient_training_windows(self):
        with self.assertRaises(ValueError):
            lstm_training_inputs([1, 2, 3], horizon=1, lookback=2)
