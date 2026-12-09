import unittest
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

import forecast_api as api
from forecast_selection import stored_selection


class ForecastAPI(unittest.TestCase):
    def test_committed_artifacts_with_real_http_routes(self):
        client = TestClient(api.app)
        self.assertEqual(client.get("/dashboard").status_code, 200)
        for path in ("/health", "/models", "/predict/California",
                     "/best-model/California", "/compare/California"):
            with self.subTest(path=path):
                response = client.get(path)
                self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(client.get("/predict/California").json()["forecast"]), 8)

    def test_empty_models_and_missing_state_results_never_become_http_500(self):
        series = pd.Series(range(1, 9), index=pd.date_range("2026-01-04", periods=8, freq="W"))
        weekly = {"Supported": series, "Uncovered": series}
        result = dict(actual=series, forecast=series, mae=0, rmse=0, mape=0)
        models = {"Good": {"Supported": result}, "Empty": {}}
        with patch.multiple(api, weekly_data=weekly, model_results=models,
                            STATES=sorted(weekly), selection=stored_selection(weekly, models)):
            client = TestClient(api.app)
            rows = client.get("/models").json()["rankings"]
            self.assertEqual([r["rank"] for r in rows], [1, None])
            self.assertIsNone(rows[-1]["avg_mape"])
            self.assertEqual(client.get("/health").json()["status"], "degraded")
            for endpoint in ("predict", "compare", "best-model"):
                self.assertEqual(client.get(f"/{endpoint}/Uncovered").status_code, 503)
