# Weekly Sales Forecasting

An end-to-end time-series forecasting case study for weekly beverage sales across 43 U.S. states. The repository contains data preparation, four model implementations, a FastAPI service, and a dashboard for exploring **stored historical validation results**.

> This is a reproducible portfolio project, not a live forecasting service. The API serves forecasts and evaluation data generated from a historical holdout. Model rankings are exploratory because the current selection step chooses the lowest error on that same holdout.

## What it does

- Resamples irregular source observations to weekly state-level series.
- Builds lag and calendar features for machine-learning models.
- Compares SARIMA, Prophet, XGBoost, and LSTM approaches over an eight-week holdout.
- Exposes stored predictions and metrics through FastAPI.
- Provides a browser dashboard for viewing state and model comparisons.

## Repository layout

```text
.
├── data/
│   └── sales_data.xlsx             # Source dataset
├── artifacts/                      # Saved evaluation results and model files
├── tests/
│   └── test_forecast_metrics.py
├── data_overview.py                # Dataset inspection and summary chart
├── prepare_data.py                 # Source data → weekly series and features
├── sarima_forecast.py              # SARIMA holdout evaluation
├── train_models.py                 # Prophet, XGBoost, and LSTM evaluation
├── model_selection.py              # Selects per-state model from stored results
├── refresh_selection.py             # Rebuild selection from saved results
├── forecast_api.py
├── forecast_metrics.py
├── dashboard.html
└── requirements.txt
```

## Setup

Use Python 3.10 or newer. TensorFlow and Prophet may require platform-specific installation steps. For just the regression tests and API, use `python -m pip install -r requirements-test.txt` instead.

```bash
python -m venv .venv
```

Activate the environment, then install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the existing dashboard and API

The API loads the committed serialized files in `artifacts/` at startup. Start it from the repository root:

```bash
python -m uvicorn forecast_api:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000/dashboard](http://127.0.0.1:8000/dashboard) for the dashboard and [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for interactive API documentation.

The dashboard is served by FastAPI so its requests use the same origin. Do not open `dashboard.html` directly as a local file.

## Rebuild the saved results

Run commands from the repository root. Training scripts overwrite files under `artifacts/`.

```bash
python data_overview.py   # optional inspection
python prepare_data.py
python sarima_forecast.py
python train_models.py
python model_selection.py
```

Model training can take several minutes and requires the full dependency set. The committed results let reviewers inspect the API and dashboard without retraining. They predate the LSTM and XGBoost corrections in this branch. The saved XGBoost artifact has no usable state results, so the API does not rank it. A ready API does not imply all models are available or that the stored models were retrained. Rebuild and compare the outputs before making any accuracy claim.

## Evaluation

The current scripts use the final eight weekly observations as a holdout and report MAE, RMSE, and MAPE. MAPE omits zero-valued actuals; calculations reject non-finite values and mismatched series lengths.

The per-state “best model” is chosen using error on that holdout. Therefore those selected-model scores are not an unbiased estimate of future performance. A stronger comparison should use rolling-origin backtesting, keep model selection separate from final evaluation, and compare against a seasonal-naive baseline before making performance claims.

Run the seasonal-naive benchmark on the same eight historical weeks with:

```bash
python forecast_baseline.py --output baseline.csv
```

It uses the corresponding training weeks from one year earlier and reports states with insufficient history rather than fabricating a score. Choose a new output filename on reruns. The model-ranking endpoint reports the valid state count per model; averages on different state sets should not be treated as head-to-head results. The current weekly data preparation interpolates missing observations before the split, so even rebuilt scores are exploratory until missing-data handling and an independent final evaluation are addressed.

Run the regression suite with:

```bash
python -m unittest discover -s tests -v
```

## Data and limitations

The source workbook is included in `data/sales_data.xlsx`. Review its source and license before reuse or redistribution. The current API returns stored historical validation forecasts; it does not retrain models or generate forecasts beyond the stored window at request time.

The scripts currently use simplified preprocessing and calendar features. Results should be treated as a case study, not a production demand-planning recommendation. See the code and evaluation caveats above before interpreting model rankings.

## License

No license file is currently provided. Add a license before inviting reuse or redistribution.
