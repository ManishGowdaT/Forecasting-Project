import joblib
from forecast_selection import stored_selection
import warnings

warnings.filterwarnings("ignore")

weekly_data = joblib.load("artifacts/weekly_data.pkl")
all_results = {
    "ARIMA":   joblib.load("artifacts/arima_results.pkl"),
    "Prophet": joblib.load("artifacts/prophet_results.pkl"),
    "XGBoost": joblib.load("artifacts/xgb_results.pkl"),
    "LSTM":    joblib.load("artifacts/lstm_results.pkl"),
}
states = sorted(weekly_data.keys())

selection = stored_selection(weekly_data, all_results)
missing = sorted(set(states) - set(selection))
if missing:
    print(f'No comparable result for: {", ".join(missing)}')

joblib.dump(selection, "artifacts/best_model_selection.pkl")
print("saved → artifacts/best_model_selection.pkl\n")
for state, info in selection.items():
    print(f"  {state:<22} {info['best_model']}  ({info['best_mape']:.1f}%)")