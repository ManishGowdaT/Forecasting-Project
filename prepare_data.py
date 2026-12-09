import pandas as pd
import numpy as np
import joblib
import warnings

from forecast_features import build_features

warnings.filterwarnings("ignore")

HORIZON = 8

df = pd.read_excel("data/sales_data.xlsx")
df["Date"] = pd.to_datetime(df["Date"])
states = sorted(df["State"].unique())
print(f"loaded {len(df):,} rows, {len(states)} states")


def to_weekly(sdf):
    s = sdf.set_index("Date")["Total"].resample("W").sum()
    s = s.replace(0, np.nan).interpolate(method="linear")
    return s.ffill().bfill()




print("resampling to weekly...")
weekly_data = {st: to_weekly(df[df["State"] == st]) for st in states}

print("building features...")
state_datasets = {}
for st in states:
    feat  = build_features(weekly_data[st], st).sort_index()
    state_datasets[st] = {
        "weekly_series": weekly_data[st],
        "full_features": feat,
        "train": feat.iloc[:-HORIZON],
        "val":   feat.iloc[-HORIZON:],
    }

joblib.dump(state_datasets, "artifacts/state_datasets.pkl")
joblib.dump(weekly_data,    "artifacts/weekly_data.pkl")
print("saved → artifacts/state_datasets.pkl")
print("saved → artifacts/weekly_data.pkl")
print("done. next: python train_models.py")