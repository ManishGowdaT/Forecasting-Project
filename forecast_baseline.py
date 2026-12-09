"""Score a seasonal-naive benchmark on the same historical horizon."""
import argparse
import csv
from pathlib import Path

import joblib
import pandas as pd

from forecast_metrics import calculate_metrics


def seasonal_naive(history, target_dates, season=52):
    """Repeat corresponding seasonal values without reading holdout actuals."""
    horizon = len(target_dates)
    if not 0 < horizon <= season <= len(history):
        raise ValueError("Need a full training season and a horizon no longer than that season")
    expected = pd.date_range(history.index[-1], periods=horizon + 1, freq="W")[1:]
    if not (target_dates == expected).all():
        raise ValueError("Target dates must be the next consecutive weekly periods")
    return pd.Series(history.iloc[-season:].iloc[:horizon].to_numpy(), index=target_dates)


def evaluate(weekly_data, horizon=8, season=52):
    for state, series in sorted(weekly_data.items()):
        train, actual = series.iloc[:-horizon], series.iloc[-horizon:]
        try:
            pred = seasonal_naive(train, actual.index, season)
            mae, rmse, mape = calculate_metrics(actual, pred)
        except ValueError as exc:
            yield {"state": state, "status": "unavailable", "reason": str(exc)}
        else:
            yield {"state": state, "status": "ok", "mae": mae, "rmse": rmse, "mape": mape}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--source", type=Path, default=root / "artifacts" / "weekly_data.pkl",
                        help="Trusted weekly-data artifact")
    parser.add_argument("--output", type=Path, required=True, help="New benchmark CSV")
    args = parser.parse_args()
    with args.output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["state", "status", "reason", "mae", "rmse", "mape"])
        writer.writeheader()
        writer.writerows(evaluate(joblib.load(args.source)))


if __name__ == "__main__":
    main()
