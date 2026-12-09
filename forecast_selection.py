"""Select only models evaluated against the same historical actuals."""
from forecast_metrics import result_is_usable


def comparable_results(state, model_results, expected_actual):
    """Skip invalid results and results from a different dataset or window."""
    return {
        name: result
        for name, results in model_results.items()
        if result_is_usable(result := results.get(state))
        and result["actual"].index.equals(expected_actual.index)
        and all(float(a) == float(b) for a, b in zip(result["actual"], expected_actual))
    }


def best_result(candidates):
    if not candidates:
        return None
    name = min(candidates, key=lambda key: (float(candidates[key]["mape"]), key))
    return name, candidates[name]


def stored_selection(weekly_data, model_results, horizon=8):
    selection = {}
    for state, series in sorted(weekly_data.items()):
        winner = best_result(comparable_results(state, model_results, series.iloc[-horizon:])) if len(series) >= horizon else None
        if winner is not None:
            name, result = winner
            selection[state] = {
                "best_model": name, "best_mape": float(result["mape"]),
                "rmse": float(result["rmse"]), "forecast": result["forecast"], "actual": result["actual"],
            }
    return selection
