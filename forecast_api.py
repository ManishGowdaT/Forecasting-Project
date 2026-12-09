from pathlib import Path
from statistics import mean

import joblib
from forecast_metrics import result_is_usable
from forecast_selection import comparable_results, stored_selection

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

# ── startup — load everything once ───────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS = PROJECT_ROOT / "artifacts"

print("loading artifacts...")

weekly_data = joblib.load(ARTIFACTS / "weekly_data.pkl")

model_results = {
    "ARIMA":   joblib.load(ARTIFACTS / "arima_results.pkl"),
    "Prophet": joblib.load(ARTIFACTS / "prophet_results.pkl"),
    "XGBoost": joblib.load(ARTIFACTS / "xgb_results.pkl"),
    "LSTM":    joblib.load(ARTIFACTS / "lstm_results.pkl"),
}

selection = stored_selection(weekly_data, model_results)
STATES = sorted(weekly_data)
print(f"ready — {len(STATES)} states, 4 models")

# ── app ───────────────────────────────────────────────────
app = FastAPI(
    title="Sales Forecasting API",
    description=(
        f"Stored eight-week beverage sales validation forecasts for {len(STATES)} US states. "
        "Auto-selects best model per state from ARIMA, Prophet, XGBoost, LSTM."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/dashboard", include_in_schema=False)
def dashboard():
    return FileResponse(PROJECT_ROOT / "dashboard.html")


# ── helpers ───────────────────────────────────────────────
def _match_state(raw: str):
    needle = raw.lower().replace("-", " ")
    return next((s for s in STATES if s.lower() == needle), None)

def _match_model(raw: str):
    return next((m for m in model_results if m.lower() == raw.lower()), None)

def _state_candidates(state):
    series = weekly_data[state]
    return comparable_results(state, model_results, series.iloc[-8:]) if len(series) >= 8 else {}


def _selected(state):
    info = selection.get(state)
    if info is None:
        raise HTTPException(503, f"No comparable stored results for {state}")
    return info


def _serialize(state: str, model_name: str, res: dict) -> dict:
    if not result_is_usable(res):
        raise HTTPException(503, f"Invalid stored evaluation for {state} / {model_name}")
    return {
        "state":    state,
        "model":    model_name,
        "mape":     round(res["mape"], 2),
        "rmse":     round(res["rmse"], 2),
        "mae":      round(res["mae"], 2),
        "forecast": [
            {"week": i + 1, "date": str(d.date()), "predicted_sales": round(float(v), 2)}
            for i, (d, v) in enumerate(res["forecast"].items())
        ],
        "validation": [
            {"date": str(d.date()), "actual_sales": round(float(v), 2)}
            for d, v in res["actual"].items()
        ],
    }


# ── endpoints ─────────────────────────────────────────────
@app.get("/", tags=["health"])
def root():
    return {
        "status":  "running",
        "states":  len(STATES),
        "models":  list(model_results.keys()),
        "docs":    "/docs",
        "ui":      "/dashboard",
        "forecast_kind": "historical_validation",
    }


@app.get("/health", tags=["health"])
def health():
    by_state = [_state_candidates(state) for state in STATES]
    counts = {name: sum(name in candidates for candidates in by_state) for name in model_results}
    uncovered = [state for state, candidates in zip(STATES, by_state) if not candidates]
    return {"status": "degraded" if uncovered else "ready",
            "states": len(STATES), "valid_results_per_model": counts,
            "states_without_valid_results": uncovered}

@app.get("/states", tags=["info"])
def get_states():
    return {"total": len(STATES), "states": STATES}


@app.get("/models", tags=["info"])
def get_models():
    by_state = [_state_candidates(state) for state in STATES]
    summary = {}
    for name in model_results:
        results = [candidates[name] for candidates in by_state if name in candidates]
        mapes = [float(r["mape"]) for r in results]
        rmses = [float(r["rmse"]) for r in results]
        summary[name] = {
            "states_trained": len(results),
            "avg_mape": round(mean(mapes), 2) if mapes else None,
            "avg_rmse": round(mean(rmses), 2) if rmses else None,
            "best_mape": round(min(mapes), 2) if mapes else None,
            "worst_mape": round(max(mapes), 2) if mapes else None,
        }
    ranked = sorted(summary, key=lambda k: (
        summary[k]["avg_mape"] is None, summary[k]["avg_mape"] or 0, k))
    return {
        "rankings": [
            {"rank": i + 1 if summary[name]["states_trained"] else None,
             "model": name, **summary[name]}
            for i, name in enumerate(ranked)
        ]
    }

@app.get("/predict/{state}", tags=["forecast"])
def predict(state: str):
    matched = _match_state(state)
    if not matched:
        raise HTTPException(404, f"state '{state}' not found — see /states")

    info  = _selected(matched)
    name  = info["best_model"]
    res   = model_results[name][matched]
    return {"best_model": name, **_serialize(matched, name, res)}


@app.get("/predict/{state}/{model}", tags=["forecast"])
def predict_with_model(state: str, model: str):
    matched = _match_state(state)
    if not matched:
        raise HTTPException(404, f"state '{state}' not found")

    m_name = _match_model(model)
    if not m_name:
        raise HTTPException(400, f"model '{model}' not found — choose from: {list(model_results)}")

    res = model_results[m_name].get(matched)
    if res is None:
        raise HTTPException(404, f"no {m_name} result for {matched}")

    if m_name not in _state_candidates(matched):
        raise HTTPException(503, f"No comparable {m_name} result for {matched}")
    return _serialize(matched, m_name, res)


@app.get("/best-model/{state}", tags=["info"])
def best_model(state: str):
    matched = _match_state(state)
    if not matched:
        raise HTTPException(404, f"state '{state}' not found")

    info = _selected(matched)
    mapes = {name: round(float(result["mape"]), 2)
             for name, result in _state_candidates(matched).items()}
    return {
        "state":      matched,
        "best_model": info["best_model"],
        "best_mape":  round(info["best_mape"], 2),
        "best_rmse":  round(info["rmse"], 2),
        "all_models": mapes,
        "reason":     f"{info['best_model']} had the lowest MAPE ({info['best_mape']:.1f}%) for {matched}",
    }


@app.get("/compare/{state}", tags=["forecast"])
def compare(state: str):
    matched = _match_state(state)
    if not matched:
        raise HTTPException(404, f"state '{state}' not found")

    out = {}
    for name, r in _state_candidates(matched).items():
        out[name] = {
            "mape": round(r["mape"], 2),
            "rmse": round(r["rmse"], 2),
            "forecast": [
                {"week": i + 1, "date": str(d.date()), "predicted_sales": round(float(v), 2)}
                for i, (d, v) in enumerate(r["forecast"].items())
            ],
        }

    if not out:
        raise HTTPException(503, f"No valid comparison results for {matched}")

    return {
        "state":      matched,
        "best_model": _selected(matched)["best_model"],
        "models":     out,
    }