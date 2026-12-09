from datetime import date as dt_date
import json
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models_5f"

LEVELS = ["Consumer", "DT", "Feeder", "Substation"]
MODEL_FILES = {
    "Consumer": "consumer_deployment_model.joblib",
    "DT": "dt_deployment_model.joblib",
    "Feeder": "feeder_deployment_model.joblib",
    "Substation": "substation_deployment_model.joblib",
}


class PredictRequest(BaseModel):
    """Input payload for 24-hour hierarchical electricity load forecasting."""

    date: dt_date = Field(..., description="Target forecast date in YYYY-MM-DD format")
    temperature: float = Field(
        ...,
        ge=-60.0,
        le=70.0,
        description="Temperature in Celsius applied across all 24 hours of the target date",
    )


def load_artifacts():
    """Load deployment models, feature list, winner metrics, and metadata."""
    models = {
        level: joblib.load(MODELS_DIR / filename)
        for level, filename in MODEL_FILES.items()
    }
    features: List[str] = list(joblib.load(MODELS_DIR / "features_5.joblib"))
    winners_df = pd.read_csv(MODELS_DIR / "deployment_winners.csv")
    winners = {
        row["level"]: {
            "deployment_model": str(row["deployment_model"]),
            "MAE": float(row["MAE"]),
            "WAPE": float(row["WAPE"]),
        }
        for _, row in winners_df.iterrows()
    }
    with open(MODELS_DIR / "deployment_info.json", "r", encoding="utf-8") as handle:
        info = json.load(handle)
    return models, features, winners, info


MODELS, FEATURES_5, WINNERS, DEPLOYMENT_INFO = load_artifacts()

app = FastAPI(
    title="TechBharat C2-20 Electricity Load Forecasting API",
    description="24-hour electricity load forecasting across Consumer, DT, Feeder, and Substation levels.",
    version="1.0.0",
)


def build_day_features(
    target_date: dt_date, temperature: float, features: List[str]
) -> pd.DataFrame:
    """Create the 24-hour feature matrix matching the training pipeline."""
    target_day = pd.Timestamp(target_date)
    rows = []
    for hour in range(24):
        moment = target_day + pd.Timedelta(hours=hour)
        rows.append(
            {
                "hour": hour,
                "weekday": moment.weekday(),
                "month": moment.month,
                "is_weekend": int(moment.weekday() >= 5),
                "temperature_C": float(temperature),
            }
        )
    return pd.DataFrame(rows)[features]


@app.get("/", include_in_schema=False)
def serve_frontend():
    """Serve the simple HTML prediction interface."""
    index_path = BASE_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(index_path)


@app.get("/health")
def health_check():
    """Health check endpoint confirming models are loaded."""
    return {
        "status": "ok",
        "models_loaded": list(MODELS.keys()),
        "features": FEATURES_5,
    }


@app.get("/model-info")
def model_info():
    """Return deployment model metadata and evaluation winners per level."""
    return {
        "deployment_info": DEPLOYMENT_INFO,
        "winners": WINNERS,
    }


@app.post("/predict")
def predict(payload: PredictRequest):
    """Predict 24-hour load curves and daily summaries for all four hierarchy levels."""
    input_df = build_day_features(payload.date, payload.temperature, FEATURES_5)
    target_ts = pd.Timestamp(payload.date)

    summary = []
    predictions: Dict[str, List[Dict[str, float]]] = {}
    hourly_matrix: Dict[str, List[float]] = {}

    for level in LEVELS:
        raw_pred = MODELS[level].predict(input_df)
        rounded_pred = [round(float(val), 2) for val in raw_pred]
        hourly_matrix[level] = rounded_pred
        predictions[level] = [
            {"hour": hour, "predicted_load_kW": rounded_pred[hour]}
            for hour in range(24)
        ]

        peak_hour = int(np.argmax(raw_pred))
        winner_meta = WINNERS.get(level, {})
        summary.append(
            {
                "level": level,
                "deployment_model": winner_meta.get("deployment_model", "Unknown"),
                "MAE": winner_meta.get("MAE"),
                "WAPE": winner_meta.get("WAPE"),
                "total_energy_kWh": round(float(np.sum(raw_pred)), 2),
                "peak_load_kW": round(float(np.max(raw_pred)), 2),
                "peak_hour": peak_hour,
            }
        )

    hourly_table = [
        {
            "hour": hour,
            "Consumer": hourly_matrix["Consumer"][hour],
            "DT": hourly_matrix["DT"][hour],
            "Feeder": hourly_matrix["Feeder"][hour],
            "Substation": hourly_matrix["Substation"][hour],
        }
        for hour in range(24)
    ]

    return {
        "date": payload.date.isoformat(),
        "formatted_date": target_ts.strftime("%d %B %Y"),
        "day_of_week": target_ts.strftime("%A"),
        "is_weekend": bool(target_ts.weekday() >= 5),
        "temperature_C": float(payload.temperature),
        "summary": summary,
        "predictions": predictions,
        "hourly_table": hourly_table,
    }
