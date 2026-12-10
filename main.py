import csv
from datetime import date as dt_date
import http.client
import io
import json
from pathlib import Path
import socket
import ssl
import threading
import time
from typing import Dict, List, Literal, Optional, Tuple
import urllib.error
import urllib.parse

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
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

VIZAG_TIMEZONE = "Asia/Kolkata"
OPEN_METEO_HOST = "api.open-meteo.com"
OPEN_METEO_PATH = "/v1/forecast"

VIZAG_BLOCKS: Dict[str, Dict[str, object]] = {
    "mvp_colony": {
        "id": "mvp_colony",
        "name": "MVP Colony",
        "latitude": 17.7414,
        "longitude": 83.3387,
    },
    "gajuwaka": {
        "id": "gajuwaka",
        "name": "Gajuwaka",
        "latitude": 17.7000,
        "longitude": 83.2167,
    },
    "madhurawada": {
        "id": "madhurawada",
        "name": "Madhurawada",
        "latitude": 17.8017,
        "longitude": 83.3533,
    },
    "pendurthi": {
        "id": "pendurthi",
        "name": "Pendurthi",
        "latitude": 17.8214,
        "longitude": 83.2066,
    },
    "bheemunipatnam": {
        "id": "bheemunipatnam",
        "name": "Bheemunipatnam",
        "latitude": 17.9075,
        "longitude": 83.4270,
    },
}


class WeatherAPIError(Exception):
    """Raised when Open-Meteo weather data cannot be retrieved or parsed."""


class PredictRequest(BaseModel):
    """Input payload for 24-hour hierarchical electricity load forecasting."""

    date: dt_date = Field(..., description="Target forecast date in YYYY-MM-DD format")
    level: Literal["Consumer", "DT", "Feeder", "Substation", "All"] = Field(
        default="All",
        description="Target level; Consumer uses Vizag block hourly weather from Open-Meteo",
    )
    block_id: Optional[str] = Field(
        default=None,
        description="Vizag block identifier used for Consumer-level Open-Meteo weather",
    )
    temperature: Optional[float] = Field(
        default=None,
        ge=-60.0,
        le=70.0,
        description="Manual temperature in Celsius (used for non-Consumer levels or Consumer fallback)",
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
    version="1.1.0",
)


WEATHER_CACHE_TTL_SECONDS = 900
_WEATHER_CACHE: Dict[Tuple[float, float, str], Tuple[float, List[float]]] = {}
_WEATHER_CACHE_LOCK = threading.Lock()
_SSL_CONTEXT = ssl.create_default_context()
_LAST_GOOD_IP: Optional[str] = None


class _SNIHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection that connects to a specific resolved IP while verifying the hostname via SNI."""

    def __init__(self, host: str, connect_ip: str, timeout: float = 10.0):
        super().__init__(host, port=443, timeout=timeout, context=_SSL_CONTEXT)
        self.connect_ip = connect_ip

    def connect(self):
        sock = socket.create_connection((self.connect_ip, self.port), self.timeout, self.source_address)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)


def _resolve_open_meteo_ips() -> List[str]:
    """Resolve IPv4 addresses for Open-Meteo, prioritizing the last known working IP."""
    try:
        infos = socket.getaddrinfo(OPEN_METEO_HOST, 443, socket.AF_INET, socket.SOCK_STREAM)
        ips = list(dict.fromkeys(str(info[4][0]) for info in infos))
    except OSError:
        ips = []

    if _LAST_GOOD_IP and _LAST_GOOD_IP in ips:
        ips.remove(_LAST_GOOD_IP)
        ips.insert(0, _LAST_GOOD_IP)
    elif _LAST_GOOD_IP and not ips:
        ips = [_LAST_GOOD_IP]
    return ips


def fetch_open_meteo_hourly_temperatures(
    latitude: float, longitude: float, target_date: dt_date
) -> List[float]:
    """Fetch 24 hourly temperatures (Asia/Kolkata) from Open-Meteo with multi-IP failover and caching."""
    global _LAST_GOOD_IP

    date_str = target_date.isoformat()
    cache_key = (round(latitude, 4), round(longitude, 4), date_str)
    now = time.monotonic()

    with _WEATHER_CACHE_LOCK:
        cached = _WEATHER_CACHE.get(cache_key)
        if cached and (now - cached[0]) < WEATHER_CACHE_TTL_SECONDS:
            return list(cached[1])

    query = urllib.parse.urlencode(
        {
            "latitude": latitude,
            "longitude": longitude,
            "hourly": "temperature_2m",
            "timezone": VIZAG_TIMEZONE,
            "start_date": date_str,
            "end_date": date_str,
        }
    )
    request_path = f"{OPEN_METEO_PATH}?{query}"
    headers = {
        "Host": OPEN_METEO_HOST,
        "User-Agent": "TechBharat-LoadForecast/1.1",
        "Accept": "application/json",
        "Connection": "close",
    }

    ips = _resolve_open_meteo_ips()
    if not ips:
        raise WeatherAPIError(f"Unable to resolve {OPEN_METEO_HOST}.")

    # Build a candidate list cycling through all resolved IPs so a dead edge IP fails over immediately.
    candidates = ips + ips
    payload = None
    last_exc: Optional[Exception] = None

    for idx, ip in enumerate(candidates):
        conn = None
        try:
            conn = _SNIHTTPSConnection(OPEN_METEO_HOST, ip, timeout=8.0)
            conn.request("GET", request_path, headers=headers)
            response = conn.getresponse()
            raw_body = response.read().decode("utf-8", errors="replace")

            if response.status == 200:
                payload = json.loads(raw_body)
                _LAST_GOOD_IP = ip
                break

            reason = f"HTTP {response.status}"
            try:
                err_json = json.loads(raw_body)
                if isinstance(err_json, dict) and err_json.get("reason"):
                    reason = str(err_json["reason"])
            except json.JSONDecodeError:
                pass

            if response.status in (429, 500, 502, 503, 504) and idx < len(candidates) - 1:
                last_exc = WeatherAPIError(f"Open-Meteo returned an error ({reason}).")
                time.sleep(0.25)
                continue
            raise WeatherAPIError(f"Open-Meteo returned an error ({reason}).")
        except WeatherAPIError:
            raise
        except (OSError, TimeoutError, http.client.HTTPException) as exc:
            last_exc = exc
            if idx < len(candidates) - 1:
                time.sleep(0.15)
                continue
            raise WeatherAPIError(
                f"Unable to reach Open-Meteo weather service ({exc})."
            ) from exc
        except json.JSONDecodeError as exc:
            raise WeatherAPIError("Invalid JSON response received from Open-Meteo.") from exc
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    if payload is None:
        raise WeatherAPIError(
            f"Unable to reach Open-Meteo weather service ({last_exc})."
        )

    hourly = payload.get("hourly") if isinstance(payload, dict) else None
    temps = hourly.get("temperature_2m") if isinstance(hourly, dict) else None
    if not isinstance(temps, list) or len(temps) < 24:
        raise WeatherAPIError("Open-Meteo did not return 24 hourly temperature values.")

    temps_24 = temps[:24]
    if any(value is None for value in temps_24):
        raise WeatherAPIError("Open-Meteo returned incomplete hourly temperature values.")

    result = [round(float(value), 2) for value in temps_24]
    with _WEATHER_CACHE_LOCK:
        _WEATHER_CACHE[cache_key] = (time.monotonic(), result)
    return list(result)


def build_day_features(
    target_date: dt_date, hourly_temperatures: List[float], features: List[str]
) -> pd.DataFrame:
    """Create the 24-hour feature matrix matching the training pipeline."""
    if len(hourly_temperatures) != 24:
        raise ValueError("hourly_temperatures must contain exactly 24 values")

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
                "temperature_C": float(hourly_temperatures[hour]),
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


@app.get("/blocks")
def list_blocks():
    """Return supported Vizag areas with accurate latitude and longitude coordinates."""
    return {
        "timezone": VIZAG_TIMEZONE,
        "blocks": list(VIZAG_BLOCKS.values()),
    }


def _generate_forecast(payload: PredictRequest) -> Tuple[int, Dict[str, object]]:
    """Build 24-hour predictions and summary metrics for the requested level(s)."""
    block_info = None
    weather_source = "manual"
    target_levels = LEVELS if payload.level == "All" else [payload.level]

    if payload.level == "Consumer" or (payload.block_id is not None and payload.temperature is None):
        if not payload.block_id or payload.block_id not in VIZAG_BLOCKS:
            raise HTTPException(
                status_code=400,
                detail="Please select a valid Vizag block for Consumer-level prediction.",
            )
        block_info = VIZAG_BLOCKS[payload.block_id]

        if payload.temperature is None:
            try:
                hourly_temperatures = fetch_open_meteo_hourly_temperatures(
                    float(block_info["latitude"]),
                    float(block_info["longitude"]),
                    payload.date,
                )
                weather_source = "open_meteo"
            except WeatherAPIError as exc:
                return (
                    502,
                    {
                        "detail": f"Weather API failed for {block_info['name']} on {payload.date.isoformat()}: {exc}",
                        "weather_error": True,
                        "fallback_required": True,
                        "block": block_info,
                    },
                )
        else:
            hourly_temperatures = [round(float(payload.temperature), 2)] * 24
            weather_source = "manual_fallback"
    else:
        if payload.temperature is None:
            raise HTTPException(
                status_code=422,
                detail="Manual temperature is required for non-Consumer levels.",
            )
        hourly_temperatures = [round(float(payload.temperature), 2)] * 24

    input_df = build_day_features(payload.date, hourly_temperatures, FEATURES_5)
    target_ts = pd.Timestamp(payload.date)

    summary = []
    predictions: Dict[str, List[Dict[str, float]]] = {}
    hourly_matrix: Dict[str, List[float]] = {}

    for level in target_levels:
        raw_pred = MODELS[level].predict(input_df)
        clipped_pred = np.clip(raw_pred, 0.0, None)
        rounded_pred = [round(float(val), 2) for val in clipped_pred]
        hourly_matrix[level] = rounded_pred
        predictions[level] = [
            {
                "hour": hour,
                "temperature_C": hourly_temperatures[hour],
                "predicted_load_kW": rounded_pred[hour],
            }
            for hour in range(24)
        ]

        peak_hour = int(np.argmax(clipped_pred))
        winner_meta = WINNERS.get(level, {})
        summary.append(
            {
                "level": level,
                "deployment_model": winner_meta.get("deployment_model", "Unknown"),
                "MAE": winner_meta.get("MAE"),
                "WAPE": winner_meta.get("WAPE"),
                "total_energy_kWh": round(float(np.sum(clipped_pred)), 2),
                "peak_load_kW": round(float(np.max(clipped_pred)), 2),
                "peak_hour": peak_hour,
            }
        )

    hourly_table = []
    for hour in range(24):
        row: Dict[str, float] = {
            "hour": hour,
            "temperature_C": hourly_temperatures[hour],
        }
        for level in target_levels:
            row[level] = hourly_matrix[level][hour]
        hourly_table.append(row)

    avg_temp = round(float(np.mean(hourly_temperatures)), 2)

    return (
        200,
        {
            "date": payload.date.isoformat(),
            "formatted_date": target_ts.strftime("%d %B %Y"),
            "day_of_week": target_ts.strftime("%A"),
            "is_weekend": bool(target_ts.weekday() >= 5),
            "level": payload.level,
            "block": block_info,
            "timezone": VIZAG_TIMEZONE if block_info else None,
            "weather_source": weather_source,
            "temperature_C": avg_temp,
            "hourly_temperatures": hourly_temperatures,
            "summary": summary,
            "predictions": predictions,
            "hourly_table": hourly_table,
        },
    )


@app.post("/predict")
def predict(payload: PredictRequest):
    """Predict 24-hour load curves using Open-Meteo hourly temperatures for Consumer or manual temperature."""
    status_code, result = _generate_forecast(payload)
    if status_code != 200:
        return JSONResponse(status_code=status_code, content=result)
    return result


@app.get("/export-csv")
def export_csv(
    date: dt_date = Query(..., description="Target forecast date in YYYY-MM-DD format"),
    level: Literal["Consumer", "DT", "Feeder", "Substation", "All"] = Query(default="Consumer"),
    block_id: Optional[str] = Query(default=None),
    temperature: Optional[float] = Query(default=None, ge=-60.0, le=70.0),
):
    """Download the 24-hour forecast table as a CSV attachment."""
    payload = PredictRequest(date=date, level=level, block_id=block_id, temperature=temperature)
    status_code, result = _generate_forecast(payload)
    if status_code != 200:
        return JSONResponse(status_code=status_code, content=result)

    output = io.StringIO()
    writer = csv.writer(output)
    block_obj = result.get("block")
    block_name = str(block_obj["name"]) if isinstance(block_obj, dict) else "N/A"
    block_slug = f"_{block_obj['id']}" if isinstance(block_obj, dict) else ""
    weather_source = str(result.get("weather_source", "manual"))
    hourly_rows = result.get("hourly_table", [])

    if level == "All":
        writer.writerow(["date", "hour", "temperature_C", "Consumer_kW", "DT_kW", "Feeder_kW", "Substation_kW", "weather_source"])
        for row in hourly_rows:
            writer.writerow([
                result["date"],
                f"{int(row['hour']):02d}:00",
                f"{float(row['temperature_C']):.2f}",
                f"{float(row['Consumer']):.2f}",
                f"{float(row['DT']):.2f}",
                f"{float(row['Feeder']):.2f}",
                f"{float(row['Substation']):.2f}",
                weather_source,
            ])
    else:
        writer.writerow(["date", "level", "block", "hour", "temperature_C", "predicted_load_kW", "weather_source"])
        for row in hourly_rows:
            writer.writerow([
                result["date"],
                level,
                block_name,
                f"{int(row['hour']):02d}:00",
                f"{float(row['temperature_C']):.2f}",
                f"{float(row[level]):.2f}",
                weather_source,
            ])

    filename = f"forecast_{level.lower()}{block_slug}_{result['date']}.csv"
    return Response(
        content=output.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
