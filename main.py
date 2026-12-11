import csv
from datetime import date as dt_date, datetime, timedelta, timezone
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
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models_5f"
ASSET_MEANS_PATH = BASE_DIR / "asset_historical_means.csv"

LEVELS = ["Consumer", "DT", "Feeder", "Substation"]
MODEL_FILES = {
    "Consumer": "consumer_deployment_model.joblib",
    "DT": "dt_deployment_model.joblib",
    "Feeder": "feeder_deployment_model.joblib",
    "Substation": "substation_deployment_model.joblib",
}

# Project technical loss multipliers across hierarchy boundaries (from training pipeline):
# Consumer -> DT (+3%), DT -> Feeder (+2%), Feeder -> Substation (+1.5%)
LOSS_CONS_TO_DT = 1.03
LOSS_DT_TO_FDR = 1.02
LOSS_FDR_TO_SUB = 1.015
CUMULATIVE_LOSS_TO_SUB: Dict[str, float] = {
    "Substation": 1.0,
    "Feeder": LOSS_FDR_TO_SUB,
    "DT": LOSS_FDR_TO_SUB * LOSS_DT_TO_FDR,
    "Consumer": LOSS_FDR_TO_SUB * LOSS_DT_TO_FDR * LOSS_CONS_TO_DT,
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

# DISCOM asset hierarchy & historical profile factors loaded from asset_historical_means.csv:
# 2 Substations -> 6 Feeders (3/Substation) -> 18 DTRs (3/Feeder) -> 360 Consumers (20/DTR)
def _format_asset_name(level: str, entity_id: str) -> str:
    """Return a clean human-readable display label for an asset identifier."""
    suffix = entity_id.split("_", 1)[1] if "_" in entity_id else entity_id
    prefix = {"Substation": "Substation", "Feeder": "Feeder", "DT": "DTR", "Consumer": "Consumer"}[level]
    return f"{prefix} {suffix}"


def load_asset_profiles(
    csv_path: Path,
) -> Tuple[
    List[Dict[str, object]],
    List[Dict[str, object]],
    List[Dict[str, object]],
    List[Dict[str, object]],
]:
    """Load historical asset mean loads and derive sibling-normalized hierarchical profile factors."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Required historical asset profile file not found: {csv_path}. "
            "Place asset_historical_means.csv inside techbharat_deployment/."
        )

    means_df = pd.read_csv(csv_path, keep_default_na=False)
    required_cols = {"level", "entity_id", "parent_entity_id", "historical_mean_kW"}
    missing_cols = required_cols - set(means_df.columns)
    if missing_cols:
        raise ValueError(f"asset_historical_means.csv missing required columns: {sorted(missing_cols)}")

    by_level: Dict[str, List[Dict[str, object]]] = {
        "Substation": [],
        "Feeder": [],
        "DT": [],
        "Consumer": [],
    }

    for _, row in means_df.iterrows():
        level = str(row["level"]).strip()
        entity_id = str(row["entity_id"]).strip()
        parent_id = str(row["parent_entity_id"]).strip()
        mean_kw = float(row["historical_mean_kW"])
        if level not in by_level:
            raise ValueError(f"Unknown level '{level}' in asset_historical_means.csv")
        if not np.isfinite(mean_kw) or mean_kw <= 0.0:
            raise ValueError(f"Invalid historical_mean_kW ({mean_kw}) for {entity_id}")

        item: Dict[str, object] = {
            "id": entity_id,
            "name": _format_asset_name(level, entity_id),
            "historical_mean_kW": mean_kw,
        }
        if level != "Substation":
            item["parent_id"] = parent_id
        by_level[level].append(item)

    for level in by_level:
        by_level[level].sort(key=lambda item: str(item["id"]))

    substations = by_level["Substation"]
    feeders = by_level["Feeder"]
    dtrs = by_level["DT"]
    consumers = by_level["Consumer"]

    if not substations or not feeders or not dtrs or not consumers:
        raise ValueError("asset_historical_means.csv must contain assets for Substation, Feeder, DT, and Consumer.")

    level_maps: Dict[str, Dict[str, Dict[str, object]]] = {
        "Substation": {str(item["id"]): item for item in substations},
        "Feeder": {str(item["id"]): item for item in feeders},
        "DT": {str(item["id"]): item for item in dtrs},
        "Consumer": {str(item["id"]): item for item in consumers},
    }

    parent_level_map = {
        "Substation": None,
        "Feeder": "Substation",
        "DT": "Feeder",
        "Consumer": "DT",
    }
    total_counts = {lvl: len(items) for lvl, items in by_level.items()}

    for level in ["Substation", "Feeder", "DT", "Consumer"]:
        parent_level = parent_level_map[level]
        groups: Dict[str, List[Dict[str, object]]] = {}
        for item in by_level[level]:
            parent_key = str(item.get("parent_id", ""))
            if parent_level is not None and parent_key not in level_maps[parent_level]:
                raise ValueError(f"{level} {item['id']} references unknown {parent_level} parent '{parent_key}'.")
            groups.setdefault(parent_key, []).append(item)

        for parent_key, siblings in groups.items():
            sibling_mean_sum = sum(float(s["historical_mean_kW"]) for s in siblings)
            sibling_count = len(siblings)
            parent_discom_share = (
                1.0
                if parent_level is None
                else float(level_maps[parent_level][parent_key]["discom_share"])
            )
            for s in siblings:
                sibling_share = float(s["historical_mean_kW"]) / sibling_mean_sum
                discom_share = parent_discom_share * sibling_share
                s["sibling_share"] = sibling_share
                s["sibling_factor"] = round(sibling_share * sibling_count, 6)
                s["discom_share"] = discom_share
                s["profile_factor"] = round(discom_share * total_counts[level], 6)

    return substations, feeders, dtrs, consumers


SUBSTATIONS, FEEDERS, DTRS, CONSUMERS = load_asset_profiles(ASSET_MEANS_PATH)
DISCOM_TOTAL_CONSUMERS = len(CONSUMERS)
DISCOM_LEVEL_COUNTS: Dict[str, int] = {
    "Substation": len(SUBSTATIONS),
    "Feeder": len(FEEDERS),
    "DT": len(DTRS),
    "Consumer": len(CONSUMERS),
}

_SUB_MAP = {str(item["id"]): item for item in SUBSTATIONS}
_FDR_MAP = {str(item["id"]): item for item in FEEDERS}
_DTR_MAP = {str(item["id"]): item for item in DTRS}
_CONS_MAP = {str(item["id"]): item for item in CONSUMERS}
_CHILD_FEEDERS: Dict[str, List[Dict[str, object]]] = {}
for _f in FEEDERS:
    _CHILD_FEEDERS.setdefault(str(_f["parent_id"]), []).append(_f)
_CHILD_DTRS: Dict[str, List[Dict[str, object]]] = {}
for _d in DTRS:
    _CHILD_DTRS.setdefault(str(_d["parent_id"]), []).append(_d)
_CHILD_CONSUMERS: Dict[str, List[Dict[str, object]]] = {}
for _c in CONSUMERS:
    _CHILD_CONSUMERS.setdefault(str(_c["parent_id"]), []).append(_c)


def get_ist_today() -> dt_date:
    """Return today's calendar date in Asia/Kolkata timezone."""
    try:
        return datetime.now(ZoneInfo(VIZAG_TIMEZONE)).date()
    except ZoneInfoNotFoundError:
        return datetime.now(timezone(timedelta(hours=5, minutes=30))).date()


class WeatherAPIError(Exception):
    """Raised when Open-Meteo weather data cannot be retrieved or parsed."""


class PredictRequest(BaseModel):
    """Input payload for 24-hour hierarchical electricity load forecasting."""

    date: dt_date = Field(..., description="Target forecast date (today or future in YYYY-MM-DD format)")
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
        description="Average temperature in Celsius (used for DT/Feeder/Substation or Consumer fallback)",
    )
    substation_id: Optional[str] = Field(default=None, description="Optional Substation filter (e.g. SUB_01)")
    feeder_id: Optional[str] = Field(default=None, description="Optional Feeder filter (e.g. FDR_01)")
    dt_id: Optional[str] = Field(default=None, description="Optional DTR filter (e.g. DT_001)")
    consumer_id: Optional[str] = Field(default=None, description="Optional Consumer filter (e.g. CONS_0001)")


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


def compute_reconciliation_weights(winners: Dict[str, Dict[str, object]]) -> Tuple[Dict[str, float], str]:
    """Derive cross-level reconciliation weights from validation WAPE in deployment_winners.csv.

    Uses inverse-squared WAPE (1 / WAPE^2) because WAPE is scale-free across hierarchy levels
    on the common Substation boundary. Falls back to equal weights (0.25) if WAPE is absent.
    """
    raw_weights: Dict[str, float] = {}
    for lvl in LEVELS:
        wape = winners.get(lvl, {}).get("WAPE")
        if isinstance(wape, (int, float)) and np.isfinite(float(wape)) and float(wape) > 0.0:
            raw_weights[lvl] = 1.0 / (float(wape) ** 2)

    if len(raw_weights) == len(LEVELS):
        total = sum(raw_weights.values())
        return {lvl: raw_weights[lvl] / total for lvl in LEVELS}, "inverse_wape_squared"

    equal_w = 1.0 / float(len(LEVELS))
    return {lvl: equal_w for lvl in LEVELS}, "equal_fallback"


RECONCILIATION_WEIGHTS, RECONCILIATION_WEIGHT_METHOD = compute_reconciliation_weights(WINNERS)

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
    """Return deployment model metadata, evaluation winners, loss factors, and reconciliation weights."""
    return {
        "deployment_info": DEPLOYMENT_INFO,
        "winners": WINNERS,
        "loss_multipliers": {
            "consumer_to_dt": LOSS_CONS_TO_DT,
            "dt_to_feeder": LOSS_DT_TO_FDR,
            "feeder_to_substation": LOSS_FDR_TO_SUB,
            "cumulative_to_substation": CUMULATIVE_LOSS_TO_SUB,
        },
        "reconciliation": {
            "method": RECONCILIATION_WEIGHT_METHOD,
            "weights": {lvl: round(w, 6) for lvl, w in RECONCILIATION_WEIGHTS.items()},
        },
    }


@app.get("/blocks")
def list_blocks():
    """Return supported Vizag areas with accurate latitude and longitude coordinates."""
    return {
        "timezone": VIZAG_TIMEZONE,
        "today": get_ist_today().isoformat(),
        "blocks": list(VIZAG_BLOCKS.values()),
    }


@app.get("/hierarchy")
def get_hierarchy():
    """Return the DISCOM asset hierarchy for Substation, Feeder, DTR, and Consumer filters."""
    return {
        "substations": SUBSTATIONS,
        "feeders": FEEDERS,
        "dtrs": DTRS,
        "consumers": CONSUMERS,
    }


def _resolve_scope(
    substation_id: Optional[str],
    feeder_id: Optional[str],
    dt_id: Optional[str],
    consumer_id: Optional[str],
) -> Dict[str, object]:
    """Validate hierarchy filters and compute dataset-derived profile factors and asset counts."""
    sub_id = substation_id or None
    fdr_id = feeder_id or None
    dtr_id = dt_id or None
    cons_id = consumer_id or None

    if cons_id is not None:
        if cons_id not in _CONS_MAP:
            raise HTTPException(status_code=400, detail=f"Unknown consumer_id: {cons_id}")
        parent_dt = str(_CONS_MAP[cons_id]["parent_id"])
        if dtr_id and dtr_id != parent_dt:
            raise HTTPException(status_code=400, detail=f"{cons_id} does not belong to {dtr_id}.")
        dtr_id = parent_dt

    if dtr_id is not None:
        if dtr_id not in _DTR_MAP:
            raise HTTPException(status_code=400, detail=f"Unknown dt_id: {dtr_id}")
        parent_fdr = str(_DTR_MAP[dtr_id]["parent_id"])
        if fdr_id and fdr_id != parent_fdr:
            raise HTTPException(status_code=400, detail=f"{dtr_id} does not belong to {fdr_id}.")
        fdr_id = parent_fdr

    if fdr_id is not None:
        if fdr_id not in _FDR_MAP:
            raise HTTPException(status_code=400, detail=f"Unknown feeder_id: {fdr_id}")
        parent_sub = str(_FDR_MAP[fdr_id]["parent_id"])
        if sub_id and sub_id != parent_sub:
            raise HTTPException(status_code=400, detail=f"{fdr_id} does not belong to {sub_id}.")
        sub_id = parent_sub

    if sub_id is not None and sub_id not in _SUB_MAP:
        raise HTTPException(status_code=400, detail=f"Unknown substation_id: {sub_id}")

    if cons_id:
        asset = _CONS_MAP[cons_id]
        counts = {"Substation": 1, "Feeder": 1, "DT": 1, "Consumer": 1}
        scope_type = "asset"
        scope_label = f"{sub_id} / {fdr_id} / {dtr_id} / {cons_id}"
        scope_slug = cons_id.lower()
        discom_share = float(asset["discom_share"])
        profile_factor = float(asset["profile_factor"])
        sibling_factor = float(asset["sibling_factor"])
        historical_mean_kw = round(float(asset["historical_mean_kW"]), 4)
    elif dtr_id:
        asset = _DTR_MAP[dtr_id]
        cons_count = len(_CHILD_CONSUMERS.get(dtr_id, []))
        counts = {"Substation": 1, "Feeder": 1, "DT": 1, "Consumer": cons_count}
        scope_type = "asset"
        scope_label = f"{sub_id} / {fdr_id} / {dtr_id}"
        scope_slug = dtr_id.lower()
        discom_share = float(asset["discom_share"])
        profile_factor = float(asset["profile_factor"])
        sibling_factor = float(asset["sibling_factor"])
        historical_mean_kw = round(float(asset["historical_mean_kW"]), 4)
    elif fdr_id:
        asset = _FDR_MAP[fdr_id]
        child_dtrs = _CHILD_DTRS.get(fdr_id, [])
        cons_count = sum(len(_CHILD_CONSUMERS.get(str(d["id"]), [])) for d in child_dtrs)
        counts = {"Substation": 1, "Feeder": 1, "DT": len(child_dtrs), "Consumer": cons_count}
        scope_type = "asset"
        scope_label = f"{sub_id} / {fdr_id}"
        scope_slug = fdr_id.lower()
        discom_share = float(asset["discom_share"])
        profile_factor = float(asset["profile_factor"])
        sibling_factor = float(asset["sibling_factor"])
        historical_mean_kw = round(float(asset["historical_mean_kW"]), 4)
    elif sub_id:
        asset = _SUB_MAP[sub_id]
        child_fdrs = _CHILD_FEEDERS.get(sub_id, [])
        child_dtrs = [d for f in child_fdrs for d in _CHILD_DTRS.get(str(f["id"]), [])]
        cons_count = sum(len(_CHILD_CONSUMERS.get(str(d["id"]), [])) for d in child_dtrs)
        counts = {"Substation": 1, "Feeder": len(child_fdrs), "DT": len(child_dtrs), "Consumer": cons_count}
        scope_type = "asset"
        scope_label = sub_id
        scope_slug = sub_id.lower()
        discom_share = float(asset["discom_share"])
        profile_factor = float(asset["profile_factor"])
        sibling_factor = float(asset["sibling_factor"])
        historical_mean_kw = round(float(asset["historical_mean_kW"]), 4)
    else:
        counts = dict(DISCOM_LEVEL_COUNTS)
        scope_type = "discom"
        scope_label = "Entire DISCOM"
        scope_slug = "entire_discom"
        discom_share = 1.0
        profile_factor = 1.0
        sibling_factor = 1.0
        historical_mean_kw = round(sum(float(s["historical_mean_kW"]) for s in SUBSTATIONS), 4)

    return {
        "scope_type": scope_type,
        "scope_label": scope_label,
        "scope_slug": scope_slug,
        "consumers_in_scope": counts["Consumer"],
        "scale_factor": round(discom_share, 6),
        "discom_share": discom_share,
        "profile_factor": profile_factor,
        "sibling_factor": sibling_factor,
        "historical_mean_kW": historical_mean_kw,
        "selected": {
            "substation_id": sub_id,
            "feeder_id": fdr_id,
            "dt_id": dtr_id,
            "consumer_id": cons_id,
        },
        "counts": counts,
    }


def _generate_forecast(payload: PredictRequest) -> Tuple[int, Dict[str, object]]:
    """Build 24-hour predictions and summary metrics for the requested level(s) and asset scope."""
    today_ist = get_ist_today()
    if payload.date < today_ist:
        raise HTTPException(
            status_code=422,
            detail=f"Forecast date must be today ({today_ist.isoformat()}) or a future date.",
        )

    scope = _resolve_scope(
        payload.substation_id,
        payload.feeder_id,
        payload.dt_id,
        payload.consumer_id,
    )
    scope_counts: Dict[str, int] = scope["counts"]  # type: ignore[assignment]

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
                detail="Average temperature is required for DT, Feeder, and Substation levels.",
            )
        hourly_temperatures = [round(float(payload.temperature), 2)] * 24

    input_df = build_day_features(payload.date, hourly_temperatures, FEATURES_5)
    target_ts = pd.Timestamp(payload.date)

    # Hierarchical daily-energy reconciliation across all 4 level models on the Substation boundary:
    # 1. Convert each level's raw DISCOM energy to Substation-boundary equivalent using losses:
    #    Consumer -> DT (+3%), DT -> Feeder (+2%), Feeder -> Substation (+1.5%).
    # 2. Combine daily totals using validation WAPE^-2 weights from models_5f/deployment_winners.csv
    #    (equal-weight fallback if validation WAPE is unavailable).
    # 3. Preserve each level model's own 24-hour curve shape scaled cleanly to the reconciled energy target.
    raw_discom_curves: Dict[str, np.ndarray] = {}
    raw_discom_totals: Dict[str, float] = {}
    reconciled_discom_sub_energy = 0.0
    for model_lvl in LEVELS:
        discom_total_assets = int(DISCOM_LEVEL_COUNTS[model_lvl])
        raw_unit = np.clip(MODELS[model_lvl].predict(input_df), 0.0, None)
        raw_discom = raw_unit * discom_total_assets
        raw_sum = float(np.sum(raw_discom))
        raw_discom_curves[model_lvl] = raw_discom
        raw_discom_totals[model_lvl] = round(raw_sum, 2)
        reconciled_discom_sub_energy += RECONCILIATION_WEIGHTS[model_lvl] * (
            raw_sum * CUMULATIVE_LOSS_TO_SUB[model_lvl]
        )

    summary = []
    predictions: Dict[str, List[Dict[str, float]]] = {}
    hourly_matrix: Dict[str, List[float]] = {}
    scope_share = float(scope["discom_share"])
    is_discom_scope = scope["scope_type"] == "discom"

    for level in target_levels:
        # Entire DISCOM on a single selected tab always uses the Substation boundary
        # so its definition and daily total never shift across Substation/Feeder/DT/Consumer tabs,
        # while the 24-hour curve shape comes from the active level's trained model.
        boundary_level = "Substation" if (is_discom_scope and payload.level != "All") else level
        boundary_loss_divisor = CUMULATIVE_LOSS_TO_SUB[boundary_level]
        asset_count = int(scope_counts[boundary_level])

        target_energy_kwh = (reconciled_discom_sub_energy / boundary_loss_divisor) * scope_share
        level_curve = raw_discom_curves[level]
        level_curve_sum = float(np.sum(level_curve))
        if level_curve_sum > 0.0:
            scoped_pred = level_curve * (target_energy_kwh / level_curve_sum)
        else:
            scoped_pred = np.full(24, target_energy_kwh / 24.0, dtype=float)
        rounded_pred = [round(float(val), 2) for val in scoped_pred]
        hourly_matrix[level] = rounded_pred
        predictions[level] = [
            {
                "hour": hour,
                "temperature_C": hourly_temperatures[hour],
                "predicted_load_kW": rounded_pred[hour],
            }
            for hour in range(24)
        ]

        peak_hour = int(np.argmax(scoped_pred))
        total_energy_kwh = round(float(np.sum(scoped_pred)), 2)
        peak_load_kw = round(float(np.max(scoped_pred)), 2)
        winner_meta = WINNERS.get(level, {})
        summary.append(
            {
                "level": level,
                "boundary_level": boundary_level,
                "deployment_model": winner_meta.get("deployment_model", "Unknown"),
                "MAE": winner_meta.get("MAE"),
                "WAPE": winner_meta.get("WAPE"),
                "asset_count": asset_count,
                "total_energy_kWh": total_energy_kwh,
                "peak_load_kW": peak_load_kw,
                "per_asset_total_energy_kWh": round(total_energy_kwh / max(asset_count, 1), 2),
                "per_asset_peak_load_kW": round(peak_load_kw / max(asset_count, 1), 2),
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
            "scope": scope,
            "block": block_info,
            "timezone": VIZAG_TIMEZONE if block_info else None,
            "weather_source": weather_source,
            "temperature_C": avg_temp,
            "hourly_temperatures": hourly_temperatures,
            "reconciliation": {
                "method": RECONCILIATION_WEIGHT_METHOD,
                "weights": {lvl: round(w, 6) for lvl, w in RECONCILIATION_WEIGHTS.items()},
                "loss_to_substation": CUMULATIVE_LOSS_TO_SUB,
                "raw_unreconciled_discom_kWh": raw_discom_totals,
                "discom_boundary": "Substation" if (is_discom_scope and payload.level != "All") else "Level",
            },
            "summary": summary,
            "predictions": predictions,
            "hourly_table": hourly_table,
        },
    )


@app.post("/predict")
def predict(payload: PredictRequest):
    """Predict 24-hour load curves using Open-Meteo hourly temperatures for Consumer or manual average temperature."""
    status_code, result = _generate_forecast(payload)
    if status_code != 200:
        return JSONResponse(status_code=status_code, content=result)
    return result


@app.get("/export-csv")
def export_csv(
    date: dt_date = Query(..., description="Target forecast date (today or future in YYYY-MM-DD format)"),
    level: Literal["Consumer", "DT", "Feeder", "Substation", "All"] = Query(default="Consumer"),
    block_id: Optional[str] = Query(default=None),
    temperature: Optional[float] = Query(default=None, ge=-60.0, le=70.0),
    substation_id: Optional[str] = Query(default=None),
    feeder_id: Optional[str] = Query(default=None),
    dt_id: Optional[str] = Query(default=None),
    consumer_id: Optional[str] = Query(default=None),
):
    """Download the 24-hour forecast table as a CSV attachment."""
    payload = PredictRequest(
        date=date,
        level=level,
        block_id=block_id,
        temperature=temperature,
        substation_id=substation_id,
        feeder_id=feeder_id,
        dt_id=dt_id,
        consumer_id=consumer_id,
    )
    status_code, result = _generate_forecast(payload)
    if status_code != 200:
        return JSONResponse(status_code=status_code, content=result)

    output = io.StringIO()
    writer = csv.writer(output)
    block_obj = result.get("block")
    block_name = str(block_obj["name"]) if isinstance(block_obj, dict) else "N/A"
    block_slug = f"_{block_obj['id']}" if isinstance(block_obj, dict) else ""
    scope_obj = result.get("scope", {})
    scope_label = str(scope_obj.get("scope_label", "Entire DISCOM"))
    scope_slug = str(scope_obj.get("scope_slug", "entire_discom"))
    weather_source = str(result.get("weather_source", "manual"))
    hourly_rows = result.get("hourly_table", [])

    if level == "All":
        writer.writerow(["date", "scope", "hour", "temperature_C", "Consumer_kW", "DT_kW", "Feeder_kW", "Substation_kW", "weather_source"])
        for row in hourly_rows:
            writer.writerow([
                result["date"],
                scope_label,
                f"{int(row['hour']):02d}:00",
                f"{float(row['temperature_C']):.2f}",
                f"{float(row['Consumer']):.2f}",
                f"{float(row['DT']):.2f}",
                f"{float(row['Feeder']):.2f}",
                f"{float(row['Substation']):.2f}",
                weather_source,
            ])
    else:
        writer.writerow(["date", "level", "scope", "block", "hour", "temperature_C", "predicted_load_kW", "weather_source"])
        for row in hourly_rows:
            writer.writerow([
                result["date"],
                level,
                scope_label,
                block_name,
                f"{int(row['hour']):02d}:00",
                f"{float(row['temperature_C']):.2f}",
                f"{float(row[level]):.2f}",
                weather_source,
            ])

    filename = f"forecast_{level.lower()}_{scope_slug}{block_slug}_{result['date']}.csv"
    return Response(
        content=output.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
