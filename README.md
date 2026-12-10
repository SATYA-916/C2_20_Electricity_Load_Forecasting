# TechBharat C2-20 — AI-Based Multi-Level Electricity Load Forecasting

A FastAPI + Docker web service and interactive UI for 24-hour hierarchical electricity load forecasting across **Consumer**, **Distribution Transformer (DT)**, **Feeder**, and **Substation** levels.

## Features

- **4-Level Hierarchical Forecasting**:
  - **Consumer** (`XGBoost`)
  - **DT** (`XGBoost`)
  - **Feeder** (`XGBoost`)
  - **Substation** (`Random Forest`)
- **Live Vizag Weather Integration (Consumer Level)**:
  - Select from 5 Visakhapatnam (Vizag) areas with stored coordinates (`MVP Colony`, `Gajuwaka`, `Madhurawada`, `Pendurthi`, `Bheemunipatnam`).
  - Fetches 24-hour `temperature_2m` forecasts from **Open-Meteo** in `Asia/Kolkata` timezone and feeds each hour's temperature into the Consumer model.
  - Multi-IP Open-Meteo failover (`_SNIHTTPSConnection`) and a 15-minute in-memory TTL cache to prevent transient connection resets.
  - Automatic fallback to manual temperature input with a clear warning banner if the weather API fails or a date is outside Open-Meteo's range.
- **Interactive Visualization & Safeguards**:
  - Dual-line, dual-axis SVG chart plotting **Consumer Load (kW)** and **Temperature (°C)** with clear legends and hourly tooltips.
  - Predicted load values are clipped to `>= 0.0 kW` before computing total energy (`kWh`), peak load (`kW`), and peak hour.
  - Manual temperature prediction mode for **DT**, **Feeder**, and **Substation** levels.

## Project Structure

```text
techbharat_deployment/
├── main.py                              # FastAPI app, Open-Meteo client, prediction API
├── index.html                           # Single-page UI with dual-line SVG chart & 24h table
├── requirements.txt                     # Python dependencies (pinned for model compatibility)
├── Dockerfile                           # python:3.11-slim + libgomp1 container image
├── .dockerignore
├── README.md
└── models_5f/
    ├── consumer_deployment_model.joblib
    ├── dt_deployment_model.joblib
    ├── feeder_deployment_model.joblib
    ├── substation_deployment_model.joblib
    ├── features_5.joblib                # ["hour", "weekday", "month", "is_weekend", "temperature_C"]
    ├── deployment_winners.csv
    └── deployment_info.json
```

## Vizag Areas (Consumer Level)

| Area / Block | Latitude | Longitude | Timezone |
| --- | ---: | ---: | --- |
| MVP Colony | 17.7414 | 83.3387 | `Asia/Kolkata` |
| Gajuwaka | 17.7000 | 83.2167 | `Asia/Kolkata` |
| Madhurawada | 17.8017 | 83.3533 | `Asia/Kolkata` |
| Pendurthi | 17.8214 | 83.2066 | `Asia/Kolkata` |
| Bheemunipatnam | 17.9075 | 83.4270 | `Asia/Kolkata` |

## API Endpoints

- `GET /` — Serves the interactive HTML frontend (`index.html`).
- `GET /health` — Health check confirming loaded models and features.
- `GET /model-info` — Deployment metadata and validation winners (`deployment_winners.csv`).
- `GET /blocks` — Supported Vizag areas with coordinates and timezone.
- `POST /predict` — Generates 24-hour load predictions and daily summary metrics.

### Example Requests

**Consumer prediction (Open-Meteo 24h weather for Vizag block):**
```bash
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"date": "2026-12-10", "level": "Consumer", "block_id": "mvp_colony"}'
```

**DT / Feeder / Substation (or All levels) with manual temperature:**
```bash
curl -X POST http://localhost:8001/predict \
  -H "Content-Type: application/json" \
  -d '{"date": "2026-12-10", "level": "DT", "temperature": 30.0}'
```

## Run Locally with Docker

```bash
docker build -t techbharat-load-forecast:latest .
docker run -d --name techbharat-load-forecast -p 127.0.0.1:8001:8000 techbharat-load-forecast:latest
```

Then open:
- Web UI: `http://localhost:8001/`
- Interactive API Docs (Swagger): `http://localhost:8001/docs`

*(Binding `127.0.0.1:8001:8000` avoids Windows IPv6 loopback / port `8000` conflicts.)*

## Google Cloud Run Deployment

`Dockerfile` honors Cloud Run's `$PORT` environment variable automatically via `${PORT:-8000}`:

1. Connect this repository in **Cloud Run → Deploy a web service → Continuously deploy from a repository (Cloud Build)**.
2. Set branch to `^main$` and build type to **Dockerfile** (`/Dockerfile`).
3. Recommended container memory: **1 GiB**.
