<div align="center">

# Meridian

### Hybrid AI–NWP Multi-Model Weather Forecasting & Verification Platform

**Regional adaptive weighting, walk-forward out-of-sample verification, conformal uncertainty intervals, and IMD-aligned advisory screening across India.**

</div>

---

## Architecture Overview

```mermaid
flowchart LR
    UI["React + Vite + Tailwind v4<br/>(#/overview · #/live · #/weighting · #/verification)"] -->|REST + CORS| API["FastAPI Backend<br/>(uvicorn + TTLCache)"]
    API -->|Live 7-Day NWP/AI<br/>& Geocoding| OM["Open-Meteo APIs<br/>(Forecast · Geocoding · Archive · Previous Runs)"]
    API -->|Optional Runtime Reads<br/>& Scheduled Capture| PG[("PostgreSQL 18<br/>(Alembic + SQLAlchemy Async)")]
    API --> M11["M11 Adaptive Engine<br/>(Consensus MAD · Adaptive Simplex · HistGBR)"]
    API --> M12["M12 Conformal Calibration<br/>(80% & 95% Prediction Intervals)"]
    API --> M13["M13 Intelligence Engine<br/>(IMD Screening · Disagreement · 2026 ERA5 Baseline)"]
```

### Multi-Model Ensemble & Benchmark Network

Meridian queries **6 deterministic global NWP & AI/ML models** via Open-Meteo for daily **Rainfall (`precipitation_sum`, mm)**, **Max Temperature (`temperature_2m_max`, °C)**, and **Max 10m Wind (`wind_speed_10m_max`, km/h)**:

| Model ID | Name | Category | Baseline Prior |
|---|---|---|---|
| `ecmwf_ifs025` | ECMWF IFS | Global NWP | `1.10` |
| `ecmwf_aifs025_single` | ECMWF AIFS | AI / ML | `1.15` |
| `gfs_seamless` | GFS | Global NWP | `0.90` |
| `icon_seamless` | ICON | Global NWP | `1.00` |
| `ukmo_seamless` | UKMO · NCUM | Unified Model | `1.05` |
| `jma_seamless` | JMA | Global NWP | `0.90` |

Continuous historical archival, ERA5 reanalysis ingestion, and walk-forward verification run across **5 canonical Indian benchmark stations**:
`GAU` Guwahati (North-East), `BOM` Mumbai (West coast), `MAA` Chennai (Peninsula), `DEL` New Delhi (Indo-Gangetic), and `BBI` Bhubaneswar (East coast).

---

## Measured Out-of-Sample Performance (2026 Walk-Forward Evaluation)

### M11 Forecast Blending Benchmark

Measured across **8 expanding walk-forward folds** (`2026-04-08` to `2026-12-02`, `min_train_days=90`, `purge_gap_days=7`, `test_window_days=30`) on **8,365 out-of-sample rows per variable** (`1,195` per lead day `0..6`) against Open-Meteo ERA5 reanalysis (`open_meteo_era5_reanalysis`). Source: `backend/artifacts/adaptive_v1/metrics_report.json`.

| Variable | Method | RMSE | MAE | MBE | Correlation (*r*) |
|---|---|---|---|---|---|
| **Rainfall (mm)** | Equal-Weight Ensemble | `11.69` | `4.15` | `-0.82` | `0.710` |
| | Consensus MAD Baseline | `11.63` | `3.96` | `-1.32` | `0.718` |
| | **Adaptive Simplex ML** | **`11.11`** | `4.05` | **`-0.21`** | **`0.741`** |
| | HistGBR ML | `13.07` | `4.37` | `-1.29` | `0.627` |
| **Max Temp (°C)** | Equal-Weight Ensemble | `1.29` | `0.96` | `+0.04` | `0.934` |
| | Consensus MAD Baseline | `1.20` | `0.88` | `-0.10` | `0.944` |
| | **Adaptive Simplex ML** | **`1.12`** | **`0.82`** | `+0.07` | **`0.951`** |
| | HistGBR ML | `1.26` | `0.90` | `+0.03` | `0.936` |
| **Max Wind (km/h)** | Equal-Weight Ensemble | `3.23` | `2.50` | `+0.46` | `0.783` |
| | Consensus MAD Baseline | `3.13` | `2.41` | `-0.26` | `0.781` |
| | **Adaptive Simplex ML** | **`2.47`** | **`1.83`** | `-0.28` | **`0.835`** |
| | HistGBR ML | `2.59` | `1.94` | `+0.20` | `0.813` |

*(At Day 0 rainfall lead time, Adaptive Simplex ML achieved RMSE `4.76 mm` vs `7.39 mm` Consensus MAD and `7.77 mm` Equal-Weight.)*

### M12 Conformal Uncertainty Calibration

Measured out-of-sample across **7,315 samples per variable** (`2026-05-08` to `2026-12-02`, `purge_gap_days=7`). Raw min/max ensemble spread alone covers `79.8%` (rain), `89.3%` (temp), and `89.2%` (wind). Calibrated split-conformal intervals provide finite-sample 80% and 95% coverage (`backend/artifacts/adaptive_v1/uncertainty_report.json`):

| Variable | Method (`selected_variant`) | 80% Cov (Width) | 95% Cov (Width) | 80% Pinball Loss |
|---|---|---|---|---|
| **Rainfall (mm)** | Consensus MAD (`conformal_spread_scaled`) | `77.9%` (`13.03 mm`) | `95.3%` (`33.28 mm`) | `1.239` |
| | **Adaptive Simplex ML** (`conformal_spread_scaled`) | **`80.5%`** (`12.65 mm`) | `96.3%` (`32.33 mm`) | **`1.205`** |
| | HistGBR ML (`conformal_spread_scaled`) | `79.2%` (`13.21 mm`) | `95.5%` (`32.95 mm`) | `1.279` |
| **Max Temp (°C)** | Consensus MAD (`conformal_residual_quantiles`) | `81.1%` (`2.92 °C`) | `96.0%` (`5.12 °C`) | `0.212` |
| | **Adaptive Simplex ML** (`conformal_residual_quantiles`) | **`79.1%`** (`2.65 °C`) | `94.6%` (`4.69 °C`) | **`0.205`** |
| | HistGBR ML (`conformal_residual_quantiles`) | `87.8%` (`3.42 °C`) | `97.9%` (`6.28 °C`) | `0.214` |
| **Max Wind (km/h)** | Consensus MAD (`conformal_spread_scaled`) | `80.2%` (`7.86 km/h`) | `96.2%` (`13.29 km/h`) | `0.533` |
| | **Adaptive Simplex ML** (`conformal_residual_quantiles`) | **`80.4%`** (`5.89 km/h`) | `96.0%` (`10.35 km/h`) | **`0.448`** |
| | HistGBR ML (`conformal_residual_quantiles`) | `78.0%` (`6.00 km/h`) | `93.8%` (`10.27 km/h`) | `0.476` |

---

## REST API Reference

| Group | Method & Path | Purpose |
|---|---|---|
| **System** | `GET /`, `GET /health` | Basic service liveness |
| | `GET /health/ready` | DB `SELECT 1` readiness + status of M11/M12 artifacts (`200` when ready/DB-degraded, `503` if required artifacts missing) |
| **Weather** | `GET /api/v1/weather/models` | Supported NWP/AI models, variables, and priors |
| | `GET /api/v1/weather/geocode` | Cached Open-Meteo location search (`name`, `count`, `language`) |
| | `GET /api/v1/weather/forecast` | Cached live 7-day multi-model forecast, blending (`consensus_mad_baseline`, `adaptive_simplex_ml`, `hist_gbr_ml`), conformal intervals, and optional M13 `intelligence` (`include_intelligence=true`) |
| **History** | `GET /api/v1/history/locations` | Benchmark stations with captured snapshot counts |
| | `GET /api/v1/history/runs` | Paginated immutable forecast snapshot runs |
| | `GET /api/v1/history/runs/{run_id}` | Full archived per-model & blended series for one run |
| **Observations** | `GET /api/v1/observations/coverage` | Per-station stored ERA5 date bounds and completeness |
| | `GET /api/v1/observations` | Station-level daily reanalysis values filtered by date/variable/source |
| **Verification** | `GET /api/v1/verification/summary` | Overall RMSE, MAE, MBE, and Pearson *r* across all 8 forecasters |
| | `GET /api/v1/verification/by-lead-time` | Verification breakdown across Day 0 – Day 6 lead times |
| | `GET /api/v1/verification/by-region` | Verification stratified by Indian macro-region |
| | `GET /api/v1/verification/by-season` | Verification stratified by IMD meteorological season |
| | `GET /api/v1/verification/ml-benchmark` | M11 walk-forward OOS metrics & learned region/lead simplex weights |
| | `GET /api/v1/verification/uncertainty-calibration` | M12 OOS conformal coverage, width, and pinball metrics |

---

## Local Development Setup

### Prerequisites
- Python `3.13`, PostgreSQL `18` (running locally, e.g. on `5432` or `5433`), Node.js, and `pnpm`.

### 1. Backend & Database
```bash
cd backend
cp .env.example .env
# Edit DATABASE_URL / TEST_DATABASE_URL in backend/.env for your local PostgreSQL instance

python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

alembic upgrade head
python -m app.data.seed_locations

uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 2. Frontend
```bash
# From repo root (serves at http://localhost:8443)
pnpm install
pnpm dev

# Or standalone frontend (http://localhost:5173)
./node_modules/.bin/vite frontend
```

### 3. Tests & Verification
```bash
cd backend && .venv/bin/pytest -v tests
./node_modules/.bin/tsc --noEmit
./node_modules/.bin/vite build && ./node_modules/.bin/vite build frontend
```

---

## Production Deployment & Automation

* **Backend (Docker / Render Blueprint):** [render.yaml](file:///Users/shaheeq.s/Meridian/render.yaml) configures the containerized FastAPI service from [backend/Dockerfile](file:///Users/shaheeq.s/Meridian/backend/Dockerfile) with health checks at `/health` (and readiness at `/health/ready`). Configure `DATABASE_URL` and comma-separated `CORS_ORIGINS` (for your Vercel origin) in the Render dashboard.
* **Frontend (Vercel SPA):** Point Vercel to root directory `frontend/` using [frontend/vercel.json](file:///Users/shaheeq.s/Meridian/frontend/vercel.json) (`pnpm build`, output `dist`, `vite` framework) and set `VITE_API_BASE_URL` to your deployed backend URL.
* **Scheduled Daily Capture (GitHub Actions):** [.github/workflows/daily-capture.yml](file:///Users/shaheeq.s/Meridian/.github/workflows/daily-capture.yml) runs daily at `01:30 UTC` (`07:00 IST`) to migrate, seed benchmark stations, capture daily multi-model forecasts, and backfill trailing ERA5 observations. Add `DATABASE_URL` under repository **Settings → Secrets and variables → Actions** to enable scheduled execution (steps skip safely when unconfigured).

---

## Scientific Caveats & Provenance

1. **ERA5 Reanalysis vs. Ground Gauges:** Verification and anomaly baselines use `open_meteo_era5_reanalysis` (~0.25° gridded reanalysis), not point IMD rain gauges or Automatic Weather Stations. Coastal and convective micro-climates can differ from station measurements.
2. **Single-Point IMD Screening Advisories:** M13 advisories apply official IMD numerical thresholds (`64.5 / 115.6 / 204.5 mm` rainfall, `50 / 62 / 89 km/h` wind, and plains/coastal/hilly heat criteria) to single-point daily grid forecasts and are explicitly **not** official IMD warnings. Model rainfall spans `00:00–24:00` local time (vs. IMD's `08:30–08:30 IST` observational day), wind reflects hourly max 10m grid speed (vs. 3-minute sustained MSW), and official heat/rainfall alerts require multi-station coverage and multi-day persistence.
3. **2026 Seasonal Reference Scope:** Forecast anomaly context reports differences against stored **2026 seasonal ERA5 averages** within `<= 100 km` of the 5 benchmark stations—not 30-year (`1991–2020`) WMO climatological normals. Locations outside `100 km` omit anomalies rather than extrapolating.
