<div align="center">

# 🌦️ Meridian

### Hybrid AI–NWP Multi-Model Weather Forecasting & Verification Platform

**Regional adaptive weighting · Walk-forward out-of-sample verification · Conformal uncertainty intervals · IMD-aligned advisory screening across India**

<br/>

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![Vite](https://img.shields.io/badge/Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind_v4-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-18-4169E1?style=for-the-badge&logo=postgresql&logoColor=white)

![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Render](https://img.shields.io/badge/Render-46E3B7?style=for-the-badge&logo=render&logoColor=black)
![Vercel](https://img.shields.io/badge/Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)

<br/>

[**🏗️ Architecture**](#architecture) · [**🌍 Models**](#models) · [**📊 Performance**](#performance) · [**🔌 API**](#api) · [**🚀 Quick Start**](#quick-start) · [**☁️ Deployment**](#deployment) · [**⚠️ Caveats**](#caveats)

<br/>

<table align="center">
<tr>
<td align="center" width="140"><h2>6</h2><sub>🌐 NWP & AI models</sub></td>
<td align="center" width="140"><h2>5</h2><sub>📍 Benchmark stations</sub></td>
<td align="center" width="140"><h2>3</h2><sub>🌡️ Forecast variables</sub></td>
<td align="center" width="140"><h2>8</h2><sub>🔁 Walk-forward folds</sub></td>
<td align="center" width="140"><h2>0–6</h2><sub>📅 Lead days</sub></td>
</tr>
</table>

</div>

---

## ✨ What Meridian Does

Meridian pulls live forecasts from six global NWP and AI/ML models, learns *which model to trust where and when*, wraps every forecast in calibrated uncertainty bands, and screens results against IMD thresholds, all verified against ERA5 reanalysis with strict walk-forward testing.

<table>
<tr>
<td valign="top" width="33%">

<h3>🧠 M11 · Adaptive Engine</h3>

Blends the six models via <b>Consensus MAD</b>, <b>Adaptive Simplex ML</b> (region- and lead-aware weights), and <b>HistGBR ML</b>.

</td>
<td valign="top" width="33%">

<h3>📐 M12 · Conformal Calibration</h3>

Finite-sample <b>80% and 95% prediction intervals</b> from split-conformal calibration.

</td>
<td valign="top" width="33%">

<h3>🛡️ M13 · Intelligence Engine</h3>

<b>IMD-aligned</b> screening, <b>model-disagreement</b> signals, and anomalies vs a <b>2026 ERA5</b> baseline.

</td>
</tr>
</table>

> **🏆 Adaptive Simplex ML vs. the Equal-Weight Ensemble**: RMSE reduction on 2026 out-of-sample data, derived from the reported (rounded) values.

<table>
<tr>
<td align="center" width="25%"><h3>🌧️ Rainfall</h3><b>11.69 → 11.11 mm</b><br/><sub>≈ 5.0% lower RMSE</sub></td>
<td align="center" width="25%"><h3>🌡️ Max Temp</h3><b>1.29 → 1.12 °C</b><br/><sub>≈ 13.2% lower RMSE</sub></td>
<td align="center" width="25%"><h3>💨 Max Wind</h3><b>3.23 → 2.47 km/h</b><br/><sub>≈ 23.5% lower RMSE</sub></td>
<td align="center" width="25%"><h3>⚡ Day-0 Rain</h3><b>7.77 → 4.76 mm</b><br/><sub>≈ 38.7% lower RMSE</sub></td>
</tr>
</table>

---

<a id="architecture"></a>

## 🏗️ Architecture Overview

```mermaid
flowchart LR
    subgraph CLIENT["🖥️ Client"]
        UI["⚛️ React + Vite + Tailwind v4<br/>#/overview · #/live · #/weighting · #/verification"]
    end

    subgraph SERVER["⚡ FastAPI Backend · uvicorn + TTLCache"]
        API["🔌 REST API<br/>CORS enabled"]
        M11["🧠 M11 Adaptive Engine<br/>Consensus MAD · Adaptive Simplex · HistGBR"]
        M12["📐 M12 Conformal Calibration<br/>80% and 95% prediction intervals"]
        M13["🛡️ M13 Intelligence Engine<br/>IMD screening · disagreement · 2026 ERA5 baseline"]
    end

    OM[("🌐 Open-Meteo APIs<br/>Forecast · Geocoding · Archive · Previous Runs")]
    PG[("🐘 PostgreSQL 18<br/>Alembic + SQLAlchemy Async")]

    UI -->|"REST + CORS"| API
    API -->|"Live 7-day NWP/AI and geocoding"| OM
    API <-->|"Optional runtime reads and scheduled capture"| PG
    API --> M11
    API --> M12
    API --> M13

    classDef client fill:#0ea5e9,stroke:#0369a1,color:#ffffff
    classDef api fill:#009688,stroke:#00695c,color:#ffffff
    classDef engine fill:#8b5cf6,stroke:#5b21b6,color:#ffffff
    classDef store fill:#4169e1,stroke:#1e3a8a,color:#ffffff
    classDef ext fill:#f59e0b,stroke:#b45309,color:#111827
    class UI client
    class API api
    class M11,M12,M13 engine
    class PG store
    class OM ext
```

## 🛰️ Multi-Model Ensemble & Benchmark Network

Meridian ingests **6 deterministic global NWP & AI/ML models** via Open-Meteo for daily **Rainfall (`precipitation_sum`, mm)**, **Max Temperature (`temperature_2m_max`, °C)**, and **Max 10m Wind (`wind_speed_10m_max`, km/h)**:

| Model ID | Display Name | Agency / Origin | Type | Baseline Prior | Role in Meridian |
|---|---|---|---|---:|---|
| `ecmwf_ifs025` | **ECMWF IFS** | 🇪🇺 Europe · ECMWF | Global NWP | `1.10` | Short-range (`0–1 d`) physics anchor |
| `ecmwf_aifs025_single` | **ECMWF AIFS** | 🇪🇺 Europe · ECMWF | **AI / ML** | `1.15` | Medium-range (`4–6 d`) & monsoon rain leader |
| `gfs_seamless` | **GFS** | 🇺🇸 United States · NOAA | Global NWP | `0.90` | Independent US atmospheric setup |
| `icon_seamless` | **ICON** | 🇩🇪 Germany · DWD | Global NWP | `1.00` | Triangular-mesh vertical dynamics & temp stability |
| `ukmo_seamless` | **UKMO · NCUM** | 🇬🇧 United Kingdom · Met Office | Unified NWP | `1.05` | Coastal wind dynamics (same core as India's NCUM) |
| `jma_seamless` | **JMA** | 🇯🇵 Japan · JMA | Global NWP | `0.90` | Asian-basin monsoon & maritime perspective |



| Layer | Stack |
|:--|:--|
| 🖥️ **Frontend** | React · Vite · Tailwind CSS v4 · TypeScript · pnpm |
| ⚡ **Backend** | Python 3.13 · FastAPI · uvicorn · TTLCache |
| 🗄️ **Data** | PostgreSQL 18 · SQLAlchemy (async) · Alembic |
| 🧠 **Modeling** | Consensus MAD · Adaptive Simplex · HistGBR · Split-conformal prediction |
| 🌐 **Sources** | Open-Meteo (Forecast · Geocoding · Archive · Previous Runs) · ERA5 reanalysis |
| ☁️ **Infra** | Docker · Render · Vercel · GitHub Actions |

---

<a id="models"></a>



## 📊 Measured Out-of-Sample Performance

> [!NOTE]
> All figures come from the **2026 walk-forward evaluation** and are read from the artifacts in `backend/artifacts/adaptive_v1/`.

### 🧠 M11 · Forecast Blending Benchmark

```mermaid
flowchart LR
    T["📚 Expanding train<br/>min_train_days = 90"] --> G["🚧 Purge gap<br/>7 days"] --> V["🧪 Test window<br/>30 days"] --> R["🔁 Roll forward<br/>8 folds"]
    R -.-> T
    style G fill:#b91c1c,stroke:#7f1d1d,color:#ffffff
```

Evaluated on **8,365 out-of-sample rows per variable** (`1,195` per lead day `0..6`, `2026-04-08` → `2026-12-02`) against Open-Meteo ERA5 reanalysis (`open_meteo_era5_reanalysis`). Source: [`metrics_report.json`](backend/artifacts/adaptive_v1/metrics_report.json)

⭐ = headline method · **bold** = best in column (MBE: closest to zero)

| Variable | Method | RMSE ↓ | MAE ↓ | MBE → 0 | *r* ↑ |
|:--|:--|:-:|:-:|:-:|:-:|
| 🌧️ **Rainfall (mm)** | Equal-Weight Ensemble | `11.69` | `4.15` | `-0.82` | `0.710` |
| | Consensus MAD Baseline | `11.63` | **`3.96`** | `-1.32` | `0.718` |
| | ⭐ **Adaptive Simplex ML** | **`11.11`** | `4.05` | **`-0.21`** | **`0.741`** |
| | HistGBR ML | `13.07` | `4.37` | `-1.29` | `0.627` |
| 🌡️ **Max Temp (°C)** | Equal-Weight Ensemble | `1.29` | `0.96` | `+0.04` | `0.934` |
| | Consensus MAD Baseline | `1.20` | `0.88` | `-0.10` | `0.944` |
| | ⭐ **Adaptive Simplex ML** | **`1.12`** | **`0.82`** | `+0.07` | **`0.951`** |
| | HistGBR ML | `1.26` | `0.90` | **`+0.03`** | `0.936` |
| 💨 **Max Wind (km/h)** | Equal-Weight Ensemble | `3.23` | `2.50` | `+0.46` | `0.783` |
| | Consensus MAD Baseline | `3.13` | `2.41` | `-0.26` | `0.781` |
| | ⭐ **Adaptive Simplex ML** | **`2.47`** | **`1.83`** | `-0.28` | **`0.835`** |
| | HistGBR ML | `2.59` | `1.94` | **`+0.20`** | `0.813` |

> [!TIP]
> At **Day 0 rainfall** lead time, Adaptive Simplex ML achieved an RMSE of **`4.76 mm`**, versus `7.39 mm` for Consensus MAD and `7.77 mm` for Equal-Weight.

### 📐 M12 · Conformal Uncertainty Calibration

Measured on **7,315 out-of-sample samples per variable** (`2026-05-08` → `2026-12-02`, `purge_gap_days=7`). Raw min/max ensemble spread alone covers `79.8%` (rain), `89.3%` (temp), and `89.2%` (wind); calibrated split-conformal intervals give finite-sample 80% and 95% coverage. Source: [`uncertainty_report.json`](backend/artifacts/adaptive_v1/uncertainty_report.json)

| Variable | Method | 80% Cov (Width) | 95% Cov (Width) | 80% Pinball ↓ |
|:--|:--|:-:|:-:|:-:|
| 🌧️ **Rainfall (mm)** | Consensus MAD | `77.9%` (`13.03 mm`) | `95.3%` (`33.28 mm`) | `1.239` |
| | ⭐ **Adaptive Simplex ML** | **`80.5%`** (`12.65 mm`) | `96.3%` (`32.33 mm`) | **`1.205`** |
| | HistGBR ML | `79.2%` (`13.21 mm`) | `95.5%` (`32.95 mm`) | `1.279` |
| 🌡️ **Max Temp (°C)** | Consensus MAD | `81.1%` (`2.92 °C`) | `96.0%` (`5.12 °C`) | `0.212` |
| | ⭐ **Adaptive Simplex ML** | **`79.1%`** (`2.65 °C`) | `94.6%` (`4.69 °C`) | **`0.205`** |
| | HistGBR ML | `87.8%` (`3.42 °C`) | `97.9%` (`6.28 °C`) | `0.214` |
| 💨 **Max Wind (km/h)** | Consensus MAD | `80.2%` (`7.86 km/h`) | `96.2%` (`13.29 km/h`) | `0.533` |
| | ⭐ **Adaptive Simplex ML** | **`80.4%`** (`5.89 km/h`) | `96.0%` (`10.35 km/h`) | **`0.448`** |
| | HistGBR ML | `78.0%` (`6.00 km/h`) | `93.8%` (`10.27 km/h`) | `0.476` |

The conformal variant chosen per method (`conformal_spread_scaled` or `conformal_residual_quantiles`) is recorded as `selected_variant` in the report.

---

<a id="api"></a>

## 🔌 REST API Reference

| Group | Endpoint | Purpose |
|:--|:--|:--|
| 🩺 **System** | `GET /` · `GET /health` | Basic service liveness |
| | `GET /health/ready` | DB `SELECT 1` readiness + M11/M12 artifact status (`200` when ready or DB-degraded, `503` if required artifacts are missing) |
| ☁️ **Weather** | `GET /api/v1/weather/models` | Supported NWP/AI models, variables, and priors |
| | `GET /api/v1/weather/geocode` | Cached Open-Meteo location search (`name`, `count`, `language`) |
| | `GET /api/v1/weather/forecast` | Cached live 7-day multi-model forecast with blends (`consensus_mad_baseline`, `adaptive_simplex_ml`, `hist_gbr_ml`), conformal intervals, and optional M13 `intelligence` (`include_intelligence=true`) |
| 🗃️ **History** | `GET /api/v1/history/locations` | Benchmark stations with captured snapshot counts |
| | `GET /api/v1/history/runs` | Paginated immutable forecast snapshot runs |
| | `GET /api/v1/history/runs/{run_id}` | Full archived per-model & blended series for one run |
| 🔭 **Observations** | `GET /api/v1/observations/coverage` | Per-station stored ERA5 date bounds and completeness |
| | `GET /api/v1/observations` | Daily reanalysis values filtered by date / variable / source |
| ✅ **Verification** | `GET /api/v1/verification/summary` | Overall RMSE, MAE, MBE, and Pearson *r* across all 8 forecasters |
| | `GET /api/v1/verification/by-lead-time` | Breakdown across Day 0 – Day 6 lead times |
| | `GET /api/v1/verification/by-region` | Stratified by Indian macro-region |
| | `GET /api/v1/verification/by-season` | Stratified by IMD meteorological season |
| | `GET /api/v1/verification/ml-benchmark` | M11 walk-forward OOS metrics & learned region/lead simplex weights |
| | `GET /api/v1/verification/uncertainty-calibration` | M12 OOS conformal coverage, width, and pinball metrics |

---

<a id="quick-start"></a>

## 🚀 Local Development Setup

**📋 Prerequisites:** Python `3.13` · PostgreSQL `18` (running locally, e.g. on `5432` or `5433`) · Node.js · `pnpm`

**1️⃣ Backend & database**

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

**2️⃣ Frontend**

```bash
# From repo root (serves at http://localhost:8443)
pnpm install
pnpm dev

# Or standalone frontend (http://localhost:5173)
./node_modules/.bin/vite frontend
```

**3️⃣ Tests & verification**

```bash
cd backend && .venv/bin/pytest -v tests
./node_modules/.bin/tsc --noEmit
./node_modules/.bin/vite build && ./node_modules/.bin/vite build frontend
```

---

<a id="deployment"></a>

## ☁️ Production Deployment & Automation

| Service | Setup |
|:--|:--|
| 🐳 **Backend · Render** | [`render.yaml`](render.yaml) builds the FastAPI container from [`backend/Dockerfile`](backend/Dockerfile), with health checks at `/health` and readiness at `/health/ready`. Set `DATABASE_URL` and comma-separated `CORS_ORIGINS` (your Vercel origin) in the Render dashboard. |
| ▲ **Frontend · Vercel** | Point Vercel to root directory `frontend/` using [`frontend/vercel.json`](frontend/vercel.json) (`pnpm build`, output `dist`, `vite` framework) and set `VITE_API_BASE_URL` to your deployed backend URL. |
| 🤖 **Daily capture · GitHub Actions** | [`daily-capture.yml`](.github/workflows/daily-capture.yml) runs at `01:30 UTC` (`07:00 IST`): migrate, seed benchmark stations, capture multi-model forecasts, and backfill trailing ERA5 observations. |

> [!IMPORTANT]
> To enable scheduled runs, add `DATABASE_URL` under repository **Settings → Secrets and variables → Actions**. Steps skip safely when it is not configured.

---

<a id="caveats"></a>

## ⚠️ Scientific Caveats & Provenance

> [!WARNING]
> Meridian's advisory screening is **not** an official IMD warning system.

1. **ERA5 reanalysis vs. ground gauges:** Verification and anomaly baselines use `open_meteo_era5_reanalysis` (~0.25° gridded), not point IMD rain gauges or Automatic Weather Stations. Coastal and convective micro-climates can differ from station measurements.
2. **Single-point IMD screening:** M13 applies IMD thresholds (rainfall `64.5 / 115.6 / 204.5 mm`, wind `50 / 62 / 89 km/h`, plus plains/coastal/hilly heat criteria) to single-point daily grid forecasts. Model rainfall spans `00:00–24:00` local time (IMD: `08:30–08:30 IST`), wind is the hourly max 10 m grid speed (not a 3-minute sustained MSW), and official heat/rainfall alerts need multi-station coverage and multi-day persistence.
3. **2026 seasonal reference scope:** Anomalies are measured against stored **2026 seasonal ERA5 averages** within `<= 100 km` of the 5 benchmark stations, not 30-year (`1991–2020`) WMO normals. Locations beyond `100 km` omit anomalies rather than extrapolating.

---

<div align="center">

### 🌦️ Meridian

*Forecasts you can verify, uncertainty you can quantify.*

</div>