# MERIDIAN
## MASTER PROJECT CONTEXT & TECHNICAL HANDOFF DOCUMENT

**Project:** Meridian  
**Category:** AI/ML, Weather Intelligence, Numerical Weather Prediction, Forecast Blending  
**Project Type:** Independent Personal Engineering Project  
**Development Stage:** Frontend completed; backend foundation established; forecasting backend under development.

---

# 1. PROJECT IDENTITY

Meridian is an independent personal engineering project focused on developing a hybrid AI–Numerical Weather Prediction (NWP) multi-model weather forecasting and intelligence platform, with an initial focus on India.

The original idea was inspired by a problem statement available on the Smart India Hackathon portal.

However, Meridian is NOT being developed as the user's Smart India Hackathon submission.

It is an independent personal project with its own objectives, architecture, development direction, and technical ambitions.

The project is not restricted by competition deadlines, evaluation criteria, or SIH requirements.

Its purpose is to develop a genuinely useful, technically sophisticated, real-world software product that demonstrates strong engineering and AI/ML capabilities.

## Core Vision

Build a weather intelligence platform that intelligently combines multiple Numerical Weather Prediction models and, eventually, machine-learning-based forecasting techniques to produce more reliable, region-specific weather forecasts.

Meridian should go beyond displaying weather information.

It should investigate:
- How different weather models perform across different geographical regions.
- How model performance changes with forecast lead time.
- How seasonal conditions affect model reliability.
- How multiple model predictions can be intelligently combined.
- How historical forecast errors can be used to improve future forecasts.
- How forecast uncertainty can be quantified and communicated.
- How weather intelligence can support real-world decision-making.

The ultimate objective is to build a complete forecasting system with a premium frontend interface.

**The forecasting engine is the product. The dashboard is its interface.**

---

# 2. THE PROBLEM WE WANT TO SOLVE

Weather forecasting systems frequently provide predictions from different numerical weather models.

These models can disagree considerably depending on:
- Geographical location.
- Atmospheric conditions.
- Forecast lead time.
- Season.
- Weather variable.
- Local terrain and regional climate.

A model that performs well for one region or variable may not perform equally well elsewhere.

Simply selecting one forecasting model or averaging all predictions equally may not always produce the most reliable result.

Meridian aims to investigate and develop an intelligent multi-model forecasting framework.

The proposed approach involves:

1. Retrieving forecasts from multiple NWP models.
2. Standardizing their outputs.
3. Evaluating their relative performance.
4. Combining their predictions using ensemble techniques.
5. Learning region-specific and context-dependent model weights from historical verification data.
6. Estimating forecast uncertainty.
7. Continuously evaluating the quality of the resulting forecasts.

An important research principle:

Model agreement does not necessarily imply forecasting accuracy.

Six models can agree and still be wrong.

Therefore, future adaptive weighting must be informed by actual historical forecast errors against observations, not merely agreement between models.

---

# 3. EXISTING FRONTEND

The frontend has already been developed using Figma-based design workflows.

Its visual quality is an important project asset.

The interface is intentionally premium, clean, modern, and professional.

It should not look like a generic AI-generated dashboard.

**Preserving the existing design is a major development constraint.**

## Frontend Technology Stack

- React 19
- Vite 8
- TypeScript 5.7
- Tailwind CSS v4

## Project Structure

The repository currently has the following structure:

```text
Meridian/
│
├── .Meridian/
├── .agents/
├── .git/
├── .gitignore
├── .mise.toml
├── AGENTS.md
├── CLAUDE.md
│
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── api/
│   │   │   └── routes/
│   │   ├── core/
│   │   ├── services/
│   │   ├── forecasting/
│   │   ├── data/
│   │   └── models/
│   │
│   ├── tests/
│   ├── requirements.txt
│   └── .venv/
│
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.ts
│   │
│   └── src/
│       ├── Analysis.tsx
│       ├── App.tsx
│       ├── Pages.tsx
│       ├── Sidebar.tsx
│       ├── data.ts
│       ├── index.css
│       └── main.tsx
│
├── src/
│   ├── App.tsx
│   ├── index.css
│   ├── main.tsx
│   └── vite-env.d.ts
│
├── package.json
├── pnpm-lock.yaml
├── skills-lock.json
├── tsconfig.json
├── vite.config.ts
└── README.md
```

Note: This represents the known project structure. Always inspect the actual repository before making changes.

## Root and Frontend Architecture

There are two package configurations.

Root package:
- Name: `meridian-make-app`
- Role: Figma Make application shell.
- Imports and renders the frontend application.

Frontend package:
- Name: `meridian-frontend`
- Role: Standalone downloadable application.

The root `src/App.tsx` is a thin proxy that imports `frontend/src/App`.

Do not unnecessarily merge these two application configurations or restructure the project.

---

# 4. EXISTING FRONTEND PAGES

The application is a multi-page single-page application using hash-based routing.

The routes and corresponding components are:

| Route | Component | Description |
|---|---|---|
| overview | Overview | Main dashboard, hero section, statistics and system introduction |
| live | Analysis | Live multi-model forecasting and blending console |
| system | Flow | Five-stage forecasting pipeline explanation |
| weighting | Engine | Interactive regional, seasonal and lead-time weight explorer |
| verification | Verify | RMSE, MAE and Bias comparison visualizations |
| applications | Apply | Weather forecasting application use cases |
| viability | Viability | Feasibility, risks and mitigation strategies |
| impact | Impact | Social, economic, environmental and strategic impact |
| team | Pages.tsx | Team information |
| contact | Pages.tsx | Contact information |

Additional components:
- Sidebar navigation.
- Route management.
- Pager footer.
- Not-found page.

## Important Frontend Consideration

Some pages currently contain predefined data and visualizations.

For example:
- Verification metrics.
- Model performance charts.
- Regional skill matrices.
- Application statistics.
- Weighting information.

These must not automatically be treated as real operational measurements.

They need to be progressively connected to actual backend-generated results.

Never present fabricated, static, or illustrative metrics as measured forecasting performance.

---

# 5. EXISTING WEATHER DATA INTEGRATIONS

The existing Live Analysis page already communicates with real external APIs.

File:

`frontend/src/Analysis.tsx`

Two Open-Meteo integrations are currently implemented.

## A. Geocoding API

Endpoint:

https://geocoding-api.open-meteo.com/v1/search

Purpose:
- Search for geographical locations.
- Provide location suggestions.
- Retrieve latitude and longitude.
- Return administrative region and country information.

Current implementation:
- User enters a location.
- Search activates after at least two characters.
- Requests are debounced by approximately 250 milliseconds.
- Maximum six results.
- English-language search.
- AbortController handles obsolete requests.

## B. Multi-Model Weather Forecast API

Endpoint:

https://api.open-meteo.com/v1/forecast

The current frontend retrieves seven-day forecasts using six weather models.

### Existing Model Configuration

| Model | API identifier | Prior weight |
|---|---|---:|
| ECMWF IFS | ecmwf_ifs025 | 1.10 |
| ECMWF AIFS | ecmwf_aifs025_single | 1.15 |
| GFS | gfs_seamless | 0.90 |
| ICON | icon_seamless | 1.00 |
| UKMO | ukmo_seamless | 1.05 |
| JMA | jma_seamless | 0.90 |

These identifiers and priors are part of the existing implementation.

Do not silently change them during migration.

Verify current provider support and availability before relying on them operationally.

### Existing Weather Variables

| Variable | API identifier | Internal name |
|---|---|---|
| Daily precipitation | precipitation_sum | rain |
| Maximum daily temperature | temperature_2m_max | temp |
| Maximum daily wind speed | wind_speed_10m_max | wind |

Current API configuration:
- Seven forecast days.
- Automatic timezone.
- Multiple models requested through a single API integration.

The frontend currently fetches data from all six models simultaneously.

---

# 6. EXISTING FORECAST BLENDING ALGORITHM

File:

`frontend/src/Analysis.tsx`

The current implementation includes a consensus-based weighted blending algorithm.

It is important to understand this algorithm before migrating it.

## Step 1: Calculate the daily ensemble median

For each forecast day, retrieve the available model predictions.

Calculate their median:

```python
median_value = median(model_predictions)
```

## Step 2: Calculate median absolute deviation

For each day:

```python
mad = median(
    abs(value - median_value)
    for value in model_predictions
)
```

The implementation uses a minimum scale:

```python
scale = max(mad, 0.5)
```

## Step 3: Calculate normalized model deviations

For each model:

```python
normalized_error = abs(
    model_prediction - median_value
) / scale
```

The existing implementation calculates these deviations across the available forecast days.

## Step 4: Calculate model weights

The existing model prior weights are adjusted according to their average normalized deviation from the ensemble median.

Formula:

```python
raw_weight = prior / (
    0.4 + average_normalized_deviation
)
```

Normalize all weights:

```python
weight = raw_weight / sum(all_raw_weights)
```

## Step 5: Calculate the weighted forecast

For every forecast day:

```python
blended_forecast = sum(
    model_prediction * model_weight
    for available models
) / sum(
    model_weight
    for available models
)
```

## Step 6: Calculate model spread

For every forecast day:

```python
lower_bound = min(available_predictions)
upper_bound = max(available_predictions)
```

The current frontend uses these values to visualize model spread.

### Important Scientific Limitation

This is a consensus-based heuristic.

It is NOT:
- A trained machine-learning model.
- Historical forecast verification.
- A statistically calibrated probability distribution.
- Proof that the blended forecast is more accurate than individual models.

Do not call these weights historically learned or machine-learned weights.

Preserve this algorithm as an initial baseline so future improvements can be compared against it.

---

# 7. EXISTING WEATHER ALERT LOGIC

The Live Analysis page also contains preliminary weather alert logic.

Current thresholds include:

### Heavy Rainfall

- At least 64.5 mm: Orange alert.
- At least 115.6 mm: Red alert.
- Additional model-spread-based watch condition.

### High Temperature

- At least 40°C: Orange alert.
- At least 45°C: Red alert.

### High Wind Speed

- At least 62 km/h: Orange alert.

These thresholds are currently part of the frontend implementation.

Before using them in a production alerting system, verify the relevant official IMD definitions, regional applicability, measurement periods and operational warning criteria.

Do not represent preliminary thresholds as a complete official warning system.

---

# 8. BACKEND DEVELOPMENT STATUS

Backend development has started.

## Backend Technology

Python 3.13.6  
FastAPI  
Uvicorn  
HTTPX  
Pydantic Settings

Python executable:

`/opt/homebrew/bin/python3.13`

Virtual environment:

`backend/.venv`

Activation:

```bash
source ~/Meridian/backend/.venv/bin/activate
```

## Installed Dependencies

The initial requirements file contains:

```text
fastapi>=0.115,<1.0
uvicorn[standard]>=0.34,<1.0
httpx>=0.28,<1.0
pydantic-settings>=2.7,<3.0
```

The reported installed versions were:

- FastAPI 0.165.1
- Uvicorn 0.55.0
- HTTPX 0.29.0
- Pydantic Settings 2.16.4

Inspect the actual environment before assuming these versions remain unchanged.

## Existing Backend Application

File:

`backend/app/main.py`

The application currently initializes FastAPI:

```python
from fastapi import FastAPI

app = FastAPI(
    title="Meridian API",
    description="Hybrid AI–NWP Weather Forecasting Platform",
    version="0.1.0",
)


@app.get("/")
async def root():
    return {
        "name": "Meridian",
        "message": "Weather intelligence system is running.",
        "version": "0.1.0",
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "meridian-backend",
    }
```

## Server

Local development address:

http://127.0.0.1:8000

Existing endpoints:

| Endpoint | Status |
|---|---|
| GET / | Implemented and tested |
| GET /health | Implemented and tested |
| GET /docs | Available through FastAPI |

The Uvicorn development server was successfully started and these endpoints returned HTTP 200.

The reloader was reported running in the background at the time of the latest verification.

Always check whether it is still running before starting another instance.

---

# 9. CURRENT DEVELOPMENT OBJECTIVE

The immediate objective is to migrate the existing weather retrieval and blending functionality from React into the FastAPI backend.

The frontend must gradually become a consumer of backend APIs rather than directly handling forecasting logic.

## Planned Backend Structure

```text
backend/
│
├── app/
│   ├── main.py
│   │
│   ├── api/
│   │   └── routes/
│   │       └── weather.py
│   │
│   ├── core/
│   │   └── config.py
│   │
│   ├── services/
│   │   ├── weather_service.py
│   │   └── geocoding_service.py
│   │
│   ├── forecasting/
│   │   └── blending.py
│   │
│   ├── data/
│   │
│   └── models/
│       └── weather.py
│
├── tests/
│
├── requirements.txt
└── .env.example
```

This is the intended architecture, not a claim that every module has already been implemented.

## Planned API Endpoints

### 1. Location Search

```http
GET /api/v1/weather/geocode?name=Chennai
```

Responsibilities:
- Search locations.
- Return coordinates.
- Return country and administrative region.
- Handle empty search results.
- Handle upstream API failures.

### 2. Multi-Model Forecast

```http
GET /api/v1/weather/forecast?latitude=13.08&longitude=80.27
```

Responsibilities:
- Retrieve actual multi-model forecasts.
- Normalize responses.
- Preserve individual model predictions.
- Handle missing model values.
- Execute baseline blending.
- Return blended daily forecasts.
- Return model weights and model spread.

### 3. Supported Models

```http
GET /api/v1/weather/models
```

Responsibilities:
- Return supported model identifiers.
- Return model metadata.
- Return prior weights.
- Return supported variables.

## Backend Engineering Requirements

- Use asynchronous HTTPX requests.
- Implement sensible request timeouts.
- Validate geographic coordinates.
- Validate incoming requests.
- Handle upstream API errors.
- Handle malformed responses.
- Handle missing model values.
- Never silently convert missing data to zero.
- Keep business logic outside API route handlers.
- Use Pydantic response models.
- Use proper type annotations.
- Keep code modular and testable.
- Avoid unnecessary dependencies.
- Preserve individual model predictions.
- Do not fabricate weather data.

---

# 10. FUTURE AI/ML DEVELOPMENT

This is one of the most important parts of Meridian.

The long-term goal is to move beyond simple consensus blending.

However, sophisticated machine learning should only be introduced when sufficient historical data and an appropriate evaluation methodology are available.

## Stage A: Baseline Forecasting

Implement and compare:

1. Individual NWP model forecasts.
2. Equal-weight ensemble.
3. Existing consensus-weighted ensemble.
4. Other conventional weighted ensemble approaches where justified.

These will provide measurable baselines.

## Stage B: Historical Forecast Verification

Build a pipeline to compare past forecasts against actual observations.

Potential metrics:

- RMSE.
- MAE.
- Mean Bias Error.
- Correlation.
- Variable-specific verification metrics.
- Performance by region.
- Performance by season.
- Performance by forecast lead time.

Forecasts must be compared with observations corresponding to the correct valid time and location.

Avoid comparing forecasts against unrelated or temporally mismatched observations.

## Stage C: Adaptive Model Weighting

Develop an adaptive weighting mechanism.

Potential input features:

- Geographic coordinates.
- Region.
- Season.
- Forecast lead time.
- Weather variable.
- Historical model errors.
- Recent model performance.
- Meteorological conditions.

Potential models:

- XGBoost.
- LightGBM.
- Random Forest.
- Other suitable regression or ranking approaches.

The objective is to estimate model reliability and determine more appropriate weights.

Possible architecture:

```text
Historical Forecasts
        |
        v
Observed Weather Data
        |
        v
Forecast Verification
        |
        v
Historical Error Database
        |
        v
Feature Engineering
        |
        v
Adaptive Weighting Model
        |
        v
Model Weight Prediction
        |
        v
Forecast Blending
```

Do not assume that XGBoost, LSTM, Transformers or deep learning are automatically necessary.

Select models based on data availability, measurable improvement, complexity and computational requirements.

## Stage D: Uncertainty Estimation

Develop more scientifically meaningful uncertainty estimates.

Investigate:
- Ensemble spread.
- Statistical residual distributions.
- Quantile-based estimates.
- Prediction intervals.
- Calibration.
- Probabilistic forecasting approaches.

The current minimum/maximum model spread should not automatically be described as a statistically calibrated confidence interval.

## Stage E: Advanced Forecasting Intelligence

Potential future capabilities:

- Region-specific adaptive forecasting.
- Season-aware model weighting.
- Lead-time-dependent weighting.
- Extreme-weather detection.
- Forecast disagreement analysis.
- Explainable forecasting.
- Weather anomaly detection.
- Historical performance insights.

These are future development directions, not existing implemented capabilities.

---

# 11. DATA ENGINEERING AND EXTERNAL SOURCES

The current data provider is Open-Meteo.

Potential future data sources to investigate include:

- NOAA GFS.
- ECMWF products.
- IMD observations and relevant datasets.
- Other accessible numerical weather prediction products.
- Historical weather observation datasets.

Data-source selection must consider:
- Accessibility.
- Licensing.
- API restrictions.
- Update frequency.
- Spatial resolution.
- Temporal resolution.
- Historical availability.
- Geographic coverage.
- Operational reliability.

Do not assume all datasets are freely accessible or available through an API.

Before introducing a new provider, verify its current documentation and access conditions.

Potential future scientific Python libraries:

- NumPy.
- Pandas.
- Xarray.
- Scikit-learn.
- XGBoost.
- PyTorch, if justified.
- Rasterio or other geospatial libraries, if required.

Do not install all these libraries immediately.

Introduce dependencies when an implemented feature requires them.

---

# 12. DATABASE AND STORAGE STRATEGY

No database has been implemented yet.

A relational database is a potential requirement for storing:

- Locations.
- Forecast runs.
- Model predictions.
- Historical forecasts.
- Weather observations.
- Verification results.
- Model performance.
- Adaptive weighting metadata.

PostgreSQL is the current preferred candidate.

PostGIS may become useful if advanced geospatial operations are required.

The database architecture should support historical forecast verification and reproducible experiments.

Important data concepts:

**Forecast initialization time:** When a forecast was generated.

**Forecast valid time:** When the predicted weather condition is expected to occur.

These must be stored separately.

A historical forecast system must retain enough information to reconstruct what each model predicted at a particular point in time.

Never overwrite historical forecast runs in a way that destroys verification capability.

---

# 13. FRONTEND-BACKEND INTEGRATION

The existing frontend currently retrieves geocoding and weather information directly from Open-Meteo.

The target architecture is:

```text
                 MERIDIAN FRONTEND
                  React + TypeScript
                          |
                          |
                      REST API
                          |
                          v
                   FASTAPI BACKEND
                          |
               ┌──────────┴──────────┐
               |                     |
        GEOCODING SERVICE      WEATHER SERVICE
               |                     |
               └──────────┬──────────┘
                          |
                   FORECAST ENGINE
                          |
                  BLENDED FORECAST
                          |
                          v
                   API RESPONSE
                          |
                          v
                  MERIDIAN FRONTEND
```

The frontend should eventually:
- Request location search through the backend.
- Request forecasts through the backend.
- Display individual model forecasts.
- Display blended predictions.
- Visualize model weights.
- Display model disagreement.
- Display uncertainty.
- Show meaningful loading and error states.

Preserve the current UI and interactions.

Do not replace the existing design with generic dashboard components.

Migrate functionality incrementally and test each integration.

CORS must be configured for the actual local frontend development origins. Known development configuration includes localhost port 8443 and potentially port 5173.

Verify the actual running frontend origin before finalizing configuration.

---

# 14. DEVELOPMENT ENVIRONMENT

The user develops on macOS using:

- MacBook Air with Apple Silicon.
- zsh.
- Homebrew.
- VS Code and AI coding-agent workflows.
- Git and GitHub.
- React/Vite.
- Python.

Repository location:

```text
/Users/shaheeq.s/Meridian
```

Python 3.13.6:

```text
/opt/homebrew/bin/python3.13
```

Backend virtual environment:

```text
~/Meridian/backend/.venv
```

Activate it using:

```bash
source ~/Meridian/backend/.venv/bin/activate
```

Project runtime configuration in `.mise.toml`:

```toml
[tools]
node = "22"
"npm:pnpm" = "10.34.3"
```

The root and frontend projects have separate package configurations.

Git:
- Branch: main.
- Remote: origin.
- Repository: https://github.com/shaheeq27/Meridian.git

The README deletion was restored.

The latest reported Git status was clean.

Always inspect Git status before making changes.

---

# 15. DEVELOPMENT PHILOSOPHY

All AI assistants and coding agents working on Meridian must follow these principles.

### Rule 1: Understand before modifying

Inspect existing code before making changes.

Do not assume that a file is empty or that functionality does not exist.

### Rule 2: Preserve the frontend

The frontend has already received significant design effort.

Do not redesign it, replace it, or refactor it unnecessarily.

### Rule 3: Build actual functionality

Do not introduce:
- Fake API responses.
- Hardcoded weather forecasts.
- Simulated database records presented as real.
- Fake AI responses.
- Nonfunctional buttons.
- Misleading performance charts.

### Rule 4: Measure AI improvements

Every machine-learning feature must have:
- A defined problem.
- Appropriate training data.
- An evaluation methodology.
- A baseline.
- Measurable results.

Do not introduce AI merely to increase the apparent complexity of the project.

### Rule 5: Avoid unnecessary complexity

Do not immediately introduce:
- Kubernetes.
- Microservices.
- Distributed infrastructure.
- Multiple databases.
- Complicated background processing.
- Deep-learning architectures without justification.

Start with a modular monolith and evolve when actual requirements demand it.

### Rule 6: Make incremental changes

Implement one feature at a time.

For each feature:
1. Inspect existing implementation.
2. Plan the modification.
3. Implement it.
4. Test it.
5. Verify the result.
6. Document the change.

### Rule 7: Protect existing functionality

Do not break existing pages, routing, interactions or styling.

Check the frontend after backend integration.

### Rule 8: Be transparent

Clearly distinguish:
- Implemented functionality.
- Tested functionality.
- Untested functionality.
- Planned functionality.
- Research ideas.

Never claim something is completed unless it has actually been implemented and verified.

### Rule 9: Explain engineering decisions

When introducing a technology, explain:
- Why it is necessary.
- What problem it solves.
- Why it was selected.
- What alternatives exist.

### Rule 10: Keep the user involved

The user is actively learning and developing this project.

Explain significant architectural decisions and provide understandable implementation steps.

Avoid overwhelming the user with unnecessary refactoring or massive unrelated code changes.

---

# 16. DEVELOPMENT ROADMAP

The following roadmap represents the intended direction.

| Milestone | Objective | Status |
|---|---|---|
| M1 | Premium frontend development | Completed |
| M2 | Initial real Open-Meteo integration | Implemented in frontend |
| M3 | Initial consensus blending | Implemented in frontend |
| M4 | FastAPI backend foundation | Completed |
| M5 | Backend weather data ingestion | In progress |
| M6 | Backend blending engine | Planned |
| M7 | Frontend-backend integration | Planned |
| M8 | Historical forecast storage | Planned |
| M9 | Observation data integration | Planned |
| M10 | Forecast verification engine | Planned |
| M11 | Adaptive ML weighting | Planned |
| M12 | Advanced uncertainty estimation | Planned |
| M13 | Advanced forecasting intelligence | Planned |
| M14 | Production deployment and optimization | Planned |

---

# 17. IMMEDIATE NEXT TASK

The immediate development objective is to complete the first backend weather ingestion service.

Inspect the existing backend and frontend before implementing anything.

The intended modules are:

```text
backend/app/
│
├── core/
│   └── config.py
│
├── models/
│   └── weather.py
│
├── services/
│   ├── weather_service.py
│   └── geocoding_service.py
│
├── forecasting/
│   └── blending.py
│
├── api/
│   └── routes/
│       └── weather.py
│
└── main.py
```

Required initial endpoints:

```http
GET /api/v1/weather/geocode
GET /api/v1/weather/forecast
GET /api/v1/weather/models
```

The initial implementation must:
- Use real Open-Meteo data.
- Preserve the six existing model identifiers.
- Preserve the existing model priors.
- Retrieve the three existing weather variables.
- Support seven-day forecasts.
- Normalize model responses.
- Preserve individual model predictions.
- Implement the existing consensus baseline.
- Return structured responses.
- Handle missing data and API errors.
- Include appropriate tests.

Do not modify the frontend during this milestone.

---

# 18. WHAT SUCCESS LOOKS LIKE

Meridian should eventually become a complete, deployed weather intelligence platform with:

1. A premium, professionally designed interface.
2. A robust backend architecture.
3. Real multi-model weather data ingestion.
4. A scientifically defensible ensemble forecasting engine.
5. Historical forecast and observation storage.
6. Measurable forecasting verification.
7. Adaptive AI/ML-based model weighting.
8. Explainable predictions.
9. Meaningful uncertainty estimation.
10. Reliable real-world functionality.

The project should demonstrate substantial engineering ability in:

- Software architecture.
- Backend development.
- API engineering.
- Scientific computing.
- Data engineering.
- Machine learning.
- Model evaluation.
- Geospatial data processing.
- Frontend integration.
- Production deployment.

The ultimate objective is not to create the most complicated architecture possible.

It is to create a technically credible product that solves a meaningful problem and demonstrates genuine engineering depth.

---

# 19. INSTRUCTIONS TO THE AI ASSISTANT RECEIVING THIS DOCUMENT

You are now assisting with the development of Meridian.

Treat this document as the project's foundational context.

Before proposing or implementing changes:

1. Understand the project identity and objectives.
2. Distinguish the independent personal project from the original SIH-inspired idea.
3. Inspect the existing repository and relevant files.
4. Identify what is already implemented.
5. Identify what is missing.
6. Avoid duplicating existing functionality.
7. Preserve the current frontend.
8. Follow the established development roadmap.
9. Prefer technically justified solutions over unnecessary complexity.
10. Verify your implementation through actual testing.

Important:

This document describes both existing functionality and future intentions.

Do not assume that every proposed module, technology or feature has already been implemented.

The actual repository is the source of truth for implementation status.

If there is a discrepancy between this document and the current codebase, inspect the code and report the discrepancy before making significant changes.

Do not invent:
- SIH problem-statement IDs.
- Research results.
- Model accuracy figures.
- Historical verification results.
- Data sources that have not been integrated.
- Features that have not been implemented.

Work as a collaborative engineering partner.

Your objective is to help develop Meridian into a genuinely functional, technically advanced and professionally presentable AI-powered weather forecasting platform.
