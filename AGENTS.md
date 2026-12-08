# Meridian Workspace Guide

Hybrid AI–NWP Weather Forecasting Platform with a React/Vite/Tailwind CSS v4 frontend and a FastAPI + PostgreSQL 18 backend.

## Repository Structure

- `frontend/src/` — Primary frontend application source:
  - `App.tsx` (`#/overview`, `#/weighting`, `#/verification`, router)
  - `Analysis.tsx` (`#/live` multi-model forecast UI, conformal uncertainty bands, M13 intelligence)
  - `Pages.tsx` (Methodology & FAQ copy), `Sidebar.tsx`, `data.ts`, `api.ts` (typed REST client)
  - `index.css` (Tailwind CSS v4 theme tokens)
- `src/` — Thin root wrapper (`src/App.tsx` re-exports `../frontend/src/App`; `src/index.css` imports `../frontend/src/index.css`).
- `backend/app/` — FastAPI backend:
  - `core/` (`config.py`, `cache.py`, `dependencies.py`, `exceptions.py`)
  - `api/routes/` (`weather.py`, `history.py`, `observations.py`, `verification.py`)
  - `data/` (`database.py`, `db_models.py`, `repository.py`, `observation_repository.py`, `verification_repository.py`, ingestion scripts)
  - `forecasting/` (`blending.py`, `metrics.py`, `ml_dataset.py`, `adaptive_weighting.py`, `uncertainty.py`, `intelligence.py`, `train_adaptive_models.py`)
  - `artifacts/adaptive_v1/` (trained `.joblib` weights/calibrators and walk-forward `metrics_report.json` / `uncertainty_report.json`)
- Deployment & automation: `render.yaml`, `backend/Dockerfile`, `backend/.dockerignore`, `frontend/vercel.json`, `.github/workflows/daily-capture.yml`.

## Local Ports & Processes

- Root Vite dev server: `8443` (`pnpm dev`, also built to `dist/`)
- Standalone Vite dev/build (`frontend/`): `5173` (`./node_modules/.bin/vite build frontend` -> `frontend/dist/`)
- FastAPI backend (`uvicorn app.main:app`): `8000`
- Local PostgreSQL 18: configured in `backend/.env` (port `5433` locally, `5432` default) with databases `meridian` and `meridian_test`

## Standard Verification Commands

- Backend tests: `cd backend && .venv/bin/pytest -v tests`
- TypeScript checks (root + standalone):
  - `./node_modules/.bin/tsc --noEmit`
  - `./node_modules/.bin/tsc --noEmit --jsx react-jsx --target ES2020 --module ESNext --moduleResolution bundler --strict --skipLibCheck frontend/src/main.tsx`
- Production Vite builds: `./node_modules/.bin/vite build && ./node_modules/.bin/vite build frontend`

## Guardrails & Constraints

- Preserve existing UI layout, Sidebar navigation, hash routing, and Tailwind v4 design tokens (`--ink`, `--paper`, `--saffron`, `--tide`, `--color-storm`, `border-line`).
- Preserve backward compatibility on all `/`, `/health`, `/health/ready`, `/api/v1/weather/*`, `/api/v1/history/*`, `/api/v1/observations/*`, and `/api/v1/verification/*` endpoints; keep `consensus_mad_baseline` as the default forecast blending method unless explicitly requested.
- Never fabricate climatology/metrics, coalesce `None` observations or predictions to `0.0`, mislabel ERA5 reanalysis as IMD ground gauges, or present single-point model advisories as official IMD warnings.
- Never commit `backend/.env` or expose real database credentials or secrets.
