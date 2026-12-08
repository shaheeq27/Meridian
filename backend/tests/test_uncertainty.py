from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import FORECAST_MODELS, WEATHER_VARIABLES, Settings, get_settings
from app.forecasting.metrics import get_imd_season
from app.forecasting.ml_dataset import AlignedForecastRow
from app.forecasting.train_adaptive_models import train_and_save_artifacts
from app.forecasting.uncertainty import (
    CalibrationSample,
    ConformalUncertaintyCalibrator,
    compute_conformal_quantiles,
)
from app.main import app, get_http_client


def _make_synthetic_var_rows(
    *,
    variable_id: str,
    start_date: date,
    num_days: int,
) -> list[AlignedForecastRow]:
    rng = np.random.default_rng(123)
    rows: list[AlignedForecastRow] = []
    for day_offset in range(num_days):
        valid_d = start_date + timedelta(days=day_offset)
        base = (
            29.0 + 3.0 * np.sin(2.0 * np.pi * day_offset / 45.0)
            if variable_id == "temp"
            else (
                max(0.0, 6.0 + 7.0 * np.sin(2.0 * np.pi * day_offset / 13.0))
                if variable_id == "rain"
                else 15.0 + 4.0 * np.cos(2.0 * np.pi * day_offset / 21.0)
            )
        )
        obs = float(base + rng.normal(0.0, 1.5))
        if variable_id in ("rain", "wind"):
            obs = max(0.0, obs)

        for lead_day in (0, 2, 5):
            model_values = {
                model.id: (
                    max(0.0, float(base + rng.normal(0.0, 0.4)))
                    if variable_id in ("rain", "wind")
                    else float(base + rng.normal(0.0, 0.4))
                )
                for model in FORECAST_MODELS
            }
            avail = list(model_values.values())
            rows.append(
                AlignedForecastRow(
                    location_id=1,
                    station_code="MAA",
                    macro_region="Peninsula",
                    latitude=13.08,
                    longitude=80.27,
                    run_local_date=valid_d - timedelta(days=lead_day),
                    valid_date=valid_d,
                    lead_time_days=lead_day,
                    season=get_imd_season(valid_d),
                    variable_id=variable_id,
                    observed_value=obs,
                    model_values=model_values,
                    consensus_mad_baseline=float(np.median(avail)),
                    equal_weight_ensemble=float(np.mean(avail)),
                )
            )
    return rows


def _make_sample_open_meteo_payload(*, all_null_last_day: bool = False) -> dict:
    dates = [f"2026-12-0{d}" for d in range(1, 8)]
    daily: dict[str, list] = {"time": dates}
    base = {
        "precipitation_sum": [10.0, 0.0, 5.0, 2.0, 1.2, 8.4, 15.0],
        "temperature_2m_max": [30.1, 29.4, 31.0, 32.2, 32.8, 31.5, 30.0],
        "wind_speed_10m_max": [18.0, 3.0, 16.5, 14.0, 15.2, 20.1, 22.0],
    }
    for var in WEATHER_VARIABLES:
        for idx, model in enumerate(FORECAST_MODELS):
            series: list[float | None] = [
                round(max(0.0, val + 0.25 * (idx - 2)), 2)
                if var.id in ("rain", "wind")
                else round(val + 0.35 * (idx - 2), 2)
                for val in base[var.api_key]
            ]
            if all_null_last_day:
                series[-1] = None
            daily[f"{var.api_key}_{model.id}"] = series

    return {
        "latitude": 13.08,
        "longitude": 80.27,
        "elevation": 16.0,
        "timezone": "Asia/Kolkata",
        "daily": daily,
    }


@pytest.fixture(autouse=True)
def _cleanup_overrides():
    yield
    app.dependency_overrides.clear()


@pytest.mark.no_db
def test_conformal_quantiles_and_finite_sample_coverage() -> None:
    scores = [float(i) for i in range(1, 101)]
    lo80, hi80 = compute_conformal_quantiles(scores, 0.20)
    lo95, hi95 = compute_conformal_quantiles(scores, 0.05)
    assert (lo80, hi80) == (10.0, 91.0)
    assert (lo95, hi95) == (2.0, 99.0)

    rng = np.random.default_rng(42)
    cal_samples: list[CalibrationSample] = []
    eval_samples: list[CalibrationSample] = []
    for idx in range(1800):
        spread = float(rng.uniform(0.5, 4.0))
        pred = 30.0
        obs = pred + float(rng.normal(0.0, 0.8 * spread))
        sample = CalibrationSample(
            method="consensus_mad_baseline",
            variable_id="temp",
            valid_date=date(2026, 1, 1) + timedelta(days=idx // 2),
            lead_time_days=0 if idx % 2 == 0 else 2,
            predicted=pred,
            observed=obs,
            raw_lower=pred - 0.5 * spread,
            raw_upper=pred + 0.5 * spread,
            raw_spread=spread,
        )
        if idx < 900:
            cal_samples.append(sample)
        else:
            eval_samples.append(sample)

    for variant in ("conformal_residual_quantiles", "conformal_spread_scaled"):
        cal = ConformalUncertaintyCalibrator(min_group_samples=60).fit(
            cal_samples,
            default_variant=variant,
        )
        in_80 = 0
        in_95 = 0
        for sample in eval_samples:
            iv = cal.predict_interval(
                method="consensus_mad_baseline",
                variable_id="temp",
                lead_time_days=sample.lead_time_days,
                predicted=sample.predicted,
                spread=sample.raw_spread,
            )
            assert iv is not None
            assert iv.p025 <= iv.p10 <= iv.p90 <= iv.p975
            assert iv.width_80 == pytest.approx(iv.p90 - iv.p10)
            assert iv.width_95 == pytest.approx(iv.p975 - iv.p025)
            in_80 += int(iv.p10 <= sample.observed <= iv.p90)
            in_95 += int(iv.p025 <= sample.observed <= iv.p975)

        assert in_80 / len(eval_samples) >= 0.76
        assert in_95 / len(eval_samples) >= 0.92


@pytest.mark.no_db
def test_physical_bounds_ordering_and_none_blended() -> None:
    samples = []
    for var_id in ("rain", "wind"):
        for idx in range(70):
            # Symmetric [-5, +5] residuals so lower quantile is strongly negative (-5.0).
            residual = -5.0 if idx % 2 == 0 else 5.0
            pred = 2.0
            samples.append(
                CalibrationSample(
                    method="adaptive_simplex_ml",
                    variable_id=var_id,
                    valid_date=date(2026, 6, 1) + timedelta(days=idx),
                    lead_time_days=0,
                    predicted=pred,
                    observed=pred + residual,
                    raw_lower=1.0,
                    raw_upper=3.0,
                    raw_spread=2.0,
                )
            )

    cal = ConformalUncertaintyCalibrator(min_group_samples=60).fit(samples)

    for var_id in ("rain", "wind"):
        # Lead bucket 4-6 has 0 bucket samples so must fall back to global quantiles cleanly.
        iv = cal.predict_interval(
            method="adaptive_simplex_ml",
            variable_id=var_id,
            lead_time_days=5,
            predicted=0.5,
            spread=2.0,
        )
        assert iv is not None
        assert iv.p025 >= 0.0
        assert iv.p10 >= 0.0
        assert iv.p025 <= iv.p10 <= iv.p90 <= iv.p975
        assert iv.width_80 == pytest.approx(iv.p90 - iv.p10)
        assert iv.width_95 == pytest.approx(iv.p975 - iv.p025)

        assert (
            cal.predict_interval(
                method="adaptive_simplex_ml",
                variable_id=var_id,
                lead_time_days=0,
                predicted=None,
                spread=None,
            )
            is None
        )


@pytest.mark.no_db
def test_weather_forecast_uncertainty_and_calibration_endpoint(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "adaptive_v1"
    rows_by_var = {
        var.id: _make_synthetic_var_rows(
            variable_id=var.id,
            start_date=date(2026, 1, 1),
            num_days=180,
        )
        for var in WEATHER_VARIABLES
    }
    train_and_save_artifacts(
        rows_by_var,
        artifacts_dir=artifacts_dir,
        min_train_days=90,
        purge_days=7,
        test_window_days=30,
    )

    payload = _make_sample_open_meteo_payload(all_null_last_day=True)
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json=payload))
    mock_http_client = httpx.AsyncClient(transport=transport)

    configured = Settings(adaptive_artifacts_dir=str(artifacts_dir))
    app.dependency_overrides[get_settings] = lambda: configured
    app.dependency_overrides[get_http_client] = lambda: mock_http_client

    with TestClient(app) as client:
        for method in ("consensus_mad_baseline", "adaptive_simplex_ml", "hist_gbr_ml"):
            resp = client.get(
                "/api/v1/weather/forecast",
                params={"latitude": 13.08, "longitude": 80.27, "blending_method": method},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["blending_method"] == method

            for var_id in ("rain", "temp", "wind"):
                pts = body["variables"][var_id]["blended"]
                # First 6 days carry calibrated uncertainty separate from raw lower/upper spread.
                for pt in pts[:-1]:
                    iv = pt["uncertainty"]
                    assert iv is not None
                    assert iv["p025"] <= iv["p10"] <= iv["p90"] <= iv["p975"]
                    if var_id in ("rain", "wind"):
                        assert iv["p025"] >= 0.0
                        assert iv["p10"] >= 0.0
                # All-null final day preserves blended=None and uncertainty=None.
                assert pts[-1]["blended"] is None
                assert pts[-1]["uncertainty"] is None

        cal_resp = client.get("/api/v1/verification/uncertainty-calibration")
        assert cal_resp.status_code == 200
        cal_json = cal_resp.json()
        assert cal_json["model_version"] == "adaptive_v1"
        assert set(cal_json["variables"].keys()) == {"rain", "temp", "wind"}
        temp_cal = cal_json["variables"]["temp"]["methods"]["consensus_mad_baseline"]
        assert temp_cal["overall"]["raw_spread_coverage"] is not None
        assert temp_cal["overall"]["coverage_80"] is not None
        assert temp_cal["overall"]["coverage_95"] is not None
        assert len(temp_cal["by_lead_bucket"]) == 3
        assert len(temp_cal["variant_comparison"]) == 2

        # Gracefully returns uncertainty=None on forecast and 503 on report when missing.
        missing = Settings(adaptive_artifacts_dir=str(tmp_path / "missing_dir"))
        app.dependency_overrides[get_settings] = lambda: missing
        no_cal_forecast = client.get(
            "/api/v1/weather/forecast",
            params={"latitude": 13.08, "longitude": 80.27},
        )
        assert no_cal_forecast.status_code == 200
        assert no_cal_forecast.json()["variables"]["temp"]["blended"][0]["uncertainty"] is None
        assert client.get("/api/v1/verification/uncertainty-calibration").status_code == 503
