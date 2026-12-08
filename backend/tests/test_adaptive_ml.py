from datetime import date, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import FORECAST_MODELS, WEATHER_VARIABLES, Settings, get_settings
from app.forecasting.adaptive_weighting import (
    AdaptiveSimplexWeighter,
    GradientBoostedPostProcessor,
)
from app.forecasting.metrics import get_imd_season
from app.forecasting.ml_dataset import (
    MODEL_IDS,
    AlignedForecastRow,
    build_feature_batch,
    resolve_nearest_macro_region,
)
from app.forecasting.train_adaptive_models import (
    generate_walk_forward_folds,
    train_and_save_artifacts,
)
from app.main import app, get_http_client


def _make_synthetic_ml_rows(
    *,
    variable_id: str,
    start_date: date,
    num_days: int,
    macro_region: str = "Peninsula",
    station_code: str = "MAA",
    latitude: float = 13.08,
    longitude: float = 80.27,
    lead_days_list: tuple[int, ...] = (0, 2, 5),
    missing_aifs_every: int = 0,
) -> list[AlignedForecastRow]:
    rng = np.random.default_rng(42)
    rows: list[AlignedForecastRow] = []

    for day_offset in range(num_days):
        valid_d = start_date + timedelta(days=day_offset)
        base_signal = (
            28.0 + 4.0 * np.sin(2.0 * np.pi * day_offset / 60.0)
            if variable_id == "temp"
            else (
                max(0.0, 5.0 + 8.0 * np.sin(2.0 * np.pi * day_offset / 17.0))
                if variable_id == "rain"
                else 14.0 + 3.0 * np.cos(2.0 * np.pi * day_offset / 19.0)
            )
        )
        obs = float(base_signal + rng.normal(0.0, 0.3))
        if variable_id == "rain":
            obs = max(0.0, obs)

        for lead_day in lead_days_list:
            # Make ecmwf_ifs025 closest to truth and other models noisier/biased.
            ifs_val = float(base_signal + rng.normal(0.0, 0.35))
            aifs_val: float | None = float(base_signal - 0.6 + rng.normal(0.0, 0.6))
            if missing_aifs_every > 0 and (day_offset % missing_aifs_every == 0):
                aifs_val = None

            model_values: dict[str, float | None] = {
                "ecmwf_ifs025": max(0.0, ifs_val) if variable_id == "rain" else ifs_val,
                "ecmwf_aifs025_single": (
                    max(0.0, aifs_val) if (aifs_val is not None and variable_id == "rain") else aifs_val
                ),
                "gfs_seamless": float(base_signal + 2.5 + rng.normal(0.0, 2.2)),
                "icon_seamless": float(base_signal - 1.5 + rng.normal(0.0, 1.8)),
                "ukmo_seamless": float(base_signal + 1.8 + rng.normal(0.0, 2.4)),
                "jma_seamless": float(base_signal - 2.2 + rng.normal(0.0, 2.5)),
            }
            if variable_id == "rain":
                model_values = {
                    k: (max(0.0, v) if v is not None else None)
                    for k, v in model_values.items()
                }

            avail = [v for v in model_values.values() if v is not None]
            eq_mean = float(sum(avail) / len(avail))
            mad_baseline = float(np.median(avail))

            rows.append(
                AlignedForecastRow(
                    location_id=1,
                    station_code=station_code,
                    macro_region=macro_region,
                    latitude=latitude,
                    longitude=longitude,
                    run_local_date=valid_d - timedelta(days=lead_day),
                    valid_date=valid_d,
                    lead_time_days=lead_day,
                    season=get_imd_season(valid_d),
                    variable_id=variable_id,
                    observed_value=obs,
                    model_values=model_values,
                    consensus_mad_baseline=mad_baseline,
                    equal_weight_ensemble=eq_mean,
                )
            )
    return rows


def _make_sample_open_meteo_payload(*, all_null_last_day: bool = False) -> dict:
    dates = [f"2026-12-0{d}" for d in range(1, 8)]
    daily: dict[str, list] = {"time": dates}
    base = {
        "precipitation_sum": [12.0, 24.5, 5.0, 0.0, 1.2, 8.4, 15.0],
        "temperature_2m_max": [30.1, 29.4, 31.0, 32.2, 32.8, 31.5, 30.0],
        "wind_speed_10m_max": [18.0, 24.0, 16.5, 14.0, 15.2, 20.1, 22.0],
    }
    for var in WEATHER_VARIABLES:
        for idx, model in enumerate(FORECAST_MODELS):
            series: list[float | None] = [
                round(max(0.0, val + 0.3 * (idx - 2)), 2) if var.id == "rain" else round(val + 0.4 * (idx - 2), 2)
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
def test_walk_forward_folds_strict_purge_gap_zero_leakage(tmp_path: Path) -> None:
    folds = generate_walk_forward_folds(
        date(2026, 1, 1),
        date(2026, 12, 2),
        min_train_days=90,
        purge_days=7,
        test_window_days=30,
    )
    assert len(folds) == 8
    for fold in folds:
        assert fold.train_end_date <= fold.cutoff_date - timedelta(days=7)
        assert fold.test_start_date > fold.cutoff_date
        assert fold.train_end_date <= fold.test_start_date - timedelta(days=7)

    rows_by_var = {
        var.id: _make_synthetic_ml_rows(
            variable_id=var.id,
            start_date=date(2026, 1, 1),
            num_days=160,
            lead_days_list=(0, 3),
        )
        for var in WEATHER_VARIABLES
    }
    report, _simplex, _gbr = train_and_save_artifacts(
        rows_by_var,
        artifacts_dir=tmp_path,
        min_train_days=90,
        purge_days=7,
        test_window_days=30,
    )

    assert report.fold_count == 3
    for var_bench in report.variables.values():
        assert len(var_bench.overall) == 4
        assert {row.method for row in var_bench.overall} == {
            "equal_weight_ensemble",
            "consensus_mad_baseline",
            "adaptive_simplex_ml",
            "hist_gbr_ml",
        }
        # All 4 methods must be scored on the identical out-of-sample row count.
        sample_counts = {row.sample_count for row in var_bench.overall}
        assert len(sample_counts) == 1
        for fold_summary in var_bench.folds:
            assert fold_summary.train_end_date <= fold_summary.test_start_date - timedelta(days=7)


@pytest.mark.no_db
def test_feature_builder_imputes_missing_without_zero_and_preserves_nan() -> None:
    row = AlignedForecastRow(
        location_id=1,
        station_code="MAA",
        macro_region="Peninsula",
        latitude=13.08,
        longitude=80.27,
        run_local_date=date(2026, 11, 10),
        valid_date=date(2026, 11, 11),
        lead_time_days=1,
        season="Post-monsoon",
        variable_id="temp",
        observed_value=31.0,
        model_values={
            "ecmwf_ifs025": 30.0,
            "ecmwf_aifs025_single": None,
            "gfs_seamless": 32.0,
            "icon_seamless": 31.0,
            "ukmo_seamless": 29.0,
            "jma_seamless": 33.0,
        },
        consensus_mad_baseline=31.0,
        equal_weight_ensemble=31.0,
    )
    batch = build_feature_batch("temp", [row])
    assert batch.X.shape == (1, len(batch.feature_names))
    assert np.isnan(batch.X_models_raw[0, 1])
    assert batch.X_missing_mask[0, 1] == 1.0
    # Available models [30, 32, 31, 29, 33] mean = 31.0 (must never impute missing as 0.0).
    assert batch.X_models_imputed[0, 1] == pytest.approx(31.0)
    aifs_diff_idx = batch.feature_names.index("aifs_minus_mean")
    assert np.isnan(batch.X[0, aifs_diff_idx])
    assert resolve_nearest_macro_region(18.52, 73.85) == "West coast"
    assert resolve_nearest_macro_region(51.50, -0.12) is None


@pytest.mark.no_db
def test_adaptive_simplex_weighter_constraints_group_fallback_and_clamping() -> None:
    peninsula_rows = _make_synthetic_ml_rows(
        variable_id="temp",
        start_date=date(2026, 1, 1),
        num_days=90,
        macro_region="Peninsula",
        lead_days_list=(0,),
    )
    east_rows = _make_synthetic_ml_rows(
        variable_id="temp",
        start_date=date(2026, 1, 1),
        num_days=20,
        macro_region="East coast",
        station_code="BBI",
        latitude=20.30,
        longitude=85.82,
        lead_days_list=(0,),
    )
    batch = build_feature_batch("temp", peninsula_rows + east_rows)
    weighter = AdaptiveSimplexWeighter(variable_id="temp", min_group_samples=60).fit(batch)

    assert ("Peninsula", "0-1") in weighter.group_params
    assert ("East coast", "0-1") not in weighter.group_params
    assert weighter.resolve_params("East coast", 0) == weighter.global_params

    pen_weights = weighter.group_params[("Peninsula", "0-1")].weights
    assert all(w >= 0.0 for w in pen_weights.values())
    assert sum(pen_weights.values()) == pytest.approx(1.0)
    assert max(pen_weights, key=lambda k: pen_weights[k]) == "ecmwf_ifs025"

    # Inference with missing model re-normalizes remaining weights to 1.0.
    pred, eff_weights = weighter.predict_day(
        {m: (None if m == "ukmo_seamless" else 30.0) for m in MODEL_IDS},
        macro_region="Peninsula",
        lead_time_days=0,
    )
    assert pred is not None
    assert eff_weights["ukmo_seamless"] == 0.0
    assert sum(eff_weights.values()) == pytest.approx(1.0)

    # All-null day returns None (never 0.0).
    all_null_pred, all_null_eff = weighter.predict_day(
        {m: None for m in MODEL_IDS},
        macro_region="Peninsula",
        lead_time_days=0,
    )
    assert all_null_pred is None
    assert all(val == 0.0 for val in all_null_eff.values())

    # Rain clamping protects against negative bias-corrected rainfall.
    dry_rain_rows = [
        AlignedForecastRow(
            location_id=1,
            station_code="MAA",
            macro_region="Peninsula",
            latitude=13.08,
            longitude=80.27,
            run_local_date=date(2026, 2, 1) + timedelta(days=i),
            valid_date=date(2026, 2, 1) + timedelta(days=i),
            lead_time_days=0,
            season="Winter",
            variable_id="rain",
            observed_value=0.0,
            model_values={m: 2.0 for m in MODEL_IDS},
            consensus_mad_baseline=2.0,
            equal_weight_ensemble=2.0,
        )
        for i in range(70)
    ]
    rain_weighter = AdaptiveSimplexWeighter(variable_id="rain").fit(
        build_feature_batch("rain", dry_rain_rows)
    )
    clamped_rain, _ = rain_weighter.predict_day(
        {m: 0.0 for m in MODEL_IDS},
        macro_region="Peninsula",
        lead_time_days=0,
    )
    assert clamped_rain is not None
    assert clamped_rain >= 0.0


@pytest.mark.no_db
def test_hist_gbr_postprocessor_handles_missing_and_clamps_rain() -> None:
    rain_rows = _make_synthetic_ml_rows(
        variable_id="rain",
        start_date=date(2026, 1, 1),
        num_days=80,
        lead_days_list=(0, 3),
        missing_aifs_every=3,
    )
    train_batch = build_feature_batch("rain", rain_rows)
    gbr = GradientBoostedPostProcessor(variable_id="rain").fit(train_batch)

    all_null_row = AlignedForecastRow(
        location_id=1,
        station_code="MAA",
        macro_region="Peninsula",
        latitude=13.08,
        longitude=80.27,
        run_local_date=date(2026, 5, 1),
        valid_date=date(2026, 5, 1),
        lead_time_days=0,
        season="Pre-monsoon",
        variable_id="rain",
        observed_value=None,
        model_values={m: None for m in MODEL_IDS},
        consensus_mad_baseline=None,
        equal_weight_ensemble=None,
    )
    zero_input_row = AlignedForecastRow(
        location_id=1,
        station_code="MAA",
        macro_region="Peninsula",
        latitude=13.08,
        longitude=80.27,
        run_local_date=date(2026, 5, 2),
        valid_date=date(2026, 5, 2),
        lead_time_days=0,
        season="Pre-monsoon",
        variable_id="rain",
        observed_value=None,
        model_values={m: (None if m == "ecmwf_aifs025_single" else 0.0) for m in MODEL_IDS},
        consensus_mad_baseline=0.0,
        equal_weight_ensemble=0.0,
    )
    preds = gbr.predict_batch(build_feature_batch("rain", [zero_input_row, all_null_row]))
    assert preds[0] is not None
    assert preds[0] >= 0.0
    assert preds[1] is None


@pytest.mark.no_db
def test_weather_forecast_and_ml_benchmark_api_integration(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "adaptive_v1"
    rows_by_var = {
        var.id: _make_synthetic_ml_rows(
            variable_id=var.id,
            start_date=date(2026, 1, 1),
            num_days=140,
            lead_days_list=(0, 3),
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

    custom_settings = Settings(adaptive_artifacts_dir=str(artifacts_dir))
    app.dependency_overrides[get_settings] = lambda: custom_settings
    app.dependency_overrides[get_http_client] = lambda: mock_http_client

    with TestClient(app) as client:
        default_resp = client.get("/api/v1/weather/forecast?latitude=13.08&longitude=80.27")
        assert default_resp.status_code == 200
        assert default_resp.json()["blending_method"] == "consensus_mad_baseline"

        simplex_resp = client.get(
            "/api/v1/weather/forecast?latitude=13.08&longitude=80.27&blending_method=adaptive_simplex_ml"
        )
        assert simplex_resp.status_code == 200
        simplex_json = simplex_resp.json()
        assert simplex_json["blending_method"] == "adaptive_simplex_ml"
        temp_weights = simplex_json["variables"]["temp"]["weights"]
        assert sum(temp_weights.values()) == pytest.approx(1.0)
        assert simplex_json["variables"]["temp"]["blended"][-1]["blended"] is None

        gbr_resp = client.get(
            "/api/v1/weather/forecast?latitude=13.08&longitude=80.27&blending_method=hist_gbr_ml"
        )
        assert gbr_resp.status_code == 200
        gbr_json = gbr_resp.json()
        assert gbr_json["blending_method"] == "hist_gbr_ml"
        assert gbr_json["variables"]["rain"]["blended"][-1]["blended"] is None
        for pt in gbr_json["variables"]["rain"]["blended"][:-1]:
            assert pt["blended"] >= 0.0

        bench_resp = client.get("/api/v1/verification/ml-benchmark")
        assert bench_resp.status_code == 200
        bench_json = bench_resp.json()
        assert bench_json["model_version"] == "adaptive_v1"
        assert set(bench_json["variables"].keys()) == {"rain", "temp", "wind"}
        assert len(bench_json["variables"]["temp"]["learned_simplex_weights"]) >= 1

        # Missing artifacts directory returns explicit 503.
        missing_settings = Settings(adaptive_artifacts_dir=str(tmp_path / "does_not_exist"))
        app.dependency_overrides[get_settings] = lambda: missing_settings
        assert (
            client.get(
                "/api/v1/weather/forecast?latitude=13.08&longitude=80.27&blending_method=adaptive_simplex_ml"
            ).status_code
            == 503
        )
        assert client.get("/api/v1/verification/ml-benchmark").status_code == 503
