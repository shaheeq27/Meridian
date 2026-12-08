import asyncio
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.core.config import FORECAST_MODELS, WEATHER_VARIABLES, Settings, get_settings
from app.data.database import (
    create_async_engine_from_url,
    create_session_factory,
    get_db_session,
)
from app.data.observation_repository import (
    ObservationRepository,
    SeasonalReferenceStats,
    find_nearest_benchmark_station,
)
from app.data.repository import ForecastHistoryRepository
from app.data.seed_locations import seed_benchmark_locations
from app.forecasting.intelligence import (
    analyze_model_disagreement,
    build_climatology_anomaly,
    build_forecast_explanation,
    classify_terrain_regime,
    evaluate_imd_advisories,
)
from app.main import app, get_http_client
from app.models.observations import ObservationRecord
from app.models.weather import (
    DailyBlendedPoint,
    UncertaintyInterval,
    VariableForecast,
    VariableMetadata,
)


def _get_test_db_url() -> str:
    url = get_settings().test_database_url
    if not url:
        raise RuntimeError("TEST_DATABASE_URL must be configured to run M13 DB integration tests.")
    return url


async def _truncate_test_tables() -> None:
    engine = create_async_engine_from_url(_get_test_db_url())
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "TRUNCATE TABLE daily_observations, run_model_weights, blended_forecasts, "
                    "model_predictions, forecast_runs, locations RESTART IDENTITY CASCADE"
                )
            )
    finally:
        await engine.dispose()


async def _override_test_db_session():
    engine = create_async_engine_from_url(_get_test_db_url())
    factory = create_session_factory(engine)
    try:
        async with factory() as session:
            yield session
    finally:
        await engine.dispose()


@pytest.fixture(autouse=True)
def _clean_db_and_overrides(request):
    uses_db = "no_db" not in request.keywords
    if uses_db:
        asyncio.run(_truncate_test_tables())
    yield
    app.dependency_overrides.clear()
    if uses_db:
        asyncio.run(_truncate_test_tables())


def _make_var_forecast(
    variable_id: str,
    dates: list[str],
    blended_vals: list[float | None],
    *,
    models_data: dict[str, list[float | None]] | None = None,
    weights: dict[str, float] | None = None,
    lowers: list[float | None] | None = None,
    uppers: list[float | None] | None = None,
    p90s: list[float | None] | None = None,
    widths_80: list[float | None] | None = None,
) -> VariableForecast:
    label_map = {"rain": ("Rainfall", "mm"), "temp": ("Max temp", "°C"), "wind": ("Max wind", "km/h")}
    api_map = {"rain": "precipitation_sum", "temp": "temperature_2m_max", "wind": "wind_speed_10m_max"}
    label, unit = label_map[variable_id]

    if models_data is None:
        models_data = {
            m.id: [v for v in blended_vals]
            for m in FORECAST_MODELS
        }
    if weights is None:
        uni = 1.0 / len(FORECAST_MODELS)
        weights = {m.id: uni for m in FORECAST_MODELS}

    blended_points: list[DailyBlendedPoint] = []
    for idx, date_str in enumerate(dates):
        b_val = blended_vals[idx]
        lo = lowers[idx] if lowers is not None else b_val
        hi = uppers[idx] if uppers is not None else b_val
        sp = (hi - lo) if (lo is not None and hi is not None) else None
        avail = sum(1 for series in models_data.values() if idx < len(series) and series[idx] is not None)

        unc = None
        if b_val is not None and (p90s is not None or widths_80 is not None):
            p90 = p90s[idx] if (p90s is not None and p90s[idx] is not None) else b_val + 2.0
            w80 = widths_80[idx] if (widths_80 is not None and widths_80[idx] is not None) else 4.0
            unc = UncertaintyInterval(
                method="conformal_residual_quantiles",
                p10=p90 - w80,
                p90=p90,
                p025=b_val - w80,
                p975=p90 + 2.0,
                width_80=w80,
                width_95=w80 + 4.0,
            )

        blended_points.append(
            DailyBlendedPoint(
                date=date_str,
                blended=b_val,
                lower=lo,
                upper=hi,
                spread=sp,
                available_models=avail,
                uncertainty=unc,
            )
        )

    return VariableForecast(
        variable=VariableMetadata(id=variable_id, api_key=api_map[variable_id], label=label, unit=unit),
        weights=weights,
        models=models_data,
        blended=blended_points,
    )


@pytest.mark.no_db
def test_classify_terrain_regime() -> None:
    assert classify_terrain_regime(31.10, 77.17, 2200.0, None) == "hilly"
    # Elevation >= 1000m takes precedence even inside Peninsula macro-region (e.g. Nilgiris/Ooty)
    assert classify_terrain_regime(11.41, 76.69, 1000.0, "Peninsula") == "hilly"
    assert classify_terrain_regime(13.08, 80.27, 16.0, "Peninsula") == "coastal"
    assert classify_terrain_regime(19.07, 72.88, None, "West coast") == "coastal"
    assert classify_terrain_regime(20.30, 85.82, 45.0, "East coast") == "coastal"
    # Inland plateau (>= 200m) inside Peninsula resolves to plains, not coastal
    assert classify_terrain_regime(12.97, 77.59, 920.0, "Peninsula") == "plains"
    assert classify_terrain_regime(28.61, 77.21, 216.0, "Indo-Gangetic") == "plains"
    assert classify_terrain_regime(48.85, 2.35, 35.0, None) == "plains"


@pytest.mark.no_db
def test_imd_rainfall_and_wind_tiers_plus_none_safety() -> None:
    dates = [f"2026-12-0{d}" for d in range(1, 8)]
    rain_models = {
        "ecmwf_ifs025": [64.4, 64.5, 115.6, 204.5, 70.0, 48.0, None],
        "ecmwf_aifs025_single": [64.4, 64.5, 115.6, 204.5, 66.0, 46.0, None],
        "gfs_seamless": [64.4, 64.5, 115.6, 204.5, 30.0, 47.0, None],
        "icon_seamless": [64.4, 64.5, 115.6, 204.5, 25.0, 45.0, None],
        "ukmo_seamless": [64.4, 64.5, 115.6, 204.5, 20.0, 44.0, None],
        "jma_seamless": [64.4, 64.5, 115.6, 204.5, 15.0, 42.0, None],
    }
    rain_vf = _make_var_forecast(
        "rain",
        dates,
        [64.4, 64.5, 115.6, 204.5, 35.0, 46.0, None],
        models_data=rain_models,
        lowers=[64.4, 64.5, 115.6, 204.5, 15.0, 42.0, None],
        uppers=[64.4, 64.5, 115.6, 204.5, 70.0, 48.0, 95.0],  # last day blended=None must still skip!
        p90s=[64.4, 64.5, 115.6, 204.5, 62.0, 66.0, 99.0],
    )
    wind_vf = _make_var_forecast(
        "wind",
        dates,
        [49.9, 50.0, 62.0, 89.0, 20.0, None, None],
    )

    advisories = evaluate_imd_advisories(
        dates=dates,
        variables={"rain": rain_vf, "wind": wind_vf},
        terrain_regime="coastal",
    )

    rain_advs = {a.date: a for a in advisories if a.variable_id == "rain"}
    assert "2026-12-01" not in rain_advs
    assert "2026-12-07" not in rain_advs  # None day safely skipped
    assert (rain_advs["2026-12-02"].level, rain_advs["2026-12-02"].category) == ("Orange", "Heavy Rainfall")
    assert (rain_advs["2026-12-03"].level, rain_advs["2026-12-03"].category) == ("Red", "Very Heavy Rainfall")
    assert (rain_advs["2026-12-04"].level, rain_advs["2026-12-04"].category) == ("Red", "Extremely Heavy Rainfall")
    assert (rain_advs["2026-12-05"].level, rain_advs["2026-12-05"].category) == ("Watch", "Heavy Rainfall Risk")
    assert rain_advs["2026-12-05"].models_exceeding == 2
    assert "2 of 6 models" in rain_advs["2026-12-05"].summary
    assert (rain_advs["2026-12-06"].level, rain_advs["2026-12-06"].category) == ("Watch", "Heavy Rainfall Risk")

    wind_advs = {a.date: a for a in advisories if a.variable_id == "wind"}
    assert "2026-12-01" not in wind_advs
    assert "2026-12-06" not in wind_advs
    assert (wind_advs["2026-12-02"].level, wind_advs["2026-12-02"].category) == ("Watch", "Strong / Squally Wind")
    assert (wind_advs["2026-12-03"].level, wind_advs["2026-12-03"].category) == ("Orange", "Gale-Force Wind")
    assert (wind_advs["2026-12-04"].level, wind_advs["2026-12-04"].category) == ("Red", "Severe Gale / Cyclonic Wind")

    for adv in advisories:
        assert "not an official IMD warning" in adv.methodology_note
        assert "08:30" in adv.methodology_note
        assert "3-minute" in adv.methodology_note


@pytest.mark.no_db
def test_imd_terrain_heat_wave_rules() -> None:
    dates = ["2026-05-01", "2026-05-02", "2026-05-03", "2026-05-04", "2026-05-05"]

    # Plains without baseline: 40 watch, 45 orange abs, 47 red abs
    plains_no_base = evaluate_imd_advisories(
        dates=dates,
        variables={"temp": _make_var_forecast("temp", dates, [39.9, 40.0, 45.0, 47.0, None])},
        terrain_regime="plains",
        climatology_baseline=None,
    )
    by_d = {a.date: a for a in plains_no_base}
    assert "2026-05-01" not in by_d
    assert (by_d["2026-05-02"].level, by_d["2026-05-02"].category) == ("Watch", "Elevated Heat Threshold")
    assert (by_d["2026-05-03"].level, by_d["2026-05-03"].category) == ("Orange", "Heat Wave (Absolute)")
    assert (by_d["2026-05-04"].level, by_d["2026-05-04"].category) == ("Red", "Severe Heat Wave (Absolute)")
    assert "2026-05-05" not in by_d

    # Plains with baseline 38.0°C: 42.0 (+4.0 < 4.5 no alert), 42.5 (+4.5 Orange dep), 44.5 (+6.5 Red dep)
    plains_dep = evaluate_imd_advisories(
        dates=dates[:3],
        variables={"temp": _make_var_forecast("temp", dates[:3], [42.0, 42.5, 44.5])},
        terrain_regime="plains",
        climatology_baseline=38.0,
    )
    dep_by_d = {a.date: a for a in plains_dep}
    assert "2026-05-01" not in dep_by_d
    assert (dep_by_d["2026-05-02"].level, dep_by_d["2026-05-02"].category) == ("Orange", "Heat Wave (Departure)")
    assert (dep_by_d["2026-05-03"].level, dep_by_d["2026-05-03"].category) == ("Red", "Severe Heat Wave (Departure)")

    # Coastal with baseline 32.5°C vs no baseline
    coastal_dep = evaluate_imd_advisories(
        dates=dates[:2],
        variables={"temp": _make_var_forecast("temp", dates[:2], [36.9, 37.0])},
        terrain_regime="coastal",
        climatology_baseline=32.5,
    )
    assert len(coastal_dep) == 1
    assert (coastal_dep[0].level, coastal_dep[0].category) == ("Orange", "Heat Wave (Coastal Departure)")

    coastal_watch = evaluate_imd_advisories(
        dates=dates[:1],
        variables={"temp": _make_var_forecast("temp", dates[:1], [37.0])},
        terrain_regime="coastal",
        climatology_baseline=None,
    )
    assert (coastal_watch[0].level, coastal_watch[0].category) == ("Watch", "Elevated Heat Threshold")

    # Hilly: requires baseline >= 30.0 + departure; no watch without baseline
    hilly_no_base = evaluate_imd_advisories(
        dates=dates[:1],
        variables={"temp": _make_var_forecast("temp", dates[:1], [33.0])},
        terrain_regime="hilly",
        climatology_baseline=None,
    )
    assert hilly_no_base == []

    hilly_dep = evaluate_imd_advisories(
        dates=dates[:2],
        variables={"temp": _make_var_forecast("temp", dates[:2], [30.0, 31.6])},
        terrain_regime="hilly",
        climatology_baseline=25.0,
    )
    assert [(a.level, a.category) for a in hilly_dep] == [
        ("Orange", "Heat Wave (Departure)"),
        ("Red", "Severe Heat Wave (Departure)"),
    ]


@pytest.mark.no_db
def test_model_disagreement_divergence_and_outliers() -> None:
    dates = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]
    # Day 0: low spread (<1.5), AIFS +0.4 above physics mean
    # Day 1: moderate spread (2.0), JMA outlier (+1.9 from med 30.0 -> 1.9/0.5 = 3.8 >= 2.0), AIFS -0.6 below physics
    # Day 2: high spread (4.0), JMA outlier
    # Day 3: <3 models (only 2 models -> no outlier detection), AIFS missing -> ai_nwp_divergence=None
    temp_models: dict[str, list[float | None]] = {
        "ecmwf_ifs025": [30.0, 30.0, 30.0, 30.0],
        "ecmwf_aifs025_single": [30.4, 29.8, 30.2, None],
        "gfs_seamless": [30.0, 30.0, 30.0, 31.0],
        "icon_seamless": [30.0, 30.0, 30.0, None],
        "ukmo_seamless": [30.0, 30.1, 30.1, None],
        "jma_seamless": [30.0, 32.0, 34.0, None],
    }
    vf = _make_var_forecast("temp", dates, [30.0, 30.1, 30.2, 30.5], models_data=temp_models)
    summary = analyze_model_disagreement(dates, vf, "temp")

    assert summary.daily[0].disagreement_level == "low"
    assert summary.daily[0].ai_nwp_divergence == pytest.approx(0.4)
    assert summary.daily[0].outlier_models == []

    assert summary.daily[1].disagreement_level == "moderate"
    assert summary.daily[1].spread == pytest.approx(2.2)
    # physics mean on Day 1: (30.0 + 30.0 + 30.0 + 30.1 + 32.0) / 5 = 30.42; AIFS=29.8 -> -0.62
    assert summary.daily[1].ai_nwp_divergence == pytest.approx(-0.62)
    assert summary.daily[1].outlier_models == ["jma_seamless"]

    assert summary.daily[2].disagreement_level == "high"
    assert summary.daily[2].outlier_models == ["jma_seamless"]

    assert summary.daily[3].disagreement_level == "low"
    assert summary.daily[3].ai_nwp_divergence is None
    assert summary.daily[3].outlier_models == []

    assert summary.peak_disagreement_date == "2026-12-03"
    assert summary.peak_spread == pytest.approx(4.0)
    assert summary.most_frequent_outliers == ["jma_seamless"]
    assert summary.outlier_counts == {"jma_seamless": 2}
    assert summary.mean_ai_nwp_divergence is not None


@pytest.mark.no_db
def test_forecast_explanation_hhi_and_headline() -> None:
    dates = ["2026-12-01", "2026-12-02"]
    vf_equal = _make_var_forecast("temp", dates, [30.0, 31.0], widths_80=[3.0, 5.0])
    dis = analyze_model_disagreement(dates, vf_equal, "temp")
    expl_equal = build_forecast_explanation(
        variable_id="temp",
        variable_forecast=vf_equal,
        blending_method="consensus_mad_baseline",
        disagreement=dis,
    )
    assert expl_equal.weight_concentration_hhi == pytest.approx(1.0 / 6.0)
    assert 1.0 / 6.0 <= expl_equal.weight_concentration_hhi <= 1.0
    assert expl_equal.mean_uncertainty_width_80 == pytest.approx(4.0)
    assert expl_equal.bias_correction_applied is None
    assert "Consensus MAD" in expl_equal.headline
    assert "HHI 0.17" in expl_equal.headline
    assert "4.0 °C" in expl_equal.headline

    dominant_weights = {
        "ecmwf_ifs025": 0.65,
        "ecmwf_aifs025_single": 0.25,
        "gfs_seamless": 0.10,
        "icon_seamless": 0.0,
        "ukmo_seamless": 0.0,
        "jma_seamless": 0.0,
    }
    vf_dom = _make_var_forecast("rain", dates, [10.0, 12.0], weights=dominant_weights, widths_80=[6.0, 8.0])
    anomaly = build_climatology_anomaly(
        "rain",
        vf_dom,
        SeasonalReferenceStats(
            variable_id="rain",
            station_code="MAA",
            station_name="Chennai",
            distance_km=0.0,
            season="Post-monsoon",
            mean=6.0,
            std=10.0,
            p90=20.0,
            sample_count=63,
        ),
    )
    expl_dom = build_forecast_explanation(
        variable_id="rain",
        variable_forecast=vf_dom,
        blending_method="adaptive_simplex_ml",
        disagreement=analyze_model_disagreement(dates, vf_dom, "rain"),
        anomaly=anomaly,
        bias_offset=-0.45,
    )
    assert expl_dom.top_model_id == "ecmwf_ifs025"
    assert expl_dom.top_model_weight == pytest.approx(0.65)
    assert 1.0 / 6.0 <= expl_dom.weight_concentration_hhi <= 1.0
    assert expl_dom.bias_correction_applied == pytest.approx(-0.45)
    assert "ECMWF IFS" in expl_dom.headline
    assert "-0.45 mm bias offset" in expl_dom.headline
    assert "+5.0 mm vs Post-monsoon 2026 ERA5 mean" in expl_dom.headline

    # Zero-weight all-null safety
    vf_null = _make_var_forecast(
        "wind",
        dates,
        [None, None],
        models_data={m.id: [None, None] for m in FORECAST_MODELS},
        weights={m.id: 0.0 for m in FORECAST_MODELS},
    )
    expl_null = build_forecast_explanation(
        variable_id="wind",
        variable_forecast=vf_null,
        blending_method="consensus_mad_baseline",
        disagreement=analyze_model_disagreement(dates, vf_null, "wind"),
    )
    assert expl_null.top_model_id is None
    assert expl_null.weight_concentration_hhi == 0.0
    assert "No model data available" in expl_null.headline


def _make_open_meteo_payload(*, include_heavy_rain_day: bool = False) -> dict:
    dates = [f"2026-12-0{d}" for d in range(1, 8)]
    daily: dict[str, list] = {"time": dates}
    base = {
        "precipitation_sum": [2.0, 5.0, 75.0 if include_heavy_rain_day else 3.0, 0.0, 1.0, 4.0, 8.0],
        "temperature_2m_max": [30.5, 31.0, 31.4, 32.0, 32.2, 31.8, 31.2],
        "wind_speed_10m_max": [14.0, 16.0, 22.0, 15.0, 13.0, 17.0, 19.0],
    }
    for var in WEATHER_VARIABLES:
        for idx, model in enumerate(FORECAST_MODELS):
            daily[f"{var.api_key}_{model.id}"] = [
                round(max(0.0, val + 0.3 * (idx - 2)), 2) if var.id in ("rain", "wind") else round(val + 0.25 * (idx - 2), 2)
                for val in base[var.api_key]
            ]
    return {
        "latitude": 13.08,
        "longitude": 80.27,
        "elevation": 16.0,
        "timezone": "Asia/Kolkata",
        "daily": daily,
    }


def test_weather_forecast_intelligence_db_and_no_db_integration() -> None:
    # Seed test DB with MAA 2026 Post-monsoon ERA5 observations
    async def _seed_obs() -> None:
        engine = create_async_engine_from_url(_get_test_db_url())
        factory = create_session_factory(engine)
        try:
            async with factory() as session:
                await seed_benchmark_locations(session)
                maa = await ForecastHistoryRepository(session).get_location_by_station_code("MAA")
                assert maa is not None
                records: list[ObservationRecord] = []
                for day_num in range(1, 31):
                    d = date(2026, 11, day_num)
                    records.extend(
                        [
                            ObservationRecord(valid_date=d, variable_id="rain", observed_value=float(day_num % 7)),
                            ObservationRecord(valid_date=d, variable_id="temp", observed_value=30.0 + (day_num % 4) * 0.5),
                            ObservationRecord(valid_date=d, variable_id="wind", observed_value=14.0 + (day_num % 3)),
                        ]
                    )
                await ObservationRepository(session).upsert_observations(
                    location_id=maa.id,
                    source="open_meteo_era5_reanalysis",
                    records=records,
                    ingested_at_utc=datetime(2026, 12, 5, tzinfo=timezone.utc),
                )
        finally:
            await engine.dispose()

    asyncio.run(_seed_obs())
    assert find_nearest_benchmark_station(13.08, 80.27) is not None
    assert find_nearest_benchmark_station(48.85, 2.35) is None  # Paris > 100 km

    payload = _make_open_meteo_payload(include_heavy_rain_day=True)
    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(lambda _req: httpx.Response(200, json=payload)))
    app.dependency_overrides[get_http_client] = lambda: mock_http
    app.dependency_overrides[get_db_session] = _override_test_db_session

    with TestClient(app) as client:
        # 1. With DB available near MAA (Chennai)
        resp_db = client.get("/api/v1/weather/forecast", params={"latitude": 13.08, "longitude": 80.27})
        assert resp_db.status_code == 200
        body_db = resp_db.json()
        intel = body_db["intelligence"]
        assert intel is not None
        assert intel["terrain_regime"] == "coastal"
        assert intel["nearest_macro_region"] == "Peninsula"
        assert any(a["category"] == "Heavy Rainfall" and a["level"] == "Orange" for a in intel["advisories"])
        assert intel["anomalies"] is not None
        assert intel["anomalies"]["temp"]["station_code"] == "MAA"
        assert intel["anomalies"]["temp"]["source"] == "open_meteo_era5_reanalysis_2026"
        assert intel["anomalies"]["temp"]["sample_count"] == 30
        assert set(intel["disagreement"].keys()) == {"rain", "temp", "wind"}
        assert set(intel["explanations"].keys()) == {"rain", "temp", "wind"}

        # 2. >100 km away -> anomalies must be None (no fabricated baseline)
        resp_far = client.get("/api/v1/weather/forecast", params={"latitude": 48.85, "longitude": 2.35})
        assert resp_far.status_code == 200
        assert resp_far.json()["intelligence"]["anomalies"] is None

        # 3. include_intelligence=false omits payload
        resp_off = client.get(
            "/api/v1/weather/forecast",
            params={"latitude": 13.08, "longitude": 80.27, "include_intelligence": "false"},
        )
        assert resp_off.status_code == 200
        assert resp_off.json()["intelligence"] is None

    # 4. DB unreachable (fresh lifespan cache) -> still returns 200 OK with anomalies=None
    async def _unreachable_db():
        bad_engine = create_async_engine_from_url(
            "postgresql+asyncpg://postgres@127.0.0.1:59999/does_not_exist"
        )
        bad_factory = create_session_factory(bad_engine)
        try:
            async with bad_factory() as session:
                yield session
        finally:
            await bad_engine.dispose()

    app.dependency_overrides[get_db_session] = _unreachable_db
    with TestClient(app) as no_db_client:
        resp_no_db = no_db_client.get("/api/v1/weather/forecast", params={"latitude": 13.08, "longitude": 80.27})
        assert resp_no_db.status_code == 200
        no_db_intel = resp_no_db.json()["intelligence"]
        assert no_db_intel is not None
        assert no_db_intel["anomalies"] is None
        assert len(no_db_intel["advisories"]) >= 1
        assert set(no_db_intel["explanations"].keys()) == {"rain", "temp", "wind"}
