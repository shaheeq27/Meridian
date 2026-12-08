import asyncio
from datetime import date, datetime, timedelta, timezone
import math
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text

from app.core.config import (
    BLENDING_METHOD,
    FORECAST_MODELS,
    MODEL_PRIORS,
    WEATHER_VARIABLES,
    get_settings,
)
from app.data.backfill_previous_runs import backfill_previous_runs, iter_date_chunks
from app.data.database import (
    create_async_engine_from_url,
    create_session_factory,
    get_db_session,
)
from app.data.db_models import BlendedForecastORM, ForecastRunORM, ModelPredictionORM
from app.data.observation_repository import ObservationRepository
from app.data.repository import ForecastHistoryRepository
from app.data.seed_locations import seed_benchmark_locations
from app.forecasting.blending import blend_variable
from app.forecasting.metrics import compute_verification_metrics, get_imd_season
from app.main import app
from app.models.observations import ObservationRecord
from app.models.weather import ForecastResponse, VariableForecast, VariableMetadata
from app.services.previous_runs_service import PreviousRunsService

_UTC_FIXED = datetime(2026, 12, 3, 6, 0, tzinfo=timezone.utc)


def _get_test_db_url() -> str:
    url = get_settings().test_database_url
    if not url:
        raise RuntimeError("TEST_DATABASE_URL must be configured to run M10 verification tests.")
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
def _clean_test_db(request):
    uses_db = "no_db" not in request.keywords
    if uses_db:
        asyncio.run(_truncate_test_tables())
    yield
    app.dependency_overrides.clear()
    if uses_db:
        asyncio.run(_truncate_test_tables())


def _build_synthetic_forecast(
    *,
    latitude: float,
    longitude: float,
    run_local_date: date,
    dates: list[date],
    temp_models: dict[str, list[float | None]],
    rain_models: dict[str, list[float | None]] | None = None,
    wind_models: dict[str, list[float | None]] | None = None,
) -> ForecastResponse:
    date_strings = [d.isoformat() for d in dates]
    default_series = [0.0 for _ in dates]

    by_var_models: dict[str, dict[str, list[float | None]]] = {
        "temp": temp_models,
        "rain": rain_models or {m.id: list(default_series) for m in FORECAST_MODELS},
        "wind": wind_models or {m.id: list(default_series) for m in FORECAST_MODELS},
    }

    variables: dict[str, VariableForecast] = {}
    for var_spec in WEATHER_VARIABLES:
        models_map = by_var_models[var_spec.id]
        weights, blended = blend_variable(
            dates=date_strings,
            model_predictions=models_map,
            priors=MODEL_PRIORS,
        )
        variables[var_spec.id] = VariableForecast(
            variable=VariableMetadata(
                id=var_spec.id,
                api_key=var_spec.api_key,
                label=var_spec.label,
                unit=var_spec.unit,
            ),
            weights=weights,
            models=models_map,
            blended=blended,
        )

    return ForecastResponse(
        latitude=latitude,
        longitude=longitude,
        elevation=10.0,
        timezone="Asia/Kolkata",
        retrieved_at=datetime(
            run_local_date.year,
            run_local_date.month,
            run_local_date.day,
            0,
            0,
            tzinfo=timezone.utc,
        ),
        forecast_days=len(dates),
        dates=date_strings,
        blending_method=BLENDING_METHOD,
        variables=variables,
    )


def _build_hourly_previous_runs_payload(
    *,
    dates: list[date],
    max_lead: int,
    drop_hour_on: tuple[str, date] | None = None,
) -> dict:
    timestamps = [
        f"{d.isoformat()}T{hour:02d}:00"
        for d in dates
        for hour in range(24)
    ]
    hourly: dict[str, list[float | None]] = {"time": timestamps}  # type: ignore[dict-item]

    hourly_vars = (
        ("precipitation", "rain"),
        ("temperature_2m", "temp"),
        ("wind_speed_10m", "wind"),
    )

    for hourly_var, var_id in hourly_vars:
        for lead in range(max_lead + 1):
            suffix = "" if lead == 0 else f"_previous_day{lead}"
            for idx, model in enumerate(FORECAST_MODELS):
                key = f"{hourly_var}{suffix}_{model.id}"
                values: list[float | None] = []
                for d in dates:
                    for hour in range(24):
                        if drop_hour_on == (key, d) and hour == 23:
                            values.append(None)
                        elif var_id == "rain":
                            values.append(0.5 + 0.1 * idx + 0.05 * lead)
                        elif var_id == "temp":
                            # Peaks at hour 14 so daily max is deterministic.
                            values.append(20.0 + idx + lead + (10.0 if hour == 14 else 0.0))
                        else:
                            values.append(8.0 + idx + lead + (4.0 if hour == 12 else 0.0))
                hourly[key] = values

    return {
        "latitude": 13.08,
        "longitude": 80.27,
        "elevation": 16.0,
        "timezone": "Asia/Kolkata",
        "hourly": hourly,
    }


@pytest.mark.no_db
def test_compute_verification_metrics_hand_verified() -> None:
    metrics = compute_verification_metrics([(12.0, 10.0), (18.0, 20.0), (32.0, 30.0)])
    assert metrics.sample_count == 3
    assert metrics.rmse == pytest.approx(2.0)
    assert metrics.mae == pytest.approx(2.0)
    assert metrics.mbe == pytest.approx(2.0 / 3.0)
    assert metrics.correlation == pytest.approx(math.sqrt(75.0 / 79.0))

    inverse = compute_verification_metrics([(30.0, 10.0), (20.0, 20.0), (10.0, 30.0)])
    assert inverse.sample_count == 3
    assert inverse.rmse == pytest.approx(math.sqrt(800.0 / 3.0))
    assert inverse.mae == pytest.approx(40.0 / 3.0)
    assert inverse.mbe == pytest.approx(0.0)
    assert inverse.correlation == pytest.approx(-1.0)


@pytest.mark.no_db
def test_compute_verification_metrics_edge_cases() -> None:
    empty = compute_verification_metrics([])
    assert empty.sample_count == 0
    assert empty.rmse is None
    assert empty.mae is None
    assert empty.mbe is None
    assert empty.correlation is None

    single = compute_verification_metrics([(10.0, 8.0)])
    assert single.sample_count == 1
    assert single.rmse == pytest.approx(2.0)
    assert single.mae == pytest.approx(2.0)
    assert single.mbe == pytest.approx(2.0)
    assert single.correlation is None

    dry_spell = compute_verification_metrics([(1.0, 0.0), (2.0, 0.0), (0.0, 0.0)])
    assert dry_spell.sample_count == 3
    assert dry_spell.rmse == pytest.approx(math.sqrt(5.0 / 3.0))
    assert dry_spell.correlation is None


@pytest.mark.no_db
def test_get_imd_season_all_months() -> None:
    expected = {
        1: "Winter",
        2: "Winter",
        3: "Pre-monsoon",
        4: "Pre-monsoon",
        5: "Pre-monsoon",
        6: "Monsoon",
        7: "Monsoon",
        8: "Monsoon",
        9: "Monsoon",
        10: "Post-monsoon",
        11: "Post-monsoon",
        12: "Post-monsoon",
    }
    for month, season in expected.items():
        assert get_imd_season(date(2026, month, 15)) == season


@pytest.mark.no_db
def test_previous_runs_service_hourly_aggregation_and_incomplete_day() -> None:
    d0 = date(2026, 11, 10)
    d1 = date(2026, 11, 11)
    payload = _build_hourly_previous_runs_payload(
        dates=[d0, d1],
        max_lead=1,
        drop_hour_on=("temperature_2m_ecmwf_ifs025", d1),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    async def _run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            service = PreviousRunsService(client=client, settings=get_settings())
            return await service.fetch_reconstructed_runs(
                latitude=13.08,
                longitude=80.27,
                start_date=d0,
                end_date=d1,
                timezone_name="Asia/Kolkata",
                max_lead=1,
            )

    runs = asyncio.run(_run())
    # Lead 1 on d0 -> run_local_date=2026-11-09; leads 0/1 on d0/d1 -> 2026-11-10; lead 0 on d1 -> 2026-11-11.
    by_run_date = {item.run_local_date: item for item in runs}
    assert set(by_run_date.keys()) == {date(2026, 11, 9), d0, d1}

    run_d0 = by_run_date[d0].forecast
    assert run_d0.dates == [d0.isoformat(), d1.isoformat()]
    # Daily rain sum = 24 * 0.5 for model index 0, lead 0 on d0; 24 * 0.55 for lead 1 on d1.
    assert run_d0.variables["rain"].models["ecmwf_ifs025"][0] == pytest.approx(12.0)
    assert run_d0.variables["rain"].models["ecmwf_ifs025"][1] == pytest.approx(13.2)
    # Daily max temp = 20 + 0 + 0 + 10 = 30.0 on d0; +1 = 31.0 for lead 1 on d1.
    assert run_d0.variables["temp"].models["ecmwf_ifs025"][0] == pytest.approx(30.0)
    assert run_d0.variables["temp"].models["ecmwf_ifs025"][1] == pytest.approx(31.0)
    # Daily max wind = 8 + 0 + 0 + 4 = 12.0.
    assert run_d0.variables["wind"].models["ecmwf_ifs025"][0] == pytest.approx(12.0)

    # Incomplete 23/24 hour day on d1 lead 0 for ecmwf_ifs025 must remain None, never 0.0.
    run_d1 = by_run_date[d1].forecast
    assert run_d1.variables["temp"].models["ecmwf_ifs025"][0] is None
    assert run_d1.variables["temp"].models["gfs_seamless"][0] == pytest.approx(32.0)

    chunks = iter_date_chunks(date(2026, 10, 1), date(2026, 11, 5), max_days=31)
    assert chunks == [
        (date(2026, 10, 1), date(2026, 10, 31)),
        (date(2026, 11, 1), date(2026, 11, 5)),
    ]


def test_verification_strict_date_alignment_and_forecaster_math() -> None:
    async def _seed():
        engine = create_async_engine_from_url(_get_test_db_url())
        factory = create_session_factory(engine)
        try:
            async with factory() as session:
                locations = await seed_benchmark_locations(session)
                by_code = {loc.station_code: loc for loc in locations}
                maa = by_code["MAA"]
                delhi = by_code["DEL"]

                hist_repo = ForecastHistoryRepository(session)
                obs_repo = ObservationRepository(session)

                # Forecast for MAA on 2026-11-10 (observed) and 2026-11-11 (unobserved!).
                temp_models = {
                    "ecmwf_ifs025": [31.0, 29.0],
                    "ecmwf_aifs025_single": [31.0, 29.0],
                    "gfs_seamless": [33.0, 29.0],
                    "icon_seamless": [32.0, 29.0],
                    "ukmo_seamless": [30.0, 29.0],
                    "jma_seamless": [35.0, 29.0],
                }
                rain_models = {
                    "ecmwf_ifs025": [2.0, 1.0],
                    "ecmwf_aifs025_single": [2.0, 1.0],
                    "gfs_seamless": [4.0, 1.0],
                    "icon_seamless": [4.0, 1.0],
                    "ukmo_seamless": [3.0, 1.0],
                    "jma_seamless": [None, 1.0],
                }
                forecast = _build_synthetic_forecast(
                    latitude=maa.latitude,
                    longitude=maa.longitude,
                    run_local_date=date(2026, 11, 10),
                    dates=[date(2026, 11, 10), date(2026, 11, 11)],
                    temp_models=temp_models,
                    rain_models=rain_models,
                )
                await hist_repo.save_forecast_snapshot(
                    location=maa,
                    forecast=forecast,
                    batch_id=str(uuid.uuid4()),
                    provider="open_meteo_previous_runs",
                )

                # Observation for MAA on 2026-11-10 and un-forecasted 2026-11-12; none on 2026-11-11.
                await obs_repo.upsert_observations(
                    location_id=maa.id,
                    source="open_meteo_era5_reanalysis",
                    records=[
                        ObservationRecord(valid_date=date(2026, 11, 10), variable_id="temp", observed_value=30.0),
                        ObservationRecord(valid_date=date(2026, 11, 10), variable_id="rain", observed_value=1.0),
                        ObservationRecord(valid_date=date(2026, 11, 12), variable_id="temp", observed_value=25.0),
                    ],
                    ingested_at_utc=_UTC_FIXED,
                )
                # Separate station observation must never cross-join to MAA.
                await obs_repo.upsert_observations(
                    location_id=delhi.id,
                    source="open_meteo_era5_reanalysis",
                    records=[
                        ObservationRecord(valid_date=date(2026, 11, 10), variable_id="temp", observed_value=22.0),
                    ],
                    ingested_at_utc=_UTC_FIXED,
                )
                await session.commit()
                return forecast.variables["temp"].blended[0].blended
        finally:
            await engine.dispose()

    expected_temp_blended = asyncio.run(_seed())
    assert expected_temp_blended is not None

    app.dependency_overrides[get_db_session] = _override_test_db_session
    client = TestClient(app)

    temp_resp = client.get("/api/v1/verification/summary?variable=temp")
    assert temp_resp.status_code == 200
    payload = temp_resp.json()
    assert payload["observation_source"] == "open_meteo_era5_reanalysis"
    assert payload["forecast_provider"] == "open_meteo_previous_runs"
    assert payload["forecast_providers"] == ["open_meteo_previous_runs"]
    assert payload["matched_date_min"] == "2026-11-10"
    assert payload["matched_date_max"] == "2026-11-10"
    assert payload["sample_count"] == 1

    by_id = {row["forecaster_id"]: row for row in payload["forecasters"]}
    assert len(by_id) == 8
    # Models are [31, 31, 33, 33, 29, 35] -> mean = 192 / 6 = 32.0 -> MBE = +2.0 vs 30.0.
    assert by_id["equal_weight_ensemble"]["sample_count"] == 1
    assert by_id["equal_weight_ensemble"]["mbe"] == pytest.approx(2.0)
    assert by_id["consensus_mad_baseline"]["sample_count"] == 1
    assert by_id["consensus_mad_baseline"]["mbe"] == pytest.approx(expected_temp_blended - 30.0)
    assert by_id["ukmo_seamless"]["rmse"] == pytest.approx(0.0)
    assert payload["forecasters"][0]["forecaster_id"] == "ukmo_seamless"

    # Rain has None for jma_seamless: sample_count must be 0 with None metrics, ensemble uses remaining 5.
    rain_resp = client.get("/api/v1/verification/summary?variable=rain")
    assert rain_resp.status_code == 200
    rain_by_id = {row["forecaster_id"]: row for row in rain_resp.json()["forecasters"]}
    assert rain_by_id["jma_seamless"]["sample_count"] == 0
    assert rain_by_id["jma_seamless"]["rmse"] is None
    # Remaining 5 models: (2 + 2 + 4 + 4 + 3) / 5 = 3.0 vs obs 1.0 -> MBE = +2.0.
    assert rain_by_id["equal_weight_ensemble"]["sample_count"] == 1
    assert rain_by_id["equal_weight_ensemble"]["mbe"] == pytest.approx(2.0)


def test_verification_groupings_and_filters_by_lead_region_season() -> None:
    async def _seed():
        engine = create_async_engine_from_url(_get_test_db_url())
        factory = create_session_factory(engine)
        try:
            async with factory() as session:
                locations = await seed_benchmark_locations(session)
                by_code = {loc.station_code: loc for loc in locations}
                maa = by_code["MAA"]
                delhi = by_code["DEL"]

                hist_repo = ForecastHistoryRepository(session)
                obs_repo = ObservationRepository(session)

                # MAA: Post-monsoon (Nov) lead 0 and lead 1.
                maa_forecast = _build_synthetic_forecast(
                    latitude=maa.latitude,
                    longitude=maa.longitude,
                    run_local_date=date(2026, 11, 10),
                    dates=[date(2026, 11, 10), date(2026, 11, 11)],
                    temp_models={m.id: [31.0, 32.0] for m in FORECAST_MODELS},
                )
                await hist_repo.save_forecast_snapshot(
                    location=maa,
                    forecast=maa_forecast,
                    batch_id=str(uuid.uuid4()),
                    provider="open_meteo_previous_runs",
                )
                await obs_repo.upsert_observations(
                    location_id=maa.id,
                    source="open_meteo_era5_reanalysis",
                    records=[
                        ObservationRecord(valid_date=date(2026, 11, 10), variable_id="temp", observed_value=30.0),
                        ObservationRecord(valid_date=date(2026, 11, 11), variable_id="temp", observed_value=30.0),
                    ],
                    ingested_at_utc=_UTC_FIXED,
                )

                # DEL: Winter (Jan) lead 0.
                del_forecast = _build_synthetic_forecast(
                    latitude=delhi.latitude,
                    longitude=delhi.longitude,
                    run_local_date=date(2027, 1, 15),
                    dates=[date(2027, 1, 15)],
                    temp_models={m.id: [18.0] for m in FORECAST_MODELS},
                )
                await hist_repo.save_forecast_snapshot(
                    location=delhi,
                    forecast=del_forecast,
                    batch_id=str(uuid.uuid4()),
                    provider="open-meteo",
                )
                await obs_repo.upsert_observations(
                    location_id=delhi.id,
                    source="open_meteo_era5_reanalysis",
                    records=[
                        ObservationRecord(valid_date=date(2027, 1, 15), variable_id="temp", observed_value=20.0),
                    ],
                    ingested_at_utc=_UTC_FIXED,
                )
                await session.commit()
        finally:
            await engine.dispose()

    asyncio.run(_seed())
    app.dependency_overrides[get_db_session] = _override_test_db_session
    client = TestClient(app)

    lead_resp = client.get("/api/v1/verification/by-lead-time?variable=temp")
    assert lead_resp.status_code == 200
    lead_data = lead_resp.json()
    assert lead_data["forecast_provider"] is None
    assert lead_data["forecast_providers"] == ["open-meteo", "open_meteo_previous_runs"]
    assert [g["lead_time_days"] for g in lead_data["groups"]] == [0, 1]
    assert lead_data["groups"][0]["sample_count"] == 2
    assert lead_data["groups"][1]["sample_count"] == 1

    region_resp = client.get("/api/v1/verification/by-region?variable=temp")
    assert region_resp.status_code == 200
    regions = {g["macro_region"]: g for g in region_resp.json()["groups"]}
    assert set(regions.keys()) == {"Indo-Gangetic", "Peninsula"}
    assert regions["Indo-Gangetic"]["station_codes"] == ["DEL"]
    assert regions["Peninsula"]["sample_count"] == 2

    season_resp = client.get("/api/v1/verification/by-season?variable=temp")
    assert season_resp.status_code == 200
    assert [g["season"] for g in season_resp.json()["groups"]] == ["Winter", "Post-monsoon"]

    filtered_station = client.get("/api/v1/verification/summary?variable=temp&station_code=maa")
    assert filtered_station.status_code == 200
    assert filtered_station.json()["sample_count"] == 2
    assert filtered_station.json()["filters"]["station_code"] == "MAA"

    filtered_winter = client.get("/api/v1/verification/summary?variable=temp&season=Winter")
    assert filtered_winter.status_code == 200
    assert filtered_winter.json()["sample_count"] == 1
    assert filtered_winter.json()["forecast_provider"] == "open-meteo"


def test_verification_validation_errors() -> None:
    app.dependency_overrides[get_db_session] = _override_test_db_session
    client = TestClient(app)

    bad_dates = client.get(
        "/api/v1/verification/summary?variable=temp&start_date=2026-12-01&end_date=2026-11-01"
    )
    assert bad_dates.status_code == 422

    bad_lead = client.get("/api/v1/verification/summary?variable=temp&lead_time_days=7")
    assert bad_lead.status_code == 422

    bad_var = client.get("/api/v1/verification/summary?variable=humidity")
    assert bad_var.status_code == 422

    missing_station = client.get("/api/v1/verification/summary?variable=temp&station_code=UNKNOWN")
    assert missing_station.status_code == 404


def test_backfill_previous_runs_idempotency_preserves_live_runs() -> None:
    target_date = date(2026, 11, 10)
    payload = _build_hourly_previous_runs_payload(dates=[target_date], max_lead=0)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    async def _run_test():
        engine = create_async_engine_from_url(_get_test_db_url())
        factory = create_session_factory(engine)
        try:
            # Seed benchmark station + an existing M8 live run on the same run_local_date.
            async with factory() as session:
                locations = await seed_benchmark_locations(session)
                maa = next(loc for loc in locations if loc.station_code == "MAA")
                hist_repo = ForecastHistoryRepository(session)
                live_forecast = _build_synthetic_forecast(
                    latitude=maa.latitude,
                    longitude=maa.longitude,
                    run_local_date=target_date,
                    dates=[target_date],
                    temp_models={m.id: [30.0] for m in FORECAST_MODELS},
                )
                await hist_repo.save_forecast_snapshot(
                    location=maa,
                    forecast=live_forecast,
                    batch_id=str(uuid.uuid4()),
                    provider="open-meteo",
                )
                await session.commit()

            transport = httpx.MockTransport(handler)
            async with httpx.AsyncClient(transport=transport) as http_client:
                _b1, first_outcomes = await backfill_previous_runs(
                    start_date=target_date,
                    end_date=target_date,
                    station_code="MAA",
                    max_lead=0,
                    http_client=http_client,
                    session_factory=factory,
                )
                _b2, second_outcomes = await backfill_previous_runs(
                    start_date=target_date,
                    end_date=target_date,
                    station_code="MAA",
                    max_lead=0,
                    http_client=http_client,
                    session_factory=factory,
                )

            assert len(first_outcomes) == 1
            assert first_outcomes[0].status == "succeeded"
            assert first_outcomes[0].runs_inserted == 1
            assert first_outcomes[0].runs_skipped == 0

            assert len(second_outcomes) == 1
            assert second_outcomes[0].status == "succeeded"
            assert second_outcomes[0].runs_inserted == 0
            assert second_outcomes[0].runs_skipped == 1

            async with factory() as session:
                providers = (
                    await session.execute(
                        select(ForecastRunORM.provider).order_by(ForecastRunORM.provider)
                    )
                ).scalars().all()
                assert list(providers) == ["open-meteo", "open_meteo_previous_runs"]
        finally:
            await engine.dispose()

    asyncio.run(_run_test())


def test_backfill_multi_chunk_seam_produces_complete_7_day_runs() -> None:
    # 41-day span across the 31-day chunk boundary (2026-10-31 / 2026-11-01).
    start = date(2026, 10, 1)
    end = date(2026, 11, 10)
    requested_windows: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        req_start = date.fromisoformat(params["start_date"])
        req_end = date.fromisoformat(params["end_date"])
        requested_windows.append((req_start.isoformat(), req_end.isoformat()))
        days = [req_start + timedelta(days=offset) for offset in range((req_end - req_start).days + 1)]
        return httpx.Response(200, json=_build_hourly_previous_runs_payload(dates=days, max_lead=6))

    async def _run_test():
        engine = create_async_engine_from_url(_get_test_db_url())
        factory = create_session_factory(engine)
        try:
            async with factory() as session:
                await seed_benchmark_locations(session)
                await session.commit()

            transport = httpx.MockTransport(handler)
            async with httpx.AsyncClient(transport=transport) as http_client:
                _batch_id, outcomes = await backfill_previous_runs(
                    start_date=start,
                    end_date=end,
                    station_code="MAA",
                    max_lead=6,
                    http_client=http_client,
                    session_factory=factory,
                )

            assert requested_windows == [
                ("2026-10-01", "2026-10-31"),
                ("2026-11-01", "2026-11-10"),
            ]
            assert len(outcomes) == 1
            assert outcomes[0].status == "succeeded"

            async with factory() as session:
                runs = (
                    await session.execute(
                        select(ForecastRunORM)
                        .where(ForecastRunORM.provider == "open_meteo_previous_runs")
                        .order_by(ForecastRunORM.run_local_date.asc())
                    )
                ).scalars().all()
                runs_by_date = {run.run_local_date: run for run in runs}

                # Seam runs 2026-10-26..2026-11-01 sit across the 31-day boundary and must have all 7 leads.
                for seam_day in range(26, 32):
                    seam_date = date(2026, 10, seam_day)
                    run = runs_by_date[seam_date]
                    assert run.forecast_days == 7
                    pred_leads = (
                        await session.execute(
                            select(ModelPredictionORM.lead_time_days)
                            .where(
                                ModelPredictionORM.run_id == run.id,
                                ModelPredictionORM.variable_id == "temp",
                                ModelPredictionORM.model_id == "ecmwf_ifs025",
                            )
                            .order_by(ModelPredictionORM.lead_time_days.asc())
                        )
                    ).scalars().all()
                    assert list(pred_leads) == [0, 1, 2, 3, 4, 5, 6]
        finally:
            await engine.dispose()

    asyncio.run(_run_test())


def test_backfill_completes_partial_seam_runs_across_calls_and_retries_429() -> None:
    attempt_counter = {"calls": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempt_counter["calls"] += 1
        params = request.url.params
        req_start = date.fromisoformat(params["start_date"])
        req_end = date.fromisoformat(params["end_date"])
        # Simulate transient 429 rate-limit on the second backfill's first request.
        if req_start == date(2026, 11, 1) and attempt_counter["calls"] == 2:
            return httpx.Response(429, json={"error": True, "reason": "Too many requests"})
        days = [req_start + timedelta(days=offset) for offset in range((req_end - req_start).days + 1)]
        return httpx.Response(200, json=_build_hourly_previous_runs_payload(dates=days, max_lead=6))

    async def _run_test():
        engine = create_async_engine_from_url(_get_test_db_url())
        factory = create_session_factory(engine)
        try:
            async with factory() as session:
                locations = await seed_benchmark_locations(session)
                maa = next(loc for loc in locations if loc.station_code == "MAA")
                hist_repo = ForecastHistoryRepository(session)
                live_seam_forecast = _build_synthetic_forecast(
                    latitude=maa.latitude,
                    longitude=maa.longitude,
                    run_local_date=date(2026, 10, 31),
                    dates=[date(2026, 10, 31)],
                    temp_models={m.id: [31.5] for m in FORECAST_MODELS},
                )
                live_run = await hist_repo.save_forecast_snapshot(
                    location=maa,
                    forecast=live_seam_forecast,
                    batch_id=str(uuid.uuid4()),
                    provider="open-meteo",
                )
                live_run_id = live_run.id
                await session.commit()

            transport = httpx.MockTransport(handler)
            async with httpx.AsyncClient(transport=transport) as http_client:
                # Call 1: only Oct -> leaves 2026-10-26..2026-10-31 partial (6..1 days).
                _b1, oct_outcomes = await backfill_previous_runs(
                    start_date=date(2026, 10, 26),
                    end_date=date(2026, 10, 31),
                    station_code="MAA",
                    max_lead=6,
                    http_client=http_client,
                    session_factory=factory,
                )
                # Call 2: Nov -> completes 2026-10-26..2026-10-31 after retrying transient 429.
                _b2, nov_outcomes = await backfill_previous_runs(
                    start_date=date(2026, 11, 1),
                    end_date=date(2026, 11, 10),
                    station_code="MAA",
                    max_lead=6,
                    http_client=http_client,
                    session_factory=factory,
                )
                # Call 3: re-running same Nov window is completely idempotent (0 inserted, 0 updated).
                _b3, repeat_outcomes = await backfill_previous_runs(
                    start_date=date(2026, 11, 1),
                    end_date=date(2026, 11, 10),
                    station_code="MAA",
                    max_lead=6,
                    http_client=http_client,
                    session_factory=factory,
                )

            assert oct_outcomes[0].runs_inserted == 12  # Oct 20..31 reconstructed
            assert nov_outcomes[0].runs_updated == 6  # Oct 26..31 completed across the seam
            assert nov_outcomes[0].runs_inserted == 10  # Nov 1..10 inserted
            assert repeat_outcomes[0].runs_inserted == 0
            assert repeat_outcomes[0].runs_updated == 0
            assert repeat_outcomes[0].runs_skipped == 16

            async with factory() as session:
                seam_run = (
                    await session.execute(
                        select(ForecastRunORM).where(
                            ForecastRunORM.provider == "open_meteo_previous_runs",
                            ForecastRunORM.run_local_date == date(2026, 10, 31),
                        )
                    )
                ).scalar_one()
                assert seam_run.forecast_days == 7

                blended_leads = (
                    await session.execute(
                        select(BlendedForecastORM.lead_time_days)
                        .where(
                            BlendedForecastORM.run_id == seam_run.id,
                            BlendedForecastORM.variable_id == "temp",
                        )
                        .order_by(BlendedForecastORM.lead_time_days.asc())
                    )
                ).scalars().all()
                assert list(blended_leads) == [0, 1, 2, 3, 4, 5, 6]

                # Live open-meteo run on 2026-10-31 remains completely untouched.
                untouched_live = await session.get(ForecastRunORM, live_run_id)
                assert untouched_live is not None
                assert untouched_live.forecast_days == 1
        finally:
            await engine.dispose()

    asyncio.run(_run_test())
