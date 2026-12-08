import asyncio
from datetime import date, datetime, timezone

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from app.core.config import FORECAST_MODELS, MODEL_PRIORS, WEATHER_VARIABLES, get_settings
from app.data.database import (
    create_async_engine_from_url,
    create_session_factory,
    get_db_session,
)
from app.data.repository import ForecastHistoryRepository
from app.data.seed_locations import seed_benchmark_locations
from app.forecasting.blending import blend_variable
from app.main import app, get_http_client
from app.models.weather import ForecastResponse, VariableForecast, VariableMetadata


def _get_test_db_url() -> str:
    url = get_settings().test_database_url
    if not url:
        raise RuntimeError("TEST_DATABASE_URL must be configured to run M8 database tests.")
    return url


async def _truncate_test_tables() -> None:
    engine = create_async_engine_from_url(_get_test_db_url())
    try:
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "TRUNCATE TABLE run_model_weights, blended_forecasts, "
                    "model_predictions, forecast_runs, locations RESTART IDENTITY CASCADE"
                )
            )
    finally:
        await engine.dispose()


@pytest.fixture(autouse=True)
def _clean_test_db_and_overrides():
    asyncio.run(_truncate_test_tables())
    yield
    app.dependency_overrides.clear()
    asyncio.run(_truncate_test_tables())


def _build_forecast_response(
    *,
    latitude: float,
    longitude: float,
    retrieved_at: datetime,
    dates: list[str],
    rain_overrides: dict[str, list[float | None]] | None = None,
    base_rain: float = 10.0,
) -> ForecastResponse:
    rain_overrides = rain_overrides or {}
    variables: dict[str, VariableForecast] = {}

    for var in WEATHER_VARIABLES:
        model_preds: dict[str, list[float | None]] = {}
        for idx, model in enumerate(FORECAST_MODELS):
            if var.id == "rain" and model.id in rain_overrides:
                model_preds[model.id] = list(rain_overrides[model.id])
            elif var.id == "rain":
                model_preds[model.id] = [round(base_rain + idx * 0.5 + d, 2) for d in range(len(dates))]
            elif var.id == "temp":
                model_preds[model.id] = [round(30.0 + idx * 0.2 + d * 0.1, 2) for d in range(len(dates))]
            else:
                model_preds[model.id] = [round(15.0 + idx * 0.4 + d * 0.3, 2) for d in range(len(dates))]

        weights, blended = blend_variable(dates=dates, model_predictions=model_preds, priors=MODEL_PRIORS)
        variables[var.id] = VariableForecast(
            variable=VariableMetadata(id=var.id, api_key=var.api_key, label=var.label, unit=var.unit),
            weights=weights,
            models=model_preds,
            blended=blended,
        )

    return ForecastResponse(
        latitude=latitude,
        longitude=longitude,
        elevation=55.0,
        timezone="Asia/Kolkata",
        retrieved_at=retrieved_at,
        forecast_days=len(dates),
        dates=dates,
        blending_method="consensus_mad_baseline",
        variables=variables,
    )


async def _override_test_db_session():
    engine = create_async_engine_from_url(_get_test_db_url())
    factory = create_session_factory(engine)
    try:
        async with factory() as session:
            yield session
    finally:
        await engine.dispose()


def test_seed_benchmark_locations_idempotent() -> None:
    async def _run():
        engine = create_async_engine_from_url(_get_test_db_url())
        factory = create_session_factory(engine)
        try:
            async with factory() as session:
                first = await seed_benchmark_locations(session)
                second = await seed_benchmark_locations(session)
                repo = ForecastHistoryRepository(session)
                all_locs = await repo.list_benchmark_locations(active_only=False)
                return first, second, all_locs
        finally:
            await engine.dispose()

    first, second, all_locs = asyncio.run(_run())
    assert len(first) == 5
    assert len(second) == 5
    assert len(all_locs) == 5
    assert [(loc.station_code, loc.name, loc.macro_region) for loc in all_locs] == [
        ("GAU", "Guwahati", "North-East"),
        ("BOM", "Mumbai", "West coast"),
        ("MAA", "Chennai", "Peninsula"),
        ("DEL", "New Delhi", "Indo-Gangetic"),
        ("BBI", "Bhubaneswar", "East coast"),
    ]


def test_save_two_snapshots_preserves_both_immutably() -> None:
    async def _run():
        engine = create_async_engine_from_url(_get_test_db_url())
        factory = create_session_factory(engine)
        try:
            async with factory() as session:
                await seed_benchmark_locations(session)
                repo = ForecastHistoryRepository(session)
                gau = await repo.get_location_by_station_code("GAU")
                assert gau is not None

                dates = ["2026-12-07", "2026-12-08"]
                snap1 = _build_forecast_response(
                    latitude=gau.latitude,
                    longitude=gau.longitude,
                    retrieved_at=datetime(2026, 12, 7, 1, 0, tzinfo=timezone.utc),
                    dates=dates,
                    base_rain=10.0,
                )
                snap2 = _build_forecast_response(
                    latitude=gau.latitude,
                    longitude=gau.longitude,
                    retrieved_at=datetime(2026, 12, 7, 13, 0, tzinfo=timezone.utc),
                    dates=dates,
                    base_rain=45.0,
                )
                run1 = await repo.save_forecast_snapshot(gau, snap1, batch_id="batch-1")
                run2 = await repo.save_forecast_snapshot(gau, snap2, batch_id="batch-2")

                detail1 = await repo.get_run_detail(run1.id)
                detail2 = await repo.get_run_detail(run2.id)
                runs, total = await repo.list_runs(station_code="GAU")
                return run1, run2, detail1, detail2, runs, total
        finally:
            await engine.dispose()

    run1, run2, detail1, detail2, runs, total = asyncio.run(_run())
    assert run1.id != run2.id
    assert total == 2
    assert [r.id for r, _ in runs] == [run2.id, run1.id]

    assert detail1 is not None and detail2 is not None
    # Verify run1 predictions remained 10.0-based while run2 stored 45.0-based predictions
    r1_rain = [p.predicted_value for p in detail1[2] if p.variable_id == "rain" and p.model_id == "ecmwf_ifs025"]
    r2_rain = [p.predicted_value for p in detail2[2] if p.variable_id == "rain" and p.model_id == "ecmwf_ifs025"]
    assert r1_rain == [10.0, 11.0]
    assert r2_rain == [45.0, 46.0]


def test_ist_run_local_date_and_lead_time_midnight_boundary() -> None:
    async def _run():
        engine = create_async_engine_from_url(_get_test_db_url())
        factory = create_session_factory(engine)
        try:
            async with factory() as session:
                await seed_benchmark_locations(session)
                repo = ForecastHistoryRepository(session)
                maa = await repo.get_location_by_station_code("MAA")
                assert maa is not None

                # 2026-12-06 20:00 UTC == 2026-12-07 01:30 IST (+05:30)
                captured_utc = datetime(2026, 12, 6, 20, 0, 0, tzinfo=timezone.utc)
                forecast = _build_forecast_response(
                    latitude=maa.latitude,
                    longitude=maa.longitude,
                    retrieved_at=captured_utc,
                    dates=["2026-12-07", "2026-12-08", "2026-12-09"],
                )
                run = await repo.save_forecast_snapshot(maa, forecast, batch_id="ist-boundary")
                detail = await repo.get_run_detail(run.id)
                return run, detail
        finally:
            await engine.dispose()

    run, detail = asyncio.run(_run())
    assert run.run_local_date == date(2026, 12, 7)
    assert detail is not None
    blended_rain = [b for b in detail[3] if b.variable_id == "rain"]
    assert [(b.valid_date, b.lead_time_days) for b in blended_rain] == [
        (date(2026, 12, 7), 0),
        (date(2026, 12, 8), 1),
        (date(2026, 12, 9), 2),
    ]


def test_null_predictions_stored_and_retrieved_as_none() -> None:
    async def _run():
        engine = create_async_engine_from_url(_get_test_db_url())
        factory = create_session_factory(engine)
        try:
            async with factory() as session:
                await seed_benchmark_locations(session)
                repo = ForecastHistoryRepository(session)
                del_loc = await repo.get_location_by_station_code("DEL")
                assert del_loc is not None

                # Day 2 is missing across ALL models; jma_seamless is missing on all days
                rain_overrides: dict[str, list[float | None]] = {
                    "ecmwf_ifs025": [4.0, 6.0, None],
                    "ecmwf_aifs025_single": [4.5, 5.5, None],
                    "gfs_seamless": [3.5, None, None],
                    "icon_seamless": [4.2, 5.8, None],
                    "ukmo_seamless": [4.1, 6.1, None],
                    "jma_seamless": [None, None, None],
                }
                forecast = _build_forecast_response(
                    latitude=del_loc.latitude,
                    longitude=del_loc.longitude,
                    retrieved_at=datetime(2026, 12, 7, 6, 0, tzinfo=timezone.utc),
                    dates=["2026-12-07", "2026-12-08", "2026-12-09"],
                    rain_overrides=rain_overrides,
                )
                run = await repo.save_forecast_snapshot(del_loc, forecast, batch_id="null-test")
                return run.id
        finally:
            await engine.dispose()

    run_id = asyncio.run(_run())
    app.dependency_overrides[get_db_session] = _override_test_db_session
    with TestClient(app) as client:
        resp = client.get(f"/api/v1/history/runs/{run_id}")

    assert resp.status_code == 200
    rain = resp.json()["variables"]["rain"]
    assert rain["models"]["jma_seamless"] == [None, None, None]
    assert rain["models"]["gfs_seamless"] == [3.5, None, None]
    assert rain["weights"]["jma_seamless"] == 0.0
    assert rain["blended"][2] == {
        "date": "2026-12-09",
        "lead_time_days": 2,
        "blended": None,
        "lower": None,
        "upper": None,
        "spread": None,
        "available_models": 0,
    }


def test_history_api_locations_runs_detail_and_404() -> None:
    async def _seed_and_capture():
        engine = create_async_engine_from_url(_get_test_db_url())
        factory = create_session_factory(engine)
        try:
            async with factory() as session:
                await seed_benchmark_locations(session)
                repo = ForecastHistoryRepository(session)
                gau = await repo.get_location_by_station_code("GAU")
                maa = await repo.get_location_by_station_code("MAA")
                bom = await repo.get_location_by_station_code("BOM")
                assert gau and maa and bom

                r1 = await repo.save_forecast_snapshot(
                    gau,
                    _build_forecast_response(
                        latitude=gau.latitude,
                        longitude=gau.longitude,
                        retrieved_at=datetime(2026, 12, 7, 4, 0, tzinfo=timezone.utc),
                        dates=["2026-12-07", "2026-12-08"],
                    ),
                    batch_id="batch-a",
                )
                r2 = await repo.save_forecast_snapshot(
                    maa,
                    _build_forecast_response(
                        latitude=maa.latitude,
                        longitude=maa.longitude,
                        retrieved_at=datetime(2026, 12, 7, 5, 0, tzinfo=timezone.utc),
                        dates=["2026-12-07", "2026-12-08"],
                    ),
                    batch_id="batch-a",
                )
                r3 = await repo.record_failed_run(
                    bom,
                    batch_id="batch-a",
                    error_message="Upstream 502",
                    captured_at_utc=datetime(2026, 12, 7, 6, 0, tzinfo=timezone.utc),
                )
                return r1.id, r2.id, r3.id
        finally:
            await engine.dispose()

    r1_id, r2_id, r3_id = asyncio.run(_seed_and_capture())
    app.dependency_overrides[get_db_session] = _override_test_db_session

    with TestClient(app) as client:
        locs_resp = client.get("/api/v1/history/locations")
        assert locs_resp.status_code == 200
        locs_body = locs_resp.json()
        assert locs_body["count"] == 5
        by_code = {loc["station_code"]: loc for loc in locs_body["locations"]}
        assert by_code["GAU"]["total_runs"] == 1
        assert by_code["MAA"]["total_runs"] == 1
        assert by_code["BOM"]["total_runs"] == 1
        assert by_code["DEL"]["total_runs"] == 0
        assert by_code["DEL"]["latest_captured_at_utc"] is None

        runs_resp = client.get("/api/v1/history/runs", params={"limit": 2, "offset": 0})
        assert runs_resp.status_code == 200
        runs_body = runs_resp.json()
        assert runs_body["total"] == 3
        assert [r["id"] for r in runs_body["runs"]] == [r3_id, r2_id]

        filtered_resp = client.get("/api/v1/history/runs", params={"station_code": "gau"})
        assert filtered_resp.status_code == 200
        assert filtered_resp.json()["total"] == 1
        assert filtered_resp.json()["runs"][0]["id"] == r1_id

        detail_resp = client.get(f"/api/v1/history/runs/{r2_id}")
        assert detail_resp.status_code == 200
        detail_body = detail_resp.json()
        assert detail_body["location"]["station_code"] == "MAA"
        assert detail_body["dates"] == ["2026-12-07", "2026-12-08"]
        assert detail_body["lead_times_days"] == [0, 1]
        assert set(detail_body["variables"].keys()) == {"rain", "temp", "wind"}
        assert detail_body["variables"]["rain"]["prior_weights"] == MODEL_PRIORS

        failed_detail = client.get(f"/api/v1/history/runs/{r3_id}")
        assert failed_detail.status_code == 200
        assert failed_detail.json()["status"] == "failed"
        assert failed_detail.json()["error_message"] == "Upstream 502"
        assert failed_detail.json()["variables"] == {}

        not_found = client.get("/api/v1/history/runs/999999")
        assert not_found.status_code == 404


def test_live_weather_routes_unaffected_when_db_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "elevation": 12.0,
                "timezone": "Asia/Kolkata",
                "daily": {
                    "time": ["2026-12-07"],
                    "precipitation_sum_ecmwf_ifs025": [1.0],
                    "temperature_2m_max_ecmwf_ifs025": [30.0],
                    "wind_speed_10m_max_ecmwf_ifs025": [15.0],
                },
            },
        )

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app.dependency_overrides[get_http_client] = lambda: mock_http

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

    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").status_code == 200
        assert client.get("/api/v1/weather/models").status_code == 200
        assert (
            client.get("/api/v1/weather/forecast", params={"latitude": 13.08, "longitude": 80.27}).status_code
            == 200
        )
        assert client.get("/api/v1/history/locations").status_code == 503
