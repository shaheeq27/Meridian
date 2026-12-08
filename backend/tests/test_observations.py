import asyncio
from datetime import date, datetime, timezone

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    MalformedUpstreamResponseError,
    UpstreamServiceError,
    UpstreamTimeoutError,
)
from app.data.database import (
    create_async_engine_from_url,
    create_session_factory,
    get_db_session,
)
from app.data.db_models import DailyObservationORM
from app.data.observation_repository import ObservationRepository
from app.data.repository import ForecastHistoryRepository
from app.data.seed_locations import seed_benchmark_locations
from app.main import app
from app.models.observations import ObservationRecord
from app.services.observation_service import ObservationService


def _get_test_db_url() -> str:
    url = get_settings().test_database_url
    if not url:
        raise RuntimeError("TEST_DATABASE_URL must be configured to run M9 observation tests.")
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


@pytest.mark.no_db
def test_observation_service_parses_batch_and_preserves_none() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "latitude": 26.18,
                "longitude": 91.75,
                "elevation": 55.0,
                "timezone": "Asia/Kolkata",
                "daily": {
                    "time": ["2026-11-01", "2026-11-02"],
                    "precipitation_sum": [14.2, None],
                    "temperature_2m_max": [28.4, 29.1],
                    "wind_speed_10m_max": [None, 12.6],
                },
            },
        )

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            service = ObservationService(client=client, settings=Settings())
            return await service.fetch_daily_observations(
                latitude=26.18,
                longitude=91.75,
                start_date=date(2026, 11, 1),
                end_date=date(2026, 11, 2),
                timezone="Asia/Kolkata",
            )

    batch = asyncio.run(_run())
    assert batch.source == "open_meteo_era5_reanalysis"
    assert batch.dates == [date(2026, 11, 1), date(2026, 11, 2)]
    assert len(batch.records) == 6

    by_key = {(r.valid_date, r.variable_id): r.observed_value for r in batch.records}
    assert by_key[(date(2026, 11, 1), "rain")] == 14.2
    assert by_key[(date(2026, 11, 2), "rain")] is None
    assert by_key[(date(2026, 11, 1), "wind")] is None
    assert by_key[(date(2026, 11, 2), "wind")] == 12.6
    assert by_key[(date(2026, 11, 1), "temp")] == 28.4

    assert "start_date=2026-11-01" in captured["url"]
    assert "end_date=2026-11-02" in captured["url"]
    assert "precipitation_sum" in captured["url"]


@pytest.mark.no_db
def test_observation_service_errors_and_validation() -> None:
    async def _run_with_handler(handler):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            service = ObservationService(client=client, settings=Settings())
            return await service.fetch_daily_observations(
                latitude=13.08,
                longitude=80.27,
                start_date=date(2026, 11, 1),
                end_date=date(2026, 11, 2),
            )

    # Date order validation
    async def _invalid_dates():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200))) as client:
            service = ObservationService(client=client, settings=Settings())
            await service.fetch_daily_observations(13.08, 80.27, date(2026, 11, 5), date(2026, 11, 1))

    with pytest.raises(ValueError, match="start_date"):
        asyncio.run(_invalid_dates())

    # Mismatched series length
    with pytest.raises(MalformedUpstreamResponseError, match="length"):
        asyncio.run(
            _run_with_handler(
                lambda _: httpx.Response(
                    200,
                    json={
                        "daily": {
                            "time": ["2026-11-01", "2026-11-02"],
                            "precipitation_sum": [1.0],
                            "temperature_2m_max": [30.0, 31.0],
                            "wind_speed_10m_max": [10.0, 11.0],
                        }
                    },
                )
            )
        )

    # Timeout -> UpstreamTimeoutError
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(UpstreamTimeoutError):
        asyncio.run(_run_with_handler(timeout_handler))

    # HTTP 500 -> UpstreamServiceError
    with pytest.raises(UpstreamServiceError):
        asyncio.run(_run_with_handler(lambda _: httpx.Response(500, text="archive unavailable")))


def test_upsert_observations_idempotency_and_multisource_coexistence() -> None:
    async def _run():
        engine = create_async_engine_from_url(_get_test_db_url())
        factory = create_session_factory(engine)
        try:
            async with factory() as session:
                await seed_benchmark_locations(session)
                gau = await ForecastHistoryRepository(session).get_location_by_station_code("GAU")
                assert gau is not None
                repo = ObservationRepository(session)

                initial_records = [
                    ObservationRecord(valid_date=date(2026, 11, 1), variable_id="rain", observed_value=5.0),
                    ObservationRecord(valid_date=date(2026, 11, 1), variable_id="temp", observed_value=28.0),
                    ObservationRecord(valid_date=date(2026, 11, 1), variable_id="wind", observed_value=11.0),
                    ObservationRecord(valid_date=date(2026, 11, 2), variable_id="rain", observed_value=0.0),
                    ObservationRecord(valid_date=date(2026, 11, 2), variable_id="temp", observed_value=29.0),
                    ObservationRecord(valid_date=date(2026, 11, 2), variable_id="wind", observed_value=12.0),
                ]
                await repo.upsert_observations(
                    location_id=gau.id,
                    source="open_meteo_era5_reanalysis",
                    records=initial_records,
                    ingested_at_utc=datetime(2026, 12, 6, 0, 0, tzinfo=timezone.utc),
                )

                # Re-run upsert with revised value and explicit None on day 2 rain
                updated_records = [
                    ObservationRecord(valid_date=date(2026, 11, 1), variable_id="rain", observed_value=7.5),
                    ObservationRecord(valid_date=date(2026, 11, 2), variable_id="rain", observed_value=None),
                ]
                await repo.upsert_observations(
                    location_id=gau.id,
                    source="open_meteo_era5_reanalysis",
                    records=updated_records,
                    ingested_at_utc=datetime(2026, 12, 7, 0, 0, tzinfo=timezone.utc),
                )

                # Add a distinct observation source for the exact same date & variable
                await repo.upsert_observations(
                    location_id=gau.id,
                    source="imd_station_mock",
                    records=[
                        ObservationRecord(valid_date=date(2026, 11, 1), variable_id="rain", observed_value=9.2)
                    ],
                    ingested_at_utc=datetime(2026, 12, 7, 0, 0, tzinfo=timezone.utc),
                )

                total_count = int(
                    (await session.execute(select(func.count(DailyObservationORM.id)))).scalar_one()
                )
                era5_rows = await repo.get_observations("GAU", source="open_meteo_era5_reanalysis")
                imd_rows = await repo.get_observations("GAU", source="imd_station_mock")
                return total_count, era5_rows, imd_rows
        finally:
            await engine.dispose()

    total_count, era5_rows, imd_rows = asyncio.run(_run())
    assert total_count == 7  # 6 ERA5 + 1 imd_station_mock (zero duplicates from re-upsert)
    assert len(era5_rows) == 6
    era5_rain = {r.valid_date: r.observed_value for r in era5_rows if r.variable_id == "rain"}
    assert era5_rain[date(2026, 11, 1)] == 7.5
    assert era5_rain[date(2026, 11, 2)] is None

    assert len(imd_rows) == 1
    assert imd_rows[0].observed_value == 9.2


def test_observations_api_coverage_and_queries() -> None:
    async def _seed():
        engine = create_async_engine_from_url(_get_test_db_url())
        factory = create_session_factory(engine)
        try:
            async with factory() as session:
                await seed_benchmark_locations(session)
                hist_repo = ForecastHistoryRepository(session)
                obs_repo = ObservationRepository(session)
                gau = await hist_repo.get_location_by_station_code("GAU")
                maa = await hist_repo.get_location_by_station_code("MAA")
                assert gau and maa

                await obs_repo.upsert_observations(
                    location_id=gau.id,
                    source="open_meteo_era5_reanalysis",
                    records=[
                        ObservationRecord(valid_date=date(2026, 11, 1), variable_id="rain", observed_value=12.4),
                        ObservationRecord(valid_date=date(2026, 11, 1), variable_id="temp", observed_value=27.5),
                        ObservationRecord(valid_date=date(2026, 11, 1), variable_id="wind", observed_value=10.2),
                        ObservationRecord(valid_date=date(2026, 11, 2), variable_id="rain", observed_value=None),
                        ObservationRecord(valid_date=date(2026, 11, 2), variable_id="temp", observed_value=28.0),
                        ObservationRecord(valid_date=date(2026, 11, 2), variable_id="wind", observed_value=9.5),
                    ],
                    ingested_at_utc=datetime(2026, 12, 7, 1, 0, tzinfo=timezone.utc),
                )
                await obs_repo.upsert_observations(
                    location_id=maa.id,
                    source="open_meteo_era5_reanalysis",
                    records=[
                        ObservationRecord(valid_date=date(2026, 11, 1), variable_id="rain", observed_value=3.1),
                    ],
                    ingested_at_utc=datetime(2026, 12, 7, 1, 0, tzinfo=timezone.utc),
                )
        finally:
            await engine.dispose()

    asyncio.run(_seed())
    app.dependency_overrides[get_db_session] = _override_test_db_session

    with TestClient(app) as client:
        cov_resp = client.get("/api/v1/observations/coverage")
        assert cov_resp.status_code == 200
        cov_body = cov_resp.json()
        assert cov_body["source"] == "open_meteo_era5_reanalysis"
        assert cov_body["count"] == 5
        by_code = {loc["station_code"]: loc for loc in cov_body["locations"]}
        assert by_code["GAU"] == {
            "station_code": "GAU",
            "name": "Guwahati",
            "macro_region": "North-East",
            "source": "open_meteo_era5_reanalysis",
            "min_date": "2026-11-01",
            "max_date": "2026-11-02",
            "total_rows": 6,
            "non_null_rows": 5,
        }
        assert by_code["DEL"]["total_rows"] == 0
        assert by_code["DEL"]["min_date"] is None

        list_resp = client.get(
            "/api/v1/observations",
            params={
                "station_code": "gau",
                "variable": "rain",
                "start_date": "2026-11-01",
                "end_date": "2026-11-02",
            },
        )
        assert list_resp.status_code == 200
        list_body = list_resp.json()
        assert list_body["station_code"] == "GAU"
        assert list_body["count"] == 2
        assert list_body["observations"][0]["observed_value"] == 12.4
        assert list_body["observations"][0]["unit"] == "mm"
        assert list_body["observations"][0]["source"] == "open_meteo_era5_reanalysis"
        assert list_body["observations"][1]["observed_value"] is None

        # Unknown station -> 404
        assert client.get("/api/v1/observations", params={"station_code": "UNKNOWN"}).status_code == 404

        # Invalid date window -> 422
        assert (
            client.get(
                "/api/v1/observations",
                params={"station_code": "GAU", "start_date": "2026-11-10", "end_date": "2026-11-01"},
            ).status_code
            == 422
        )
