from datetime import date, datetime, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.cache import TTLCache
from app.core.config import FORECAST_MODELS, WEATHER_VARIABLES, Settings, get_settings
from app.data.database import (
    create_async_engine_from_url,
    create_session_factory,
    get_db_session,
    normalize_asyncpg_url,
)
from app.main import app, create_app, get_forecast_cache, get_geocode_cache, get_http_client


def _make_sample_forecast_payload() -> dict:
    dates = [f"2026-12-0{d}" for d in range(1, 8)]
    daily: dict[str, list] = {"time": dates}
    base = {
        "precipitation_sum": [1.0, 2.0, 0.0, 0.5, 4.0, 3.0, 2.5],
        "temperature_2m_max": [30.0, 30.5, 31.0, 31.2, 30.8, 30.4, 30.1],
        "wind_speed_10m_max": [14.0, 15.0, 16.0, 14.5, 13.5, 15.5, 16.5],
    }
    for var in WEATHER_VARIABLES:
        for idx, model in enumerate(FORECAST_MODELS):
            daily[f"{var.api_key}_{model.id}"] = [
                round(val + 0.1 * idx, 2) for val in base[var.api_key]
            ]
    return {
        "latitude": 13.08,
        "longitude": 80.27,
        "elevation": 16.0,
        "timezone": "Asia/Kolkata",
        "daily": daily,
    }


@pytest.fixture(autouse=True)
def _cleanup():
    yield
    app.dependency_overrides.clear()
    get_settings.cache_clear()


@pytest.mark.no_db
def test_cors_origins_parses_comma_separated_and_json_array(monkeypatch) -> None:
    monkeypatch.setenv("CORS_ORIGINS", "https://meridian.vercel.app, http://localhost:8443")
    get_settings.cache_clear()
    csv_settings = get_settings()
    assert csv_settings.cors_origins == ["https://meridian.vercel.app", "http://localhost:8443"]

    csv_app = create_app()
    with TestClient(csv_app) as client:
        resp = client.get("/health", headers={"Origin": "https://meridian.vercel.app"})
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == "https://meridian.vercel.app"

    monkeypatch.setenv("CORS_ORIGINS", '["https://preview.vercel.app","https://meridian.vercel.app"]')
    get_settings.cache_clear()
    json_settings = get_settings()
    assert json_settings.cors_origins == [
        "https://preview.vercel.app",
        "https://meridian.vercel.app",
    ]

    monkeypatch.setenv("CORS_ORIGINS", "")
    get_settings.cache_clear()
    assert get_settings().cors_origins == []


@pytest.mark.no_db
def test_ttl_cache_hit_expiry_lru_eviction_and_zero_ttl_disabled() -> None:
    now = [100.0]
    cache: TTLCache[tuple[str, int], str] = TTLCache(
        ttl_seconds=10.0,
        max_entries=2,
        clock=lambda: now[0],
    )
    assert cache.enabled is True

    cache.set(("a", 1), "first")
    cache.set(("b", 2), "second")
    assert cache.get(("a", 1)) == "first"  # Refreshes ("a", 1) MRU order

    # Evicts least-recently-used ("b", 2) when capacity 2 is exceeded.
    cache.set(("c", 3), "third")
    assert cache.get(("b", 2)) is None
    assert cache.get(("a", 1)) == "first"
    assert cache.get(("c", 3)) == "third"

    # Advance past TTL -> entries expire cleanly.
    now[0] = 111.0
    assert cache.get(("a", 1)) is None
    assert cache.get(("c", 3)) is None
    assert len(cache) == 0

    # TTL == 0 disables caching completely.
    disabled: TTLCache[tuple[str], str] = TTLCache(ttl_seconds=0, max_entries=10)
    assert disabled.enabled is False
    disabled.set(("k",), "val")
    assert disabled.get(("k",)) is None


@pytest.mark.no_db
def test_forecast_and_geocode_repeat_calls_hit_cache() -> None:
    calls = {"forecast": 0, "geocode": 0}
    forecast_payload = _make_sample_forecast_payload()
    geocode_payload = {
        "results": [
            {
                "name": "Chennai",
                "latitude": 13.08784,
                "longitude": 80.27847,
                "admin1": "Tamil Nadu",
                "country": "India",
                "country_code": "IN",
                "timezone": "Asia/Kolkata",
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding" in str(request.url) or "search" in str(request.url):
            calls["geocode"] += 1
            return httpx.Response(200, json=geocode_payload)
        calls["forecast"] += 1
        return httpx.Response(200, json=forecast_payload)

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    forecast_cache: TTLCache = TTLCache(ttl_seconds=900, max_entries=64)
    geocode_cache: TTLCache = TTLCache(ttl_seconds=3600, max_entries=64)

    async def _no_db():
        yield None

    app.dependency_overrides[get_http_client] = lambda: mock_http
    app.dependency_overrides[get_forecast_cache] = lambda: forecast_cache
    app.dependency_overrides[get_geocode_cache] = lambda: geocode_cache
    app.dependency_overrides[get_db_session] = _no_db
    app.dependency_overrides[get_settings] = lambda: Settings(
        forecast_cache_ttl_seconds=900,
        geocode_cache_ttl_seconds=3600,
    )

    with TestClient(app) as client:
        # Repeat identical forecast calls (including minor float rounding inside 3 decimals) -> 1 upstream request
        r1 = client.get("/api/v1/weather/forecast", params={"latitude": 13.0801, "longitude": 80.2702})
        r2 = client.get("/api/v1/weather/forecast", params={"latitude": 13.0804, "longitude": 80.2704})
        assert r1.status_code == 200 and r2.status_code == 200
        assert r1.json()["retrieved_at"] == r2.json()["retrieved_at"]
        assert calls["forecast"] == 1

        # Changing query key (`include_intelligence=false`) misses cache cleanly
        r3 = client.get(
            "/api/v1/weather/forecast",
            params={"latitude": 13.0801, "longitude": 80.2702, "include_intelligence": "false"},
        )
        assert r3.status_code == 200
        assert calls["forecast"] == 2

        # Geocode normalization ("Chennai" vs "  chennai ") -> 1 upstream request while preserving query echo
        g1 = client.get("/api/v1/weather/geocode", params={"name": "Chennai"})
        g2 = client.get("/api/v1/weather/geocode", params={"name": "  chennai  "})
        assert g1.status_code == 200 and g2.status_code == 200
        assert g1.json()["query"] == "Chennai"
        assert g2.json()["query"] == "chennai"
        assert calls["geocode"] == 1

        # TTL = 0 disables cache cleanly
        app.dependency_overrides[get_settings] = lambda: Settings(
            forecast_cache_ttl_seconds=0,
            geocode_cache_ttl_seconds=0,
        )
        assert client.get("/api/v1/weather/forecast", params={"latitude": 13.0801, "longitude": 80.2702}).status_code == 200
        assert calls["forecast"] == 3


@pytest.mark.no_db
def test_health_ready_endpoint_states(tmp_path: Path) -> None:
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

    # 1. Default artifacts present + unreachable DB -> HTTP 200 degraded with database="unavailable"
    app.dependency_overrides[get_db_session] = _unreachable_db
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").status_code == 200

        ready_resp = client.get("/health/ready")
        assert ready_resp.status_code == 200
        body = ready_resp.json()
        assert body["status"] == "degraded"
        assert body["database"] == "unavailable"
        assert body["version"] == "0.1.0"
        assert body["artifacts"] == {
            "adaptive_simplex_ml": True,
            "hist_gbr_ml": True,
            "uncertainty_calibrator": True,
            "metrics_report": True,
            "uncertainty_report": True,
        }

        # 2. Missing artifacts directory -> HTTP 503 degraded with all artifact flags False
        missing_dir = tmp_path / "no_artifacts"
        app.dependency_overrides[get_settings] = lambda: Settings(adaptive_artifacts_dir=str(missing_dir))
        missing_resp = client.get("/health/ready")
        assert missing_resp.status_code == 503
        missing_body = missing_resp.json()
        assert missing_body["status"] == "degraded"
        assert all(val is False for val in missing_body["artifacts"].values())


def test_health_ready_connected_with_test_db() -> None:
    test_url = get_settings().test_database_url
    if not test_url:
        pytest.skip("TEST_DATABASE_URL is not configured.")

    async def _test_db():
        engine = create_async_engine_from_url(test_url)
        factory = create_session_factory(engine)
        try:
            async with factory() as session:
                yield session
        finally:
            await engine.dispose()

    app.dependency_overrides[get_db_session] = _test_db
    with TestClient(app) as client:
        resp = client.get("/health/ready")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ready"
        assert body["database"] == "connected"
        assert all(val is True for val in body["artifacts"].values())


@pytest.mark.no_db
def test_normalize_asyncpg_url_variants() -> None:
    # 1. Neon connection string with postgresql://, sslmode=require, and channel_binding=require
    neon_url = "postgresql://user:pass@ep-xyz.neon.tech/neondb?sslmode=require&channel_binding=require"
    normalized_neon, neon_args = normalize_asyncpg_url(neon_url)
    assert normalized_neon == "postgresql+asyncpg://user:pass@ep-xyz.neon.tech/neondb"
    assert neon_args == {"ssl": "require"}
    neon_engine = create_async_engine_from_url(neon_url)
    assert neon_engine.url.drivername == "postgresql+asyncpg"

    # 2. Render connection string with postgres:// scheme
    render_url = "postgres://user:pass@dpg-xyz/meridian"
    normalized_render, render_args = normalize_asyncpg_url(render_url)
    assert normalized_render == "postgresql+asyncpg://user:pass@dpg-xyz/meridian"
    assert render_args == {}
    render_engine = create_async_engine_from_url(render_url)
    assert render_engine.url.drivername == "postgresql+asyncpg"

    # 3. sslmode=disable strips query param without forcing SSL and preserves unrelated params
    disabled_url = "postgresql://postgres@127.0.0.1:5433/meridian?sslmode=disable&application_name=meridian"
    normalized_disabled, disabled_args = normalize_asyncpg_url(disabled_url)
    assert normalized_disabled == "postgresql+asyncpg://postgres@127.0.0.1:5433/meridian?application_name=meridian"
    assert disabled_args == {}

    # 4. Local asyncpg URL passes through unchanged
    local_url = "postgresql+asyncpg://postgres@127.0.0.1:5433/meridian"
    normalized_local, local_args = normalize_asyncpg_url(local_url)
    assert normalized_local == local_url
    assert local_args == {}
