import json
from collections.abc import Callable

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.config import FORECAST_MODELS, WEATHER_VARIABLES
from app.main import app, get_http_client


def _make_sample_open_meteo_payload(omit_models: set[str] | None = None) -> dict:
    omit_models = omit_models or set()
    dates = [f"2026-12-0{d}" for d in range(1, 8)]
    daily: dict[str, list] = {"time": dates}

    sample_base = {
        "precipitation_sum": [12.0, 24.5, 5.0, 0.0, 1.2, 8.4, 15.0],
        "temperature_2m_max": [30.1, 29.4, 31.0, 32.2, 32.8, 31.5, 30.0],
        "wind_speed_10m_max": [18.0, 24.0, 16.5, 14.0, 15.2, 20.1, 22.0],
    }
    offsets = {
        "ecmwf_ifs025": 0.0,
        "ecmwf_aifs025_single": 0.4,
        "gfs_seamless": -0.8,
        "icon_seamless": 0.2,
        "ukmo_seamless": -0.3,
        "jma_seamless": 1.1,
    }

    for var in WEATHER_VARIABLES:
        for model in FORECAST_MODELS:
            if model.id in omit_models:
                continue
            delta = offsets[model.id]
            daily[f"{var.api_key}_{model.id}"] = [
                round(max(0.0, val + delta), 2) if var.id == "rain" else round(val + delta, 2)
                for val in sample_base[var.api_key]
            ]

    return {
        "latitude": 13.125,
        "longitude": 80.25,
        "elevation": 16.0,
        "timezone": "Asia/Kolkata",
        "daily": daily,
    }


def _client_with_handler(handler: Callable[[httpx.Request], httpx.Response]):
    transport = httpx.MockTransport(handler)
    mock_http_client = httpx.AsyncClient(transport=transport)
    app.dependency_overrides[get_http_client] = lambda: mock_http_client
    return mock_http_client


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    app.dependency_overrides.clear()


def test_root_and_health_preserved() -> None:
    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert root_resp.json()["name"] == "Meridian"

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "healthy", "service": "meridian-backend"}


def test_list_models_catalog() -> None:
    with TestClient(app) as client:
        resp = client.get("/api/v1/weather/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["provider"] == "open-meteo"
    assert body["default_forecast_days"] == 7
    assert body["blending_method"] == "consensus_mad_baseline"
    assert [m["id"] for m in body["models"]] == [
        "ecmwf_ifs025",
        "ecmwf_aifs025_single",
        "gfs_seamless",
        "icon_seamless",
        "ukmo_seamless",
        "jma_seamless",
    ]
    assert [m["prior_weight"] for m in body["models"]] == [1.10, 1.15, 0.90, 1.00, 1.05, 0.90]
    assert [v["id"] for v in body["variables"]] == ["rain", "temp", "wind"]


def test_geocode_success_and_query_params() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": 1264527,
                        "name": "Chennai",
                        "latitude": 13.08784,
                        "longitude": 80.27847,
                        "admin1": "Tamil Nadu",
                        "country": "India",
                        "country_code": "IN",
                        "timezone": "Asia/Kolkata",
                    }
                ]
            },
        )

    _client_with_handler(handler)
    with TestClient(app) as client:
        resp = client.get("/api/v1/weather/geocode", params={"name": "Chennai"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["query"] == "Chennai"
    assert body["count"] == 1
    assert body["results"][0]["name"] == "Chennai"
    assert body["results"][0]["admin1"] == "Tamil Nadu"
    assert body["results"][0]["country_code"] == "IN"
    assert "name=Chennai" in captured["url"]
    assert "count=6" in captured["url"]
    assert "language=en" in captured["url"]


def test_geocode_empty_results() -> None:
    _client_with_handler(lambda _: httpx.Response(200, json={"generationtime_ms": 0.2}))
    with TestClient(app) as client:
        resp = client.get("/api/v1/weather/geocode", params={"name": "Zzzzznowhere"})

    assert resp.status_code == 200
    assert resp.json() == {"query": "Zzzzznowhere", "count": 0, "results": []}


def test_geocode_short_query_validation_422() -> None:
    with TestClient(app) as client:
        assert client.get("/api/v1/weather/geocode", params={"name": "C"}).status_code == 422
        assert client.get("/api/v1/weather/geocode", params={"name": "  "}).status_code == 422


def test_geocode_timeout_and_upstream_error() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    _client_with_handler(timeout_handler)
    with TestClient(app) as client:
        assert client.get("/api/v1/weather/geocode", params={"name": "Chennai"}).status_code == 504

    _client_with_handler(lambda _: httpx.Response(500, text="upstream down"))
    with TestClient(app) as client:
        assert client.get("/api/v1/weather/geocode", params={"name": "Chennai"}).status_code == 502


def test_forecast_valid_6_model_response() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        return httpx.Response(200, json=_make_sample_open_meteo_payload())

    _client_with_handler(handler)
    with TestClient(app) as client:
        resp = client.get("/api/v1/weather/forecast", params={"latitude": 13.08, "longitude": 80.27})

    assert resp.status_code == 200
    body = resp.json()
    assert body["latitude"] == 13.08
    assert body["longitude"] == 80.27
    assert body["elevation"] == 16.0
    assert body["timezone"] == "Asia/Kolkata"
    assert body["forecast_days"] == 7
    assert body["blending_method"] == "consensus_mad_baseline"
    assert len(body["dates"]) == 7

    for var_key in ("rain", "temp", "wind"):
        var_block = body["variables"][var_key]
        assert sum(var_block["weights"].values()) == pytest.approx(1.0)
        assert len(var_block["models"]) == 6
        assert len(var_block["blended"]) == 7
        assert all(point["available_models"] == 6 for point in var_block["blended"])

    assert "timezone=auto" in captured["url"]
    assert "forecast_days=7" in captured["url"]
    assert "ecmwf_ifs025" in captured["url"]
    assert "precipitation_sum" in captured["url"]


def test_forecast_missing_model_preserved_as_null() -> None:
    payload = _make_sample_open_meteo_payload(omit_models={"jma_seamless"})
    # Also inject a partial null inside gfs_seamless rain on day 0
    payload["daily"]["precipitation_sum_gfs_seamless"][0] = None

    _client_with_handler(lambda _: httpx.Response(200, json=payload))
    with TestClient(app) as client:
        resp = client.get("/api/v1/weather/forecast", params={"latitude": 13.08, "longitude": 80.27})

    assert resp.status_code == 200
    rain = resp.json()["variables"]["rain"]
    assert rain["models"]["jma_seamless"] == [None] * 7
    assert rain["weights"]["jma_seamless"] == 0.0
    assert rain["models"]["gfs_seamless"][0] is None
    assert rain["blended"][0]["available_models"] == 4
    assert rain["blended"][1]["available_models"] == 5


def test_forecast_malformed_payload_returns_502() -> None:
    bad_payloads = [
        {"elevation": 10.0},  # missing daily
        {"daily": {"time": []}},  # empty time
        {"daily": {"time": ["2026-12-01", "2026-12-02"], "precipitation_sum_ecmwf_ifs025": [1.0]}},  # length mismatch
    ]
    for bad in bad_payloads:
        _client_with_handler(lambda _, p=bad: httpx.Response(200, json=p))
        with TestClient(app) as client:
            resp = client.get("/api/v1/weather/forecast", params={"latitude": 13.08, "longitude": 80.27})
            assert resp.status_code == 502

    _client_with_handler(lambda _: httpx.Response(200, content=b"not-json"))
    with TestClient(app) as client:
        resp = client.get("/api/v1/weather/forecast", params={"latitude": 13.08, "longitude": 80.27})
        assert resp.status_code == 502


def test_forecast_invalid_coordinates_return_422() -> None:
    with TestClient(app) as client:
        assert client.get("/api/v1/weather/forecast", params={"latitude": 91.0, "longitude": 80.0}).status_code == 422
        assert client.get("/api/v1/weather/forecast", params={"latitude": -91.0, "longitude": 80.0}).status_code == 422
        assert client.get("/api/v1/weather/forecast", params={"latitude": 13.0, "longitude": 181.0}).status_code == 422
        assert client.get("/api/v1/weather/forecast", params={"latitude": 13.0, "longitude": -181.0}).status_code == 422


def test_forecast_timeout_and_upstream_error() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    _client_with_handler(timeout_handler)
    with TestClient(app) as client:
        assert client.get("/api/v1/weather/forecast", params={"latitude": 13.08, "longitude": 80.27}).status_code == 504

    _client_with_handler(lambda _: httpx.Response(503, text="service unavailable"))
    with TestClient(app) as client:
        assert client.get("/api/v1/weather/forecast", params={"latitude": 13.08, "longitude": 80.27}).status_code == 502


def test_cors_allows_configured_frontend_origins() -> None:
    with TestClient(app) as client:
        for origin in ("http://localhost:8443", "http://localhost:5173"):
            resp = client.get("/api/v1/weather/models", headers={"Origin": origin})
            assert resp.status_code == 200
            assert resp.headers.get("access-control-allow-origin") == origin
