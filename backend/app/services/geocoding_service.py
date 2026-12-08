from typing import Any

import httpx
from pydantic import ValidationError

from app.core.cache import TTLCache
from app.core.config import Settings
from app.core.exceptions import MalformedUpstreamResponseError
from app.models.weather import GeocodeResponse, LocationResult
from app.services.http_client import fetch_open_meteo_json


class GeocodingService:
    """Service for resolving location queries via the Open-Meteo Geocoding API."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        settings: Settings,
        cache: TTLCache[tuple[Any, ...], GeocodeResponse] | None = None,
    ) -> None:
        self._client = client
        self._settings = settings
        self._cache = cache

    async def search(
        self,
        name: str,
        count: int = 6,
        language: str = "en",
    ) -> GeocodeResponse:
        """Search geographical locations matching `name`."""
        query = name.strip()
        normalized_query = " ".join(query.lower().split())
        cache = self._cache if self._settings.geocode_cache_ttl_seconds > 0 else None
        cache_key = (normalized_query, count, language)
        if cache is not None:
            cached = cache.get(cache_key)
            if cached is not None:
                return cached.model_copy(update={"query": query})

        payload = await fetch_open_meteo_json(
            client=self._client,
            url=self._settings.open_meteo_geocoding_url,
            params={
                "name": query,
                "count": count,
                "language": language,
            },
            timeout_seconds=self._settings.http_timeout_seconds,
            service_name="Open-Meteo Geocoding",
        )

        raw_results = payload.get("results")
        if raw_results is None:
            response = GeocodeResponse(query=query, count=0, results=[])
            if cache is not None:
                cache.set(cache_key, response)
            return response

        if not isinstance(raw_results, list):
            raise MalformedUpstreamResponseError(
                "Open-Meteo Geocoding 'results' field must be a list."
            )

        results: list[LocationResult] = []
        for item in raw_results:
            if not isinstance(item, dict):
                raise MalformedUpstreamResponseError(
                    "Open-Meteo Geocoding result entry must be an object."
                )
            try:
                results.append(LocationResult.model_validate(item))
            except ValidationError as exc:
                raise MalformedUpstreamResponseError(
                    "Open-Meteo Geocoding result entry is missing required fields."
                ) from exc

        response = GeocodeResponse(query=query, count=len(results), results=results)
        if cache is not None:
            cache.set(cache_key, response)
        return response
