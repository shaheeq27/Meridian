from typing import Any

import httpx

from app.core.exceptions import (
    MalformedUpstreamResponseError,
    UpstreamServiceError,
    UpstreamTimeoutError,
)


async def fetch_open_meteo_json(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, str | int | float],
    timeout_seconds: float,
    service_name: str,
) -> dict[str, Any]:
    """Execute an async GET request against Open-Meteo and return a validated JSON object."""
    try:
        response = await client.get(url, params=params, timeout=timeout_seconds)
        response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise UpstreamTimeoutError(f"{service_name} request timed out after {timeout_seconds}s.") from exc
    except httpx.HTTPStatusError as exc:
        raise UpstreamServiceError(
            f"{service_name} returned HTTP {exc.response.status_code}."
        ) from exc
    except httpx.RequestError as exc:
        raise UpstreamServiceError(f"{service_name} request failed: {exc}") from exc

    try:
        payload = response.json()
    except (ValueError, TypeError) as exc:
        raise MalformedUpstreamResponseError(f"{service_name} returned invalid JSON.") from exc

    if not isinstance(payload, dict):
        raise MalformedUpstreamResponseError(f"{service_name} response must be a JSON object.")

    if payload.get("error") is True:
        reason = payload.get("reason") or "Unknown upstream API error"
        raise UpstreamServiceError(f"{service_name} API error: {reason}")

    return payload
