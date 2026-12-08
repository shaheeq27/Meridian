from datetime import date
import math
from typing import Any

import httpx

from app.core.exceptions import (
    MalformedUpstreamResponseError,
    UpstreamServiceError,
    UpstreamTimeoutError,
)


def is_valid_number(value: Any) -> bool:
    """Return True if `value` is a finite int/float (excluding booleans)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def normalize_optional_float(value: Any, field_name: str, service_name: str) -> float | None:
    """Validate and coerce an optional numeric scalar from an upstream JSON object."""
    if value is None:
        return None
    if not is_valid_number(value):
        raise MalformedUpstreamResponseError(
            f"Expected numeric '{field_name}' in {service_name} payload."
        )
    return float(value)


def normalize_optional_str(value: Any, field_name: str, service_name: str) -> str | None:
    """Validate an optional string scalar from an upstream JSON object."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise MalformedUpstreamResponseError(
            f"Expected string '{field_name}' in {service_name} payload."
        )
    return value


def extract_daily_object(payload: dict[str, Any], service_name: str) -> tuple[dict[str, Any], list[str]]:
    """Extract and validate the `daily` block and non-empty `daily.time` string list."""
    daily = payload.get("daily")
    if not isinstance(daily, dict):
        raise MalformedUpstreamResponseError(f"{service_name} payload is missing 'daily' object.")

    raw_dates = daily.get("time")
    if not isinstance(raw_dates, list) or not raw_dates or not all(
        isinstance(item, str) and item for item in raw_dates
    ):
        raise MalformedUpstreamResponseError(
            f"{service_name} 'daily.time' must be a non-empty list of date strings."
        )
    return daily, list(raw_dates)


def parse_iso_dates(raw_dates: list[str], service_name: str) -> list[date]:
    """Parse YYYY-MM-DD strings into Python `date` objects, raising on invalid syntax."""
    parsed: list[date] = []
    for raw in raw_dates:
        try:
            parsed.append(date.fromisoformat(raw))
        except ValueError as exc:
            raise MalformedUpstreamResponseError(
                f"{service_name} returned invalid ISO date {raw!r} in 'daily.time'."
            ) from exc
    return parsed


def normalize_numeric_series(
    raw_series: Any,
    expected_length: int,
    series_key: str,
) -> list[float | None]:
    """Validate a daily numeric list, preserving None without coercing missing values to zero."""
    if raw_series is None:
        return [None] * expected_length

    if not isinstance(raw_series, list):
        raise MalformedUpstreamResponseError(f"Expected list for '{series_key}' in 'daily'.")

    if len(raw_series) != expected_length:
        raise MalformedUpstreamResponseError(
            f"Series '{series_key}' length ({len(raw_series)}) does not match 'daily.time' ({expected_length})."
        )

    normalized: list[float | None] = []
    for item in raw_series:
        if item is None:
            normalized.append(None)
        elif is_valid_number(item):
            normalized.append(float(item))
        else:
            raise MalformedUpstreamResponseError(
                f"Invalid value {item!r} in series '{series_key}'."
            )
    return normalized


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
