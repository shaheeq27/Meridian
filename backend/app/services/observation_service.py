from datetime import date

import httpx

from app.core.config import WEATHER_VARIABLES, Settings
from app.models.observations import DailyObservationBatch, ObservationRecord
from app.services.http_client import (
    extract_daily_object,
    fetch_open_meteo_json,
    normalize_numeric_series,
    normalize_optional_float,
    normalize_optional_str,
    parse_iso_dates,
)


class ObservationService:
    """Service for retrieving historical reanalysis observations via Open-Meteo Archive API."""

    _SERVICE_NAME = "Open-Meteo Archive"

    def __init__(self, client: httpx.AsyncClient, settings: Settings) -> None:
        self._client = client
        self._settings = settings

    async def fetch_daily_observations(
        self,
        latitude: float,
        longitude: float,
        start_date: date,
        end_date: date,
        timezone: str = "auto",
    ) -> DailyObservationBatch:
        """Fetch daily ERA5 reanalysis observations in one batched call per location."""
        if start_date > end_date:
            raise ValueError(
                f"start_date ({start_date.isoformat()}) must not be after end_date ({end_date.isoformat()})."
            )

        payload = await fetch_open_meteo_json(
            client=self._client,
            url=self._settings.open_meteo_archive_url,
            params={
                "latitude": latitude,
                "longitude": longitude,
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "daily": ",".join(var.api_key for var in WEATHER_VARIABLES),
                "timezone": timezone,
            },
            timeout_seconds=self._settings.http_timeout_seconds,
            service_name=self._SERVICE_NAME,
        )

        daily, raw_dates = extract_daily_object(payload, self._SERVICE_NAME)
        dates = parse_iso_dates(raw_dates, self._SERVICE_NAME)
        elevation = normalize_optional_float(payload.get("elevation"), "elevation", self._SERVICE_NAME)
        tz_name = normalize_optional_str(payload.get("timezone"), "timezone", self._SERVICE_NAME)

        records: list[ObservationRecord] = []
        for var in WEATHER_VARIABLES:
            series = normalize_numeric_series(
                raw_series=daily.get(var.api_key),
                expected_length=len(dates),
                series_key=var.api_key,
            )
            for valid_date, observed_value in zip(dates, series):
                records.append(
                    ObservationRecord(
                        valid_date=valid_date,
                        variable_id=var.id,
                        observed_value=observed_value,
                    )
                )

        return DailyObservationBatch(
            latitude=latitude,
            longitude=longitude,
            elevation=elevation,
            timezone=tz_name,
            source=self._settings.default_observation_source,
            start_date=start_date,
            end_date=end_date,
            dates=dates,
            records=records,
        )
