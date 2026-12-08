from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from typing import Annotated, Any, Final, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_BACKEND_DIR = Path(__file__).resolve().parents[2]
_ENV_FILE = _BACKEND_DIR / ".env"

WEATHER_PROVIDER: Final[str] = "open-meteo"
BLENDING_METHOD: Final[Literal["consensus_mad_baseline"]] = "consensus_mad_baseline"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Configuration metadata for an upstream forecast model."""

    id: str
    name: str
    category: str
    prior_weight: float


@dataclass(frozen=True, slots=True)
class VariableSpec:
    """Configuration metadata for a forecast weather variable."""

    id: str
    api_key: str
    label: str
    unit: str


FORECAST_MODELS: Final[tuple[ModelSpec, ...]] = (
    ModelSpec(id="ecmwf_ifs025", name="ECMWF IFS", category="Global NWP", prior_weight=1.10),
    ModelSpec(id="ecmwf_aifs025_single", name="ECMWF AIFS", category="AI / ML", prior_weight=1.15),
    ModelSpec(id="gfs_seamless", name="GFS", category="Global NWP", prior_weight=0.90),
    ModelSpec(id="icon_seamless", name="ICON", category="Global NWP", prior_weight=1.00),
    ModelSpec(id="ukmo_seamless", name="UKMO · NCUM", category="Unified Model", prior_weight=1.05),
    ModelSpec(id="jma_seamless", name="JMA", category="Global NWP", prior_weight=0.90),
)

MODEL_PRIORS: Final[dict[str, float]] = {model.id: model.prior_weight for model in FORECAST_MODELS}

WEATHER_VARIABLES: Final[tuple[VariableSpec, ...]] = (
    VariableSpec(id="rain", api_key="precipitation_sum", label="Rainfall", unit="mm"),
    VariableSpec(id="temp", api_key="temperature_2m_max", label="Max temp", unit="°C"),
    VariableSpec(id="wind", api_key="wind_speed_10m_max", label="Max wind", unit="km/h"),
)


class Settings(BaseSettings):
    """Application settings loaded from environment variables and optional .env."""

    model_config = SettingsConfigDict(
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    open_meteo_forecast_url: str = "https://api.open-meteo.com/v1/forecast"
    open_meteo_geocoding_url: str = "https://geocoding-api.open-meteo.com/v1/search"
    open_meteo_archive_url: str = "https://archive-api.open-meteo.com/v1/archive"
    open_meteo_previous_runs_url: str = "https://previous-runs-api.open-meteo.com/v1/forecast"
    previous_runs_provider_name: str = "open_meteo_previous_runs"
    http_timeout_seconds: float = 15.0
    default_forecast_days: int = 7
    default_observation_source: str = "open_meteo_era5_reanalysis"
    observation_reanalysis_lag_days: int = 5
    adaptive_artifacts_dir: str | None = None
    forecast_cache_ttl_seconds: int = Field(default=900, ge=0)
    geocode_cache_ttl_seconds: int = Field(default=3600, ge=0)
    cache_max_entries: int = Field(default=256, ge=0)
    database_url: str = "postgresql+asyncpg://postgres@127.0.0.1:5432/meridian"
    test_database_url: str | None = None
    cors_origins: Annotated[list[str], NoDecode] = [
        "http://localhost:8443",
        "http://127.0.0.1:8443",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: Any) -> list[str]:
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                parsed = json.loads(raw)
                if not isinstance(parsed, list):
                    raise ValueError("CORS_ORIGINS JSON must be an array of origin strings.")
                return [str(item).strip() for item in parsed if str(item).strip()]
            return [item.strip() for item in raw.split(",") if item.strip()]
        if isinstance(value, (list, tuple, set)):
            return [str(item).strip() for item in value if str(item).strip()]
        raise ValueError("CORS_ORIGINS must be a JSON array or comma-separated string.")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
