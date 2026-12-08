from datetime import date, datetime, timezone

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base for Meridian PostgreSQL ORM models."""


class LocationORM(Base):
    """Monitored benchmark or query location for historical forecast captures."""

    __tablename__ = "locations"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    station_code: Mapped[str | None] = mapped_column(String(16), unique=True, nullable=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    admin1: Mapped[str | None] = mapped_column(String(120), nullable=True)
    country: Mapped[str] = mapped_column(
        String(120), nullable=False, default="India", server_default="India"
    )
    sub_region: Mapped[str | None] = mapped_column(String(120), nullable=True)
    macro_region: Mapped[str | None] = mapped_column(String(64), nullable=True)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    elevation: Mapped[float | None] = mapped_column(Float, nullable=True)
    timezone: Mapped[str] = mapped_column(
        String(64), nullable=False, default="Asia/Kolkata", server_default="Asia/Kolkata"
    )
    is_benchmark: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        server_default=func.now(),
    )

    runs: Mapped[list["ForecastRunORM"]] = relationship(back_populates="location")
    observations: Mapped[list["DailyObservationORM"]] = relationship(
        back_populates="location",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class ForecastRunORM(Base):
    """Immutable metadata record for a single captured multi-model forecast run."""

    __tablename__ = "forecast_runs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    batch_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    location_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("locations.id"), index=True, nullable=False
    )
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    blending_method: Mapped[str] = mapped_column(String(64), nullable=False)
    captured_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), index=True, nullable=False
    )
    run_local_date: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    timezone: Mapped[str] = mapped_column(String(64), nullable=False)
    forecast_days: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    location: Mapped[LocationORM] = relationship(back_populates="runs")
    predictions: Mapped[list["ModelPredictionORM"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    blended_forecasts: Mapped[list["BlendedForecastORM"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    model_weights: Mapped[list["RunModelWeightORM"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class ModelPredictionORM(Base):
    """Raw individual model prediction stored immutably per run, variable, and valid date."""

    __tablename__ = "model_predictions"
    __table_args__ = (
        UniqueConstraint(
            "run_id",
            "model_id",
            "variable_id",
            "valid_date",
            name="uq_model_predictions_run_model_var_date",
        ),
        Index("ix_model_predictions_valid_var_model", "valid_date", "variable_id", "model_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("forecast_runs.id", ondelete="CASCADE"), nullable=False
    )
    model_id: Mapped[str] = mapped_column(String(64), nullable=False)
    variable_id: Mapped[str] = mapped_column(String(32), nullable=False)
    valid_date: Mapped[date] = mapped_column(Date, nullable=False)
    lead_time_days: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_value: Mapped[float | None] = mapped_column(Float, nullable=True)

    run: Mapped[ForecastRunORM] = relationship(back_populates="predictions")


class BlendedForecastORM(Base):
    """Blended daily consensus output and inter-model spread for an archived forecast run."""

    __tablename__ = "blended_forecasts"
    __table_args__ = (
        UniqueConstraint(
            "run_id",
            "variable_id",
            "valid_date",
            name="uq_blended_forecasts_run_var_date",
        ),
        Index("ix_blended_forecasts_valid_var", "valid_date", "variable_id"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("forecast_runs.id", ondelete="CASCADE"), nullable=False
    )
    variable_id: Mapped[str] = mapped_column(String(32), nullable=False)
    valid_date: Mapped[date] = mapped_column(Date, nullable=False)
    lead_time_days: Mapped[int] = mapped_column(Integer, nullable=False)
    blended_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    lower_bound: Mapped[float | None] = mapped_column(Float, nullable=True)
    upper_bound: Mapped[float | None] = mapped_column(Float, nullable=True)
    spread: Mapped[float | None] = mapped_column(Float, nullable=True)
    available_models: Mapped[int] = mapped_column(Integer, nullable=False)

    run: Mapped[ForecastRunORM] = relationship(back_populates="blended_forecasts")


class RunModelWeightORM(Base):
    """Model prior and assigned blending weight recorded per run and variable."""

    __tablename__ = "run_model_weights"
    __table_args__ = (
        UniqueConstraint(
            "run_id",
            "variable_id",
            "model_id",
            name="uq_run_model_weights_run_var_model",
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("forecast_runs.id", ondelete="CASCADE"), nullable=False
    )
    variable_id: Mapped[str] = mapped_column(String(32), nullable=False)
    model_id: Mapped[str] = mapped_column(String(64), nullable=False)
    prior_weight: Mapped[float] = mapped_column(Float, nullable=False)
    assigned_weight: Mapped[float] = mapped_column(Float, nullable=False)

    run: Mapped[ForecastRunORM] = relationship(back_populates="model_weights")


class DailyObservationORM(Base):
    """Daily weather observation or reanalysis record tied to a location and source."""

    __tablename__ = "daily_observations"
    __table_args__ = (
        UniqueConstraint(
            "location_id",
            "valid_date",
            "variable_id",
            "source",
            name="uq_daily_observations_loc_date_var_source",
        ),
        Index("ix_daily_observations_loc_var_date", "location_id", "variable_id", "valid_date"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    location_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("locations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    valid_date: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    variable_id: Mapped[str] = mapped_column(String(32), nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    observed_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    ingested_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    location: Mapped[LocationORM] = relationship(back_populates="observations")
