from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
import math
from typing import Final, Literal

IMDSeason = Literal["Winter", "Pre-monsoon", "Monsoon", "Post-monsoon"]

IMD_SEASON_ORDER: Final[tuple[IMDSeason, ...]] = (
    "Winter",
    "Pre-monsoon",
    "Monsoon",
    "Post-monsoon",
)


@dataclass(frozen=True, slots=True)
class VerificationMetrics:
    """Standard deterministic forecast verification metrics for `(predicted, observed)` pairs."""

    sample_count: int
    rmse: float | None
    mae: float | None
    mbe: float | None
    correlation: float | None


def get_imd_season(target_date: date) -> IMDSeason:
    """Map a calendar date to the official India Meteorological Department (IMD) season."""
    month = target_date.month
    if month in (1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Pre-monsoon"
    if month in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-monsoon"


def compute_verification_metrics(pairs: Sequence[tuple[float, float]]) -> VerificationMetrics:
    """Compute RMSE, MAE, Mean Bias Error (pred - obs), and Pearson r."""
    n = len(pairs)
    if n == 0:
        return VerificationMetrics(
            sample_count=0,
            rmse=None,
            mae=None,
            mbe=None,
            correlation=None,
        )

    errors = [pred - obs for pred, obs in pairs]
    rmse = math.sqrt(sum(err * err for err in errors) / n)
    mae = sum(abs(err) for err in errors) / n
    mbe = sum(errors) / n

    correlation: float | None = None
    if n >= 2:
        mean_pred = sum(pred for pred, _ in pairs) / n
        mean_obs = sum(obs for _, obs in pairs) / n
        dp = [pred - mean_pred for pred, _ in pairs]
        do = [obs - mean_obs for _, obs in pairs]
        ss_pred = sum(x * x for x in dp)
        ss_obs = sum(y * y for y in do)
        if ss_pred > 0.0 and ss_obs > 0.0:
            numerator = sum(x * y for x, y in zip(dp, do))
            raw_r = numerator / math.sqrt(ss_pred * ss_obs)
            correlation = max(-1.0, min(1.0, raw_r))

    return VerificationMetrics(
        sample_count=n,
        rmse=rmse,
        mae=mae,
        mbe=mbe,
        correlation=correlation,
    )
