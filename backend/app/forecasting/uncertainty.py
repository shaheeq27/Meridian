from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
import math
from pathlib import Path
from typing import Final, Literal

import joblib
import numpy as np

from app.core.config import VariableSpec
from app.forecasting.adaptive_weighting import DEFAULT_ARTIFACTS_DIR, _load_joblib_cached
from app.forecasting.ml_dataset import LEAD_BUCKETS, lead_time_to_bucket
from app.models.verification import (
    MethodUncertaintyCalibration,
    UncertaintyCalibrationResponse,
    UncertaintySliceMetrics,
    UncertaintyVariantComparison,
)
from app.models.weather import UncertaintyInterval

CalibrationVariant = Literal["conformal_residual_quantiles", "conformal_spread_scaled"]
CALIBRATED_METHODS: Final[tuple[str, ...]] = (
    "consensus_mad_baseline",
    "adaptive_simplex_ml",
    "hist_gbr_ml",
)
CALIBRATION_VARIANTS: Final[tuple[CalibrationVariant, ...]] = (
    "conformal_residual_quantiles",
    "conformal_spread_scaled",
)
_DEFAULT_MIN_GROUP_SAMPLES: Final[int] = 60


@dataclass(frozen=True, slots=True)
class CalibrationSample:
    """Out-of-sample residual and raw spread record for conformal calibration."""

    method: str
    variable_id: str
    valid_date: date
    lead_time_days: int
    predicted: float
    observed: float
    raw_lower: float | None
    raw_upper: float | None
    raw_spread: float | None


@dataclass(frozen=True, slots=True)
class QuantileOffsets:
    """Empirical finite-sample conformal residual or normalized-score offsets."""

    variant: CalibrationVariant
    q_lo_80: float
    q_hi_80: float
    q_lo_95: float
    q_hi_95: float
    spread_floor: float
    sample_count: int


def compute_conformal_quantiles(scores: Sequence[float], alpha: float) -> tuple[float, float]:
    """Return finite-sample split-conformal `(lo, hi)` order statistics for coverage `1 - alpha`."""
    if not scores:
        raise ValueError("Cannot compute conformal quantiles from empty scores.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1.")

    ordered = sorted(float(s) for s in scores)
    n = len(ordered)
    lo_idx = max(0, math.floor((n + 1) * (alpha / 2.0)) - 1)
    hi_idx = min(n - 1, math.ceil((n + 1) * (1.0 - alpha / 2.0)) - 1)
    return ordered[lo_idx], ordered[hi_idx]


def compute_pinball_loss_80(
    observations: Sequence[float],
    p10_values: Sequence[float],
    p90_values: Sequence[float],
) -> float | None:
    """Compute mean symmetric 80% quantile pinball loss across `(obs, p10, p90)` triples."""
    n = len(observations)
    if n == 0:
        return None
    total = 0.0
    for y, q10, q90 in zip(observations, p10_values, p90_values):
        err10 = y - q10
        loss10 = err10 * (0.10 - (1.0 if y < q10 else 0.0))
        err90 = y - q90
        loss90 = err90 * (0.90 - (1.0 if y < q90 else 0.0))
        total += 0.5 * (loss10 + loss90)
    return total / n


def _fit_quantile_offsets(
    samples: Sequence[CalibrationSample],
    variant: CalibrationVariant,
) -> QuantileOffsets:
    if variant == "conformal_spread_scaled":
        positive_spreads = [
            float(s.raw_spread)
            for s in samples
            if s.raw_spread is not None and s.raw_spread > 0.0
        ]
        spread_floor = (
            max(float(np.percentile(positive_spreads, 20)), 0.25)
            if positive_spreads
            else 0.5
        )
        scores = [
            (s.observed - s.predicted)
            / max(float(s.raw_spread) if s.raw_spread is not None else 0.0, spread_floor)
            for s in samples
        ]
    else:
        spread_floor = 1.0
        scores = [s.observed - s.predicted for s in samples]

    q_lo_80, q_hi_80 = compute_conformal_quantiles(scores, 0.20)
    q_lo_95, q_hi_95 = compute_conformal_quantiles(scores, 0.05)
    return QuantileOffsets(
        variant=variant,
        q_lo_80=q_lo_80,
        q_hi_80=q_hi_80,
        q_lo_95=q_lo_95,
        q_hi_95=q_hi_95,
        spread_floor=spread_floor,
        sample_count=len(samples),
    )


@dataclass
class ConformalUncertaintyCalibrator:
    """Split-conformal prediction interval calibrator grouped by `(method, variable, lead_bucket)`."""

    min_group_samples: int = _DEFAULT_MIN_GROUP_SAMPLES
    selected_variants: dict[tuple[str, str], CalibrationVariant] = field(default_factory=dict)
    global_quantiles: dict[tuple[str, str], QuantileOffsets] = field(default_factory=dict)
    group_quantiles: dict[tuple[str, str, str], QuantileOffsets] = field(default_factory=dict)

    def fit(
        self,
        samples: Sequence[CalibrationSample],
        *,
        default_variant: CalibrationVariant = "conformal_residual_quantiles",
        variant_overrides: dict[tuple[str, str], CalibrationVariant] | None = None,
    ) -> "ConformalUncertaintyCalibrator":
        """Fit finite-sample conformal residual or spread-scaled quantiles from residuals."""
        self.selected_variants = {}
        self.global_quantiles = {}
        self.group_quantiles = {}

        overrides = variant_overrides or {}
        by_method_var: dict[tuple[str, str], list[CalibrationSample]] = defaultdict(list)
        by_bucket: dict[tuple[str, str, str], list[CalibrationSample]] = defaultdict(list)

        for sample in samples:
            mv_key = (sample.method, sample.variable_id)
            bucket = lead_time_to_bucket(sample.lead_time_days)
            by_method_var[mv_key].append(sample)
            by_bucket[(sample.method, sample.variable_id, bucket)].append(sample)

        for mv_key, mv_samples in by_method_var.items():
            variant = overrides.get(mv_key, default_variant)
            self.selected_variants[mv_key] = variant
            self.global_quantiles[mv_key] = _fit_quantile_offsets(mv_samples, variant)

            for bucket in LEAD_BUCKETS:
                bucket_key = (mv_key[0], mv_key[1], bucket)
                bucket_samples = by_bucket.get(bucket_key, [])
                if len(bucket_samples) >= self.min_group_samples:
                    self.group_quantiles[bucket_key] = _fit_quantile_offsets(bucket_samples, variant)

        return self

    def resolve_offsets(
        self,
        *,
        method: str,
        variable_id: str,
        lead_time_days: int,
    ) -> QuantileOffsets | None:
        """Look up lead-bucket conformal offsets with global fallback per `(method, variable)`."""
        bucket = lead_time_to_bucket(lead_time_days)
        bucket_offsets = self.group_quantiles.get((method, variable_id, bucket))
        if bucket_offsets is not None:
            return bucket_offsets
        return self.global_quantiles.get((method, variable_id))

    def predict_interval(
        self,
        *,
        method: str,
        variable_id: str,
        lead_time_days: int,
        predicted: float | None,
        spread: float | None,
    ) -> UncertaintyInterval | None:
        """Compute calibrated 80% and 95% intervals with non-negative physical bounds."""
        if predicted is None:
            return None

        offsets = self.resolve_offsets(
            method=method,
            variable_id=variable_id,
            lead_time_days=lead_time_days,
        )
        if offsets is None:
            return None

        scale = (
            max(float(spread) if spread is not None else 0.0, offsets.spread_floor)
            if offsets.variant == "conformal_spread_scaled"
            else 1.0
        )

        p025 = float(predicted) + offsets.q_lo_95 * scale
        p10 = float(predicted) + offsets.q_lo_80 * scale
        p90 = float(predicted) + offsets.q_hi_80 * scale
        p975 = float(predicted) + offsets.q_hi_95 * scale

        if variable_id in ("rain", "wind"):
            p025 = max(0.0, p025)
            p10 = max(0.0, p10)
            p90 = max(0.0, p90)
            p975 = max(0.0, p975)

        # Enforce strict quantile ordering against numerical edge cases.
        p10 = max(p10, p025)
        p90 = max(p90, p10)
        p975 = max(p975, p90)

        return UncertaintyInterval(
            method=offsets.variant,
            p10=p10,
            p90=p90,
            p025=p025,
            p975=p975,
            width_80=p90 - p10,
            width_95=p975 - p025,
        )


def evaluate_calibration_slice(
    lead_bucket: str,
    pairs: Sequence[tuple[CalibrationSample, UncertaintyInterval]],
) -> UncertaintySliceMetrics:
    """Evaluate empirical raw-spread vs conformal 80%/95% coverage and sharpness."""
    n = len(pairs)
    if n == 0:
        return UncertaintySliceMetrics(
            lead_bucket=lead_bucket,
            sample_count=0,
            raw_spread_coverage=None,
            coverage_80=None,
            mean_width_80=None,
            coverage_95=None,
            mean_width_95=None,
            pinball_loss_80=None,
        )

    raw_eligible = [
        (sample.observed, sample.raw_lower, sample.raw_upper)
        for sample, _ in pairs
        if sample.raw_lower is not None and sample.raw_upper is not None
    ]
    raw_cov = (
        sum(1 for y, lo, hi in raw_eligible if lo <= y <= hi) / len(raw_eligible)
        if raw_eligible
        else None
    )

    cov80 = sum(1 for sample, iv in pairs if iv.p10 <= sample.observed <= iv.p90) / n
    cov95 = sum(1 for sample, iv in pairs if iv.p025 <= sample.observed <= iv.p975) / n
    width80 = sum(iv.width_80 for _, iv in pairs) / n
    width95 = sum(iv.width_95 for _, iv in pairs) / n
    pinball80 = compute_pinball_loss_80(
        [sample.observed for sample, _ in pairs],
        [iv.p10 for _, iv in pairs],
        [iv.p90 for _, iv in pairs],
    )
    return UncertaintySliceMetrics(
        lead_bucket=lead_bucket,
        sample_count=n,
        raw_spread_coverage=raw_cov,
        coverage_80=cov80,
        mean_width_80=width80,
        coverage_95=cov95,
        mean_width_95=width95,
        pinball_loss_80=pinball80,
    )


def choose_best_variant(
    metrics_by_variant: dict[CalibrationVariant, UncertaintySliceMetrics],
) -> CalibrationVariant:
    """Prefer well-calibrated conformal variants (`0.78<=cov80<=0.88`, `cov95>=0.93`) with lowest pinball."""

    def sort_key(variant: CalibrationVariant) -> tuple[int, float, float, float]:
        m = metrics_by_variant[variant]
        cov80 = m.coverage_80 if m.coverage_80 is not None else 0.0
        cov95 = m.coverage_95 if m.coverage_95 is not None else 0.0
        pinball = m.pinball_loss_80 if m.pinball_loss_80 is not None else float("inf")
        width80 = m.mean_width_80 if m.mean_width_80 is not None else float("inf")
        in_band = 0 if (0.78 <= cov80 <= 0.88 and cov95 >= 0.93) else 1
        cov_err = abs(cov80 - 0.80) + abs(cov95 - 0.95)
        if in_band == 0:
            return (0, pinball, width80, cov_err)
        return (1, cov_err, pinball, width80)

    return min(metrics_by_variant.keys(), key=sort_key)


def evaluate_uncertainty_walk_forward(
    var_spec: VariableSpec,
    method_name: str,
    oos_samples: Sequence[CalibrationSample],
    folds: Sequence[tuple[date, date, date]],
    *,
    min_group_samples: int = _DEFAULT_MIN_GROUP_SAMPLES,
    purge_days: int = 7,
) -> tuple[MethodUncertaintyCalibration, CalibrationVariant]:
    """Calibrate and evaluate uncertainty strictly out-of-sample across `(cutoff, test_start, test_end)` folds."""
    del var_spec
    variant_eval_pairs: dict[CalibrationVariant, list[tuple[CalibrationSample, UncertaintyInterval]]] = {}
    variant_overall: dict[CalibrationVariant, UncertaintySliceMetrics] = {}

    for variant in CALIBRATION_VARIANTS:
        evaluated: list[tuple[CalibrationSample, UncertaintyInterval]] = []
        for cutoff_date, test_start, test_end in folds:
            cal_cutoff = cutoff_date - timedelta(days=purge_days)
            cal_rows = [s for s in oos_samples if s.valid_date <= cal_cutoff]
            eval_rows = [s for s in oos_samples if test_start <= s.valid_date <= test_end]
            if not cal_rows or not eval_rows:
                continue

            calibrator = ConformalUncertaintyCalibrator(min_group_samples=min_group_samples).fit(
                cal_rows,
                default_variant=variant,
            )
            for sample in eval_rows:
                iv = calibrator.predict_interval(
                    method=method_name,
                    variable_id=sample.variable_id,
                    lead_time_days=sample.lead_time_days,
                    predicted=sample.predicted,
                    spread=sample.raw_spread,
                )
                if iv is not None:
                    evaluated.append((sample, iv))

        variant_eval_pairs[variant] = evaluated
        variant_overall[variant] = evaluate_calibration_slice("all", evaluated)

    best_variant = choose_best_variant(variant_overall)
    best_pairs = variant_eval_pairs[best_variant]

    by_bucket: dict[str, list[tuple[CalibrationSample, UncertaintyInterval]]] = defaultdict(list)
    for sample, iv in best_pairs:
        by_bucket[lead_time_to_bucket(sample.lead_time_days)].append((sample, iv))

    return (
        MethodUncertaintyCalibration(
            method=method_name,  # type: ignore[arg-type]
            selected_variant=best_variant,
            overall=variant_overall[best_variant],
            by_lead_bucket=[
                evaluate_calibration_slice(bucket, by_bucket.get(bucket, []))
                for bucket in LEAD_BUCKETS
            ],
            variant_comparison=[
                UncertaintyVariantComparison(variant=variant, overall=variant_overall[variant])
                for variant in CALIBRATION_VARIANTS
            ],
        ),
        best_variant,
    )


def save_uncertainty_calibrator(
    *,
    artifacts_dir: Path,
    calibrator: ConformalUncertaintyCalibrator,
) -> None:
    """Persist fitted conformal uncertainty calibrator under `artifacts_dir`."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrator, artifacts_dir / "uncertainty_calibrator.joblib", compress=3)


def load_uncertainty_calibrator(
    *,
    artifacts_dir: Path | None = None,
) -> ConformalUncertaintyCalibrator | None:
    """Load saved conformal uncertainty calibrator, returning `None` if not present."""
    target_dir = artifacts_dir or DEFAULT_ARTIFACTS_DIR
    path = target_dir / "uncertainty_calibrator.joblib"
    if not path.exists():
        return None
    return _load_joblib_cached(str(path.resolve()), path.stat().st_mtime_ns)


def load_uncertainty_report(
    *,
    artifacts_dir: Path | None = None,
) -> UncertaintyCalibrationResponse:
    """Load saved M12 out-of-sample uncertainty calibration report JSON."""
    target_dir = artifacts_dir or DEFAULT_ARTIFACTS_DIR
    report_path = target_dir / "uncertainty_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"M12 uncertainty report '{report_path}' not found.")
    return UncertaintyCalibrationResponse.model_validate_json(
        report_path.read_text(encoding="utf-8")
    )
