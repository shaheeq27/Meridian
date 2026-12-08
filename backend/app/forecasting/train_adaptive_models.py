import argparse
import asyncio
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import sys
from typing import Literal

from app.core.config import WEATHER_VARIABLES, VariableSpec, get_settings
from app.data.database import get_default_engine, get_default_session_factory
from app.forecasting.adaptive_weighting import (
    DEFAULT_ARTIFACTS_DIR,
    AdaptiveSimplexWeighter,
    GradientBoostedPostProcessor,
    save_adaptive_bundle,
)
from app.forecasting.metrics import IMD_SEASON_ORDER, compute_verification_metrics
from app.forecasting.ml_dataset import (
    MODEL_IDS,
    AlignedForecastRow,
    build_feature_batch,
    load_aligned_dataset,
)
from app.forecasting.uncertainty import (
    CALIBRATED_METHODS,
    CalibrationSample,
    CalibrationVariant,
    ConformalUncertaintyCalibrator,
    evaluate_uncertainty_walk_forward,
    load_uncertainty_report,
    save_uncertainty_calibrator,
)
from app.models.verification import (
    MLBenchmarkResponse,
    MLFoldSummary,
    MLMethodMetricsRow,
    MLStratifiedMetrics,
    MethodUncertaintyCalibration,
    SimplexWeightEntry,
    UncertaintyCalibrationResponse,
    VariableMLBenchmark,
    VariableUncertaintyCalibration,
)
from app.models.weather import VariableMetadata

MLMethodName = Literal[
    "equal_weight_ensemble",
    "consensus_mad_baseline",
    "adaptive_simplex_ml",
    "hist_gbr_ml",
]
_METHOD_ORDER: tuple[MLMethodName, ...] = (
    "equal_weight_ensemble",
    "consensus_mad_baseline",
    "adaptive_simplex_ml",
    "hist_gbr_ml",
)


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    """Single chronological train/test block separated by a leakage purge gap."""

    fold: int
    cutoff_date: date
    train_start_date: date
    train_end_date: date
    test_start_date: date
    test_end_date: date


@dataclass(frozen=True, slots=True)
class _EvaluatedSample:
    row: AlignedForecastRow
    obs: float
    preds: dict[MLMethodName, float]


def generate_walk_forward_folds(
    min_valid_date: date,
    max_valid_date: date,
    *,
    min_train_days: int = 90,
    purge_days: int = 7,
    test_window_days: int = 30,
) -> list[WalkForwardFold]:
    """Build expanding chronological folds with `max(train) <= cutoff - purge_days` and `test > cutoff`."""
    if min_train_days < 1:
        raise ValueError("min_train_days must be >= 1.")
    if purge_days < 0:
        raise ValueError("purge_days must be >= 0.")
    if test_window_days < 1:
        raise ValueError("test_window_days must be >= 1.")

    folds: list[WalkForwardFold] = []
    first_train_end = min_valid_date + timedelta(days=min_train_days - 1)
    cutoff = first_train_end + timedelta(days=purge_days)
    fold_idx = 1

    while cutoff < max_valid_date:
        train_end = cutoff - timedelta(days=purge_days)
        test_start = cutoff + timedelta(days=1)
        test_end = min(cutoff + timedelta(days=test_window_days), max_valid_date)
        folds.append(
            WalkForwardFold(
                fold=fold_idx,
                cutoff_date=cutoff,
                train_start_date=min_valid_date,
                train_end_date=train_end,
                test_start_date=test_start,
                test_end_date=test_end,
            )
        )
        fold_idx += 1
        cutoff = test_end

    return folds


def _build_method_rows(samples: list[_EvaluatedSample]) -> list[MLMethodMetricsRow]:
    rows: list[MLMethodMetricsRow] = []
    for method in _METHOD_ORDER:
        pairs = [(sample.preds[method], sample.obs) for sample in samples]
        m = compute_verification_metrics(pairs)
        rows.append(
            MLMethodMetricsRow(
                method=method,
                sample_count=m.sample_count,
                rmse=m.rmse,
                mae=m.mae,
                mbe=m.mbe,
                correlation=m.correlation,
            )
        )
    return rows


def evaluate_and_train_variable(
    var_spec: VariableSpec,
    rows: list[AlignedForecastRow],
    folds: list[WalkForwardFold],
) -> tuple[
    VariableMLBenchmark,
    AdaptiveSimplexWeighter,
    GradientBoostedPostProcessor,
    list[CalibrationSample],
]:
    """Run leak-free walk-forward evaluation and train full-period deployable ML learners."""
    if not rows:
        raise ValueError(f"No aligned training rows available for variable '{var_spec.id}'.")

    pooled_samples: list[_EvaluatedSample] = []
    fold_summaries: list[MLFoldSummary] = []

    for fold in folds:
        train_rows = [
            r
            for r in rows
            if fold.train_start_date <= r.valid_date <= fold.train_end_date
        ]
        test_rows = [
            r
            for r in rows
            if fold.test_start_date <= r.valid_date <= fold.test_end_date
        ]
        if not train_rows or not test_rows:
            continue

        # Enforce zero temporal leakage explicitly on every fold.
        max_train_d = max(r.valid_date for r in train_rows)
        min_test_d = min(r.valid_date for r in test_rows)
        if max_train_d > fold.cutoff_date - timedelta(days=7):
            raise AssertionError("Leakage check failed: train_valid_date exceeded cutoff - 7 days.")
        if min_test_d <= fold.cutoff_date:
            raise AssertionError("Leakage check failed: test_valid_date <= cutoff.")

        train_batch = build_feature_batch(var_spec.id, train_rows)
        test_batch = build_feature_batch(var_spec.id, test_rows)

        simplex = AdaptiveSimplexWeighter(variable_id=var_spec.id).fit(train_batch)
        gbr = GradientBoostedPostProcessor(variable_id=var_spec.id).fit(train_batch)

        simplex_preds = simplex.predict_batch(test_batch)
        gbr_preds = gbr.predict_batch(test_batch)

        fold_samples: list[_EvaluatedSample] = []
        for idx, row in enumerate(test_rows):
            obs = row.observed_value
            eq_pred = row.equal_weight_ensemble
            mad_pred = row.consensus_mad_baseline
            simp_pred = simplex_preds[idx]
            gbr_pred = gbr_preds[idx]
            if (
                obs is None
                or eq_pred is None
                or mad_pred is None
                or simp_pred is None
                or gbr_pred is None
            ):
                continue
            eval_sample = _EvaluatedSample(
                row=row,
                obs=float(obs),
                preds={
                    "equal_weight_ensemble": float(eq_pred),
                    "consensus_mad_baseline": float(mad_pred),
                    "adaptive_simplex_ml": float(simp_pred),
                    "hist_gbr_ml": float(gbr_pred),
                },
            )
            fold_samples.append(eval_sample)
            pooled_samples.append(eval_sample)

        if fold_samples:
            fold_summaries.append(
                MLFoldSummary(
                    fold=fold.fold,
                    cutoff_date=fold.cutoff_date,
                    train_start_date=min(r.valid_date for r in train_rows),
                    train_end_date=max_train_d,
                    test_start_date=min_test_d,
                    test_end_date=max(r.valid_date for r in test_rows),
                    train_samples=len(train_rows),
                    test_samples=len(fold_samples),
                    methods=_build_method_rows(fold_samples),
                )
            )

    by_season_map: dict[str, list[_EvaluatedSample]] = defaultdict(list)
    by_lead_map: dict[int, list[_EvaluatedSample]] = defaultdict(list)
    calibration_samples: list[CalibrationSample] = []
    for sample in pooled_samples:
        by_season_map[sample.row.season].append(sample)
        by_lead_map[sample.row.lead_time_days].append(sample)
        avail = [float(v) for v in sample.row.model_values.values() if v is not None]
        raw_lo = min(avail) if avail else None
        raw_hi = max(avail) if avail else None
        raw_spread = (raw_hi - raw_lo) if (raw_lo is not None and raw_hi is not None) else None
        for method_name in CALIBRATED_METHODS:
            calibration_samples.append(
                CalibrationSample(
                    method=method_name,
                    variable_id=var_spec.id,
                    valid_date=sample.row.valid_date,
                    lead_time_days=sample.row.lead_time_days,
                    predicted=sample.preds[method_name],  # type: ignore[index]
                    observed=sample.obs,
                    raw_lower=raw_lo,
                    raw_upper=raw_hi,
                    raw_spread=raw_spread,
                )
            )

    by_season = [
        MLStratifiedMetrics(
            key=season,
            sample_count=len(by_season_map[season]),
            methods=_build_method_rows(by_season_map[season]),
        )
        for season in IMD_SEASON_ORDER
        if season in by_season_map
    ]
    by_lead_time = [
        MLStratifiedMetrics(
            key=str(lead_day),
            sample_count=len(by_lead_map[lead_day]),
            methods=_build_method_rows(by_lead_map[lead_day]),
        )
        for lead_day in sorted(by_lead_map.keys())
    ]

    full_batch = build_feature_batch(var_spec.id, rows)
    final_simplex = AdaptiveSimplexWeighter(variable_id=var_spec.id).fit(full_batch)
    final_gbr = GradientBoostedPostProcessor(variable_id=var_spec.id).fit(full_batch)

    benchmark = VariableMLBenchmark(
        variable=VariableMetadata(
            id=var_spec.id,
            api_key=var_spec.api_key,
            label=var_spec.label,
            unit=var_spec.unit,
        ),
        full_train_samples=len(rows),
        out_of_sample_samples=len(pooled_samples),
        overall=_build_method_rows(pooled_samples),
        by_season=by_season,
        by_lead_time=by_lead_time,
        folds=fold_summaries,
        learned_simplex_weights=[
            SimplexWeightEntry(**entry) for entry in final_simplex.weights_table()
        ],
    )
    return benchmark, final_simplex, final_gbr, calibration_samples


def train_and_save_artifacts(
    rows_by_var: dict[str, list[AlignedForecastRow]],
    *,
    artifacts_dir: Path | None = None,
    min_train_days: int = 90,
    purge_days: int = 7,
    test_window_days: int = 30,
    provider: str | None = None,
    observation_source: str | None = None,
) -> tuple[MLBenchmarkResponse, dict[str, AdaptiveSimplexWeighter], dict[str, GradientBoostedPostProcessor]]:
    """Run full walk-forward validation, fit final models, and write artifacts to disk."""
    settings = get_settings()
    resolved_provider = provider or settings.previous_runs_provider_name
    resolved_obs_source = observation_source or settings.default_observation_source
    target_dir = artifacts_dir or DEFAULT_ARTIFACTS_DIR

    all_dates = [
        row.valid_date
        for var_rows in rows_by_var.values()
        for row in var_rows
    ]
    if not all_dates:
        raise ValueError("No aligned historical forecast/observation rows found for training.")

    min_valid_date = min(all_dates)
    max_valid_date = max(all_dates)
    folds = generate_walk_forward_folds(
        min_valid_date,
        max_valid_date,
        min_train_days=min_train_days,
        purge_days=purge_days,
        test_window_days=test_window_days,
    )
    if not folds:
        raise ValueError(
            f"Date range {min_valid_date}..{max_valid_date} is too short for "
            f"min_train_days={min_train_days} and purge_days={purge_days}."
        )

    var_benchmarks: dict[str, VariableMLBenchmark] = {}
    simplex_models: dict[str, AdaptiveSimplexWeighter] = {}
    gbr_models: dict[str, GradientBoostedPostProcessor] = {}
    all_cal_samples: list[CalibrationSample] = []
    cal_by_var_method: dict[tuple[str, str], list[CalibrationSample]] = defaultdict(list)

    for var_spec in WEATHER_VARIABLES:
        var_rows = rows_by_var.get(var_spec.id, [])
        benchmark, simplex, gbr, var_cal_samples = evaluate_and_train_variable(
            var_spec, var_rows, folds
        )
        var_benchmarks[var_spec.id] = benchmark
        simplex_models[var_spec.id] = simplex
        gbr_models[var_spec.id] = gbr
        all_cal_samples.extend(var_cal_samples)
        for cal_sample in var_cal_samples:
            cal_by_var_method[(var_spec.id, cal_sample.method)].append(cal_sample)

    fold_windows = [(f.cutoff_date, f.test_start_date, f.test_end_date) for f in folds]
    variant_overrides: dict[tuple[str, str], CalibrationVariant] = {}
    uncertainty_variables: dict[str, VariableUncertaintyCalibration] = {}

    for var_spec in WEATHER_VARIABLES:
        method_cal_reports: dict[str, MethodUncertaintyCalibration] = {}
        for method_name in CALIBRATED_METHODS:
            oos_rows = cal_by_var_method.get((var_spec.id, method_name), [])
            method_report, best_variant = evaluate_uncertainty_walk_forward(
                var_spec=var_spec,
                method_name=method_name,
                oos_samples=oos_rows,
                folds=fold_windows,
                purge_days=purge_days,
            )
            method_cal_reports[method_name] = method_report
            variant_overrides[(method_name, var_spec.id)] = best_variant

        uncertainty_variables[var_spec.id] = VariableUncertaintyCalibration(
            variable=VariableMetadata(
                id=var_spec.id,
                api_key=var_spec.api_key,
                label=var_spec.label,
                unit=var_spec.unit,
            ),
            methods=method_cal_reports,
        )

    final_calibrator = ConformalUncertaintyCalibrator().fit(
        all_cal_samples,
        variant_overrides=variant_overrides,
    )

    eval_dates = [
        fold.test_start_date
        for var_bench in var_benchmarks.values()
        for fold in var_bench.folds
    ] + [
        fold.test_end_date
        for var_bench in var_benchmarks.values()
        for fold in var_bench.folds
    ]

    cal_eval_dates = [f.test_start_date for f in folds[1:]] + [f.test_end_date for f in folds[1:]]
    cal_eval_min = min(cal_eval_dates) if cal_eval_dates else min(eval_dates)
    cal_eval_max = max(cal_eval_dates) if cal_eval_dates else max(eval_dates)

    now_utc = datetime.now(timezone.utc)
    report = MLBenchmarkResponse(
        model_version="adaptive_v1",
        trained_at_utc=now_utc,
        forecast_provider=resolved_provider,
        observation_source=resolved_obs_source,
        dataset_date_min=min_valid_date,
        dataset_date_max=max_valid_date,
        evaluation_date_min=min(eval_dates),
        evaluation_date_max=max(eval_dates),
        min_train_days=min_train_days,
        purge_gap_days=purge_days,
        test_window_days=test_window_days,
        fold_count=len(folds),
        variables=var_benchmarks,
    )
    uncertainty_report = UncertaintyCalibrationResponse(
        model_version="adaptive_v1",
        calibrated_at_utc=now_utc,
        forecast_provider=resolved_provider,
        observation_source=resolved_obs_source,
        evaluation_date_min=cal_eval_min,
        evaluation_date_max=cal_eval_max,
        purge_gap_days=purge_days,
        variables=uncertainty_variables,
    )

    save_adaptive_bundle(
        artifacts_dir=target_dir,
        simplex_models=simplex_models,
        gbr_models=gbr_models,
    )
    save_uncertainty_calibrator(artifacts_dir=target_dir, calibrator=final_calibrator)
    (target_dir / "metrics_report.json").write_text(
        report.model_dump_json(indent=2),
        encoding="utf-8",
    )
    (target_dir / "uncertainty_report.json").write_text(
        uncertainty_report.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return report, simplex_models, gbr_models


def load_benchmark_report(*, artifacts_dir: Path | None = None) -> MLBenchmarkResponse:
    """Load saved walk-forward benchmark report JSON from disk."""
    target_dir = artifacts_dir or DEFAULT_ARTIFACTS_DIR
    report_path = target_dir / "metrics_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"M11 benchmark report '{report_path}' not found.")
    return MLBenchmarkResponse.model_validate_json(report_path.read_text(encoding="utf-8"))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train adaptive ML weather post-processors with leak-free walk-forward CV."
    )
    parser.add_argument("--min-train-days", type=int, default=90)
    parser.add_argument("--purge-days", type=int, default=7)
    parser.add_argument("--test-window-days", type=int, default=30)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    return parser.parse_args()


async def _main() -> int:
    args = _parse_args()
    settings = get_settings()
    try:
        session_factory = get_default_session_factory()
        async with session_factory() as session:
            rows_by_var = await load_aligned_dataset(
                session,
                provider=settings.previous_runs_provider_name,
                observation_source=settings.default_observation_source,
            )
    finally:
        await get_default_engine().dispose()

    report, _simplex, _gbr = train_and_save_artifacts(
        rows_by_var,
        artifacts_dir=args.artifacts_dir,
        min_train_days=args.min_train_days,
        purge_days=args.purge_days,
        test_window_days=args.test_window_days,
        provider=settings.previous_runs_provider_name,
        observation_source=settings.default_observation_source,
    )

    print(
        f"M11 Training Complete ({report.model_version}) | "
        f"Dataset: {report.dataset_date_min}..{report.dataset_date_max} | "
        f"OOS Window: {report.evaluation_date_min}..{report.evaluation_date_max} ({report.fold_count} folds)"
    )
    for var_id, bench in report.variables.items():
        print(f"\n=== Variable: {var_id} ({bench.variable.unit}) | OOS n={bench.out_of_sample_samples} ===")
        print(f"{'METHOD':<26} {'RMSE':<10} {'MAE':<10} {'MBE':<10} {'CORR':<8}")
        for m in bench.overall:
            rmse_s = f"{m.rmse:.4f}" if m.rmse is not None else "-"
            mae_s = f"{m.mae:.4f}" if m.mae is not None else "-"
            mbe_s = f"{m.mbe:+.4f}" if m.mbe is not None else "-"
            corr_s = f"{m.correlation:.4f}" if m.correlation is not None else "-"
            print(f"{m.method:<26} {rmse_s:<10} {mae_s:<10} {mbe_s:<10} {corr_s:<8}")

        print("By Season (RMSE):")
        for stratum in bench.by_season:
            by_m = {row.method: row.rmse for row in stratum.methods}
            print(
                f"  {stratum.key:<13} (n={stratum.sample_count:>4}): "
                f"eq={by_m['equal_weight_ensemble']:.4f} | "
                f"mad={by_m['consensus_mad_baseline']:.4f} | "
                f"simplex={by_m['adaptive_simplex_ml']:.4f} | "
                f"hgbr={by_m['hist_gbr_ml']:.4f}"
            )

        global_entry = bench.learned_simplex_weights[0]
        top_models = ", ".join(
            f"{m}={global_entry.weights[m]:.3f}"
            for m in sorted(MODEL_IDS, key=lambda mid: global_entry.weights[mid], reverse=True)
        )
        print(f"Learned Global Simplex Weights (bias={global_entry.bias:+.3f}): {top_models}")

    uncertainty_report = load_uncertainty_report(artifacts_dir=args.artifacts_dir)
    print(
        f"\nM12 Uncertainty Calibration ({uncertainty_report.evaluation_date_min}..{uncertainty_report.evaluation_date_max})"
    )
    print(
        f"{'VAR':<6} {'METHOD':<24} {'VARIANT':<28} {'RAW_COV':<9} "
        f"{'COV80':<8} {'W80':<8} {'COV95':<8} {'W95':<8} {'PINBALL80'}"
    )
    for var_id, var_cal in uncertainty_report.variables.items():
        for method_name, m_cal in var_cal.methods.items():
            ov = m_cal.overall
            raw_s = f"{ov.raw_spread_coverage:.3f}" if ov.raw_spread_coverage is not None else "-"
            c80_s = f"{ov.coverage_80:.3f}" if ov.coverage_80 is not None else "-"
            w80_s = f"{ov.mean_width_80:.3f}" if ov.mean_width_80 is not None else "-"
            c95_s = f"{ov.coverage_95:.3f}" if ov.coverage_95 is not None else "-"
            w95_s = f"{ov.mean_width_95:.3f}" if ov.mean_width_95 is not None else "-"
            p80_s = f"{ov.pinball_loss_80:.3f}" if ov.pinball_loss_80 is not None else "-"
            print(
                f"{var_id:<6} {method_name:<24} {m_cal.selected_variant:<28} {raw_s:<9} "
                f"{c80_s:<8} {w80_s:<8} {c95_s:<8} {w95_s:<8} {p80_s}"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
