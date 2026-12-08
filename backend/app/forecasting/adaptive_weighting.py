from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor

from app.forecasting.ml_dataset import (
    LEAD_BUCKETS,
    MODEL_IDS,
    VariableFeatureBatch,
    lead_time_to_bucket,
)
from app.models.weather import DailyBlendedPoint

AdaptiveMethod = Literal["adaptive_simplex_ml", "hist_gbr_ml"]

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "adaptive_v1"
_MIN_GROUP_SAMPLES = 60


def _clamp_prediction(variable_id: str, value: float) -> float:
    if variable_id == "rain":
        return max(0.0, float(value))
    return float(value)


def _uniform_weights() -> dict[str, float]:
    uniform = 1.0 / len(MODEL_IDS)
    return {model_id: uniform for model_id in MODEL_IDS}


@dataclass(frozen=True, slots=True)
class SimplexGroupParams:
    """Learned non-negative simplex weights and optional additive bias for one slice."""

    weights: dict[str, float]
    bias: float
    sample_count: int


@dataclass
class AdaptiveSimplexWeighter:
    """Interpretable convex-combination weighter grouped by `(macro_region, lead_bucket)`."""

    variable_id: str
    l2_alpha: float = 0.02
    bias_alpha: float = 0.01
    fit_intercept: bool = True
    min_group_samples: int = _MIN_GROUP_SAMPLES
    method: str = "adaptive_simplex_ml"
    global_params: SimplexGroupParams = field(
        default_factory=lambda: SimplexGroupParams(
            weights=_uniform_weights(), bias=0.0, sample_count=0
        )
    )
    group_params: dict[tuple[str, str], SimplexGroupParams] = field(default_factory=dict)

    @staticmethod
    def _fit_slice(
        X_models_raw: np.ndarray,
        y: np.ndarray,
        *,
        l2_alpha: float,
        bias_alpha: float,
        fit_intercept: bool,
    ) -> SimplexGroupParams:
        n = int(X_models_raw.shape[0])
        m = len(MODEL_IDS)
        if n == 0:
            return SimplexGroupParams(weights=_uniform_weights(), bias=0.0, sample_count=0)

        valid_mask = ~np.isnan(X_models_raw)
        has_any = np.any(valid_mask, axis=1) & ~np.isnan(y)
        if not np.any(has_any):
            return SimplexGroupParams(weights=_uniform_weights(), bias=0.0, sample_count=0)

        X_sub = X_models_raw[has_any]
        y_sub = y[has_any]
        mask = ~np.isnan(X_sub)
        X_zero = np.where(mask, X_sub, 0.0)
        counts = np.maximum(np.sum(mask, axis=1), 1)
        row_means = np.sum(X_zero, axis=1) / counts

        reg_scale = max(float(np.var(y_sub)), 1.0)
        u = np.full((m,), 1.0 / m, dtype=np.float64)

        def objective(theta: np.ndarray) -> float:
            w = theta[:m]
            b = float(theta[m]) if fit_intercept else 0.0
            denom = mask @ w
            safe_denom = np.where(denom > 1e-12, denom, 1.0)
            base_pred = np.where(denom > 1e-12, (X_zero @ w) / safe_denom, row_means)
            residual = (base_pred + b) - y_sub
            mse = float(np.mean(residual * residual))
            reg_w = l2_alpha * reg_scale * float(np.sum((w - u) ** 2))
            reg_b = bias_alpha * reg_scale * (b * b) if fit_intercept else 0.0
            return mse + reg_w + reg_b

        if fit_intercept:
            x0 = np.concatenate([u, np.array([0.0], dtype=np.float64)])
            bounds = [(0.0, 1.0)] * m + [(None, None)]
            constraints = ({"type": "eq", "fun": lambda theta: float(np.sum(theta[:m]) - 1.0)},)
        else:
            x0 = u.copy()
            bounds = [(0.0, 1.0)] * m
            constraints = ({"type": "eq", "fun": lambda theta: float(np.sum(theta) - 1.0)},)

        res = minimize(
            objective,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-9, "maxiter": 300},
        )
        raw_w = np.clip(res.x[:m] if res.success else u, 0.0, 1.0)
        w_sum = float(np.sum(raw_w))
        if w_sum <= 1e-12:
            norm_w = u
        else:
            norm_w = raw_w / w_sum

        learned_bias = float(res.x[m]) if (fit_intercept and res.success) else 0.0
        return SimplexGroupParams(
            weights={model_id: float(norm_w[idx]) for idx, model_id in enumerate(MODEL_IDS)},
            bias=learned_bias,
            sample_count=int(X_sub.shape[0]),
        )

    def fit(self, batch: VariableFeatureBatch) -> "AdaptiveSimplexWeighter":
        """Fit global and `(macro_region, lead_bucket)` simplex weights on training samples."""
        if batch.variable_id != self.variable_id:
            raise ValueError(
                f"Expected batch for '{self.variable_id}', got '{batch.variable_id}'."
            )

        self.global_params = self._fit_slice(
            batch.X_models_raw,
            batch.y,
            l2_alpha=self.l2_alpha,
            bias_alpha=self.bias_alpha,
            fit_intercept=self.fit_intercept,
        )

        self.group_params = {}
        regions = sorted({row.macro_region for row in batch.rows if row.macro_region is not None})
        for region in regions:
            for bucket in LEAD_BUCKETS:
                indices = [
                    idx
                    for idx, row in enumerate(batch.rows)
                    if row.macro_region == region
                    and lead_time_to_bucket(row.lead_time_days) == bucket
                ]
                if len(indices) < self.min_group_samples:
                    continue
                idx_arr = np.asarray(indices, dtype=np.int64)
                fitted = self._fit_slice(
                    batch.X_models_raw[idx_arr],
                    batch.y[idx_arr],
                    l2_alpha=self.l2_alpha,
                    bias_alpha=self.bias_alpha,
                    fit_intercept=self.fit_intercept,
                )
                if fitted.sample_count >= self.min_group_samples:
                    self.group_params[(region, bucket)] = fitted

        return self

    def resolve_params(
        self,
        macro_region: str | None,
        lead_time_days: int,
    ) -> SimplexGroupParams:
        """Resolve `(macro_region, lead_bucket)` weights, falling back to global weights."""
        if macro_region is not None:
            bucket = lead_time_to_bucket(lead_time_days)
            if (macro_region, bucket) in self.group_params:
                return self.group_params[(macro_region, bucket)]
        return self.global_params

    def predict_day(
        self,
        model_values: dict[str, float | None],
        *,
        macro_region: str | None,
        lead_time_days: int,
    ) -> tuple[float | None, dict[str, float]]:
        """Predict one day while re-normalizing weights over only available non-null models."""
        avail_ids = [
            model_id
            for model_id in MODEL_IDS
            if model_values.get(model_id) is not None
        ]
        if not avail_ids:
            return None, {model_id: 0.0 for model_id in MODEL_IDS}

        params = self.resolve_params(macro_region, lead_time_days)
        raw_avail = {model_id: params.weights.get(model_id, 0.0) for model_id in avail_ids}
        weight_sum = sum(raw_avail.values())
        if weight_sum > 1e-12:
            eff = {
                model_id: (raw_avail[model_id] / weight_sum if model_id in raw_avail else 0.0)
                for model_id in MODEL_IDS
            }
        else:
            uniform_avail = 1.0 / len(avail_ids)
            eff = {
                model_id: (uniform_avail if model_id in raw_avail else 0.0)
                for model_id in MODEL_IDS
            }

        pred = (
            sum(float(model_values[m]) * eff[m] for m in avail_ids)  # type: ignore[arg-type]
            + params.bias
        )
        return _clamp_prediction(self.variable_id, pred), eff

    def predict_batch(self, batch: VariableFeatureBatch) -> list[float | None]:
        """Generate predictions aligned one-to-one with `batch.rows`."""
        preds: list[float | None] = []
        for row in batch.rows:
            pred, _eff = self.predict_day(
                row.model_values,
                macro_region=row.macro_region,
                lead_time_days=row.lead_time_days,
            )
            preds.append(pred)
        return preds

    def weights_table(self) -> list[dict[str, Any]]:
        """Return serialized global + `(macro_region, lead_bucket)` weight table for API/reporting."""
        entries: list[dict[str, Any]] = [
            {
                "scope": "global",
                "macro_region": None,
                "lead_bucket": None,
                "sample_count": self.global_params.sample_count,
                "bias": round(self.global_params.bias, 6),
                "weights": {m: round(self.global_params.weights[m], 6) for m in MODEL_IDS},
            }
        ]
        for (region, bucket), params in sorted(self.group_params.items()):
            entries.append(
                {
                    "scope": "region_lead_bucket",
                    "macro_region": region,
                    "lead_bucket": bucket,
                    "sample_count": params.sample_count,
                    "bias": round(params.bias, 6),
                    "weights": {m: round(params.weights[m], 6) for m in MODEL_IDS},
                }
            )
        return entries


@dataclass
class GradientBoostedPostProcessor:
    """Regularized HistGradientBoosting post-processor preserving missing model semantics."""

    variable_id: str
    max_depth: int = 4
    min_samples_leaf: int = 30
    learning_rate: float = 0.05
    l2_regularization: float = 1.0
    max_iter: int = 200
    random_state: int = 42
    method: str = "hist_gbr_ml"
    estimator: HistGradientBoostingRegressor | None = None
    model_importances: dict[str, float] = field(default_factory=_uniform_weights)

    def fit(self, batch: VariableFeatureBatch) -> "GradientBoostedPostProcessor":
        """Fit HistGradientBoostingRegressor on rows with non-null observation and >=1 model."""
        if batch.variable_id != self.variable_id:
            raise ValueError(
                f"Expected batch for '{self.variable_id}', got '{batch.variable_id}'."
            )

        has_any_model = np.any(~np.isnan(batch.X_models_raw), axis=1)
        valid_rows = has_any_model & ~np.isnan(batch.y)
        if not np.any(valid_rows):
            self.estimator = None
            self.model_importances = _uniform_weights()
            return self

        X_train = batch.X[valid_rows]
        y_train = batch.y[valid_rows]

        model = HistGradientBoostingRegressor(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            learning_rate=self.learning_rate,
            l2_regularization=self.l2_regularization,
            max_iter=self.max_iter,
            early_stopping=False,
            random_state=self.random_state,
        )
        model.fit(X_train, y_train)
        self.estimator = model
        self.model_importances = self._estimate_model_sensitivities(X_train)
        return self

    def _estimate_model_sensitivities(self, X_sample: np.ndarray) -> dict[str, float]:
        """Measure normalized marginal prediction sensitivity across the 6 NWP/AI inputs."""
        if self.estimator is None or X_sample.shape[0] == 0:
            return _uniform_weights()

        subset = X_sample[: min(512, X_sample.shape[0])].copy()
        baseline_pred = self.estimator.predict(subset)
        rng = np.random.default_rng(self.random_state)

        scores: dict[str, float] = {}
        for idx, model_id in enumerate(MODEL_IDS):
            perturbed = subset.copy()
            col_vals = perturbed[:, idx].copy()
            rng.shuffle(col_vals)
            perturbed[:, idx] = col_vals
            alt_pred = self.estimator.predict(perturbed)
            scores[model_id] = float(np.mean(np.abs(alt_pred - baseline_pred)))

        total = sum(scores.values())
        if total <= 1e-12:
            return _uniform_weights()
        return {model_id: scores[model_id] / total for model_id in MODEL_IDS}

    def predict_batch(self, batch: VariableFeatureBatch) -> list[float | None]:
        """Predict batch values, returning `None` wherever all 6 models are missing."""
        n = len(batch.rows)
        if n == 0:
            return []

        has_any_model = np.any(~np.isnan(batch.X_models_raw), axis=1)
        if self.estimator is None:
            # Fallback if uninitialized on an all-empty fit.
            return [row.equal_weight_ensemble for row in batch.rows]

        preds: list[float | None] = [None] * n
        if np.any(has_any_model):
            raw_out = self.estimator.predict(batch.X[has_any_model])
            out_iter = iter(raw_out)
            for row_idx in range(n):
                if has_any_model[row_idx]:
                    preds[row_idx] = _clamp_prediction(self.variable_id, float(next(out_iter)))
        return preds


def blend_with_adaptive_artifact(
    *,
    variable_id: str,
    dates: list[str],
    latitude: float,
    longitude: float,
    run_local_date,
    model_predictions: dict[str, list[float | None]],
    learner: AdaptiveSimplexWeighter | GradientBoostedPostProcessor,
) -> tuple[dict[str, float], list[DailyBlendedPoint]]:
    """Run live multi-day inference with a fitted M11 artifact and return UI-compatible series."""
    from app.forecasting.ml_dataset import build_feature_batch, rows_from_live_forecast

    rows = rows_from_live_forecast(
        variable_id=variable_id,
        latitude=latitude,
        longitude=longitude,
        run_local_date=run_local_date,
        dates=dates,
        model_predictions=model_predictions,
    )
    batch = build_feature_batch(variable_id, rows)

    if isinstance(learner, AdaptiveSimplexWeighter):
        pred_values: list[float | None] = []
        eff_weight_rows: list[dict[str, float]] = []
        for row in rows:
            val, eff = learner.predict_day(
                row.model_values,
                macro_region=row.macro_region,
                lead_time_days=row.lead_time_days,
            )
            pred_values.append(val)
            if val is not None:
                eff_weight_rows.append(eff)

        if eff_weight_rows:
            weights = {
                model_id: sum(w[model_id] for w in eff_weight_rows) / len(eff_weight_rows)
                for model_id in MODEL_IDS
            }
        else:
            weights = {model_id: 0.0 for model_id in MODEL_IDS}
    else:
        pred_values = learner.predict_batch(batch)
        any_avail_models = {
            model_id
            for model_id in MODEL_IDS
            if any(row.model_values.get(model_id) is not None for row in rows)
        }
        if any_avail_models:
            raw_imp = {
                model_id: (learner.model_importances.get(model_id, 0.0) if model_id in any_avail_models else 0.0)
                for model_id in MODEL_IDS
            }
            imp_sum = sum(raw_imp.values())
            if imp_sum > 1e-12:
                weights = {model_id: raw_imp[model_id] / imp_sum for model_id in MODEL_IDS}
            else:
                uni = 1.0 / len(any_avail_models)
                weights = {
                    model_id: (uni if model_id in any_avail_models else 0.0)
                    for model_id in MODEL_IDS
                }
        else:
            weights = {model_id: 0.0 for model_id in MODEL_IDS}

    blended_series: list[DailyBlendedPoint] = []
    for day_idx, date_str in enumerate(dates):
        available = [
            float(series[day_idx])  # type: ignore[arg-type]
            for series in model_predictions.values()
            if series[day_idx] is not None
        ]
        if not available:
            blended_series.append(
                DailyBlendedPoint(
                    date=date_str,
                    blended=None,
                    lower=None,
                    upper=None,
                    spread=None,
                    available_models=0,
                )
            )
            continue

        lower = min(available)
        upper = max(available)
        blended_series.append(
            DailyBlendedPoint(
                date=date_str,
                blended=pred_values[day_idx],
                lower=lower,
                upper=upper,
                spread=upper - lower,
                available_models=len(available),
            )
        )

    return weights, blended_series


def save_adaptive_bundle(
    *,
    artifacts_dir: Path,
    simplex_models: dict[str, AdaptiveSimplexWeighter],
    gbr_models: dict[str, GradientBoostedPostProcessor],
) -> None:
    """Persist fitted per-variable ML models under `artifacts_dir`."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(simplex_models, artifacts_dir / "adaptive_simplex_ml.joblib", compress=3)
    joblib.dump(gbr_models, artifacts_dir / "hist_gbr_ml.joblib", compress=3)


@lru_cache(maxsize=8)
def _load_joblib_cached(resolved_path: str, mtime_ns: int) -> Any:
    del mtime_ns  # Used strictly to invalidate cache cleanly on file replacement.
    return joblib.load(resolved_path)


def load_adaptive_model(
    method: AdaptiveMethod,
    *,
    artifacts_dir: Path | None = None,
) -> dict[str, AdaptiveSimplexWeighter] | dict[str, GradientBoostedPostProcessor]:
    """Load fitted per-variable artifacts for `adaptive_simplex_ml` or `hist_gbr_ml`."""
    target_dir = artifacts_dir or DEFAULT_ARTIFACTS_DIR
    filename = "adaptive_simplex_ml.joblib" if method == "adaptive_simplex_ml" else "hist_gbr_ml.joblib"
    path = target_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Adaptive ML artifact '{path}' not found.")
    return _load_joblib_cached(str(path.resolve()), path.stat().st_mtime_ns)
