from app.models.weather import DailyBlendedPoint

_MIN_MAD_SCALE = 0.5
_DAMPING_OFFSET = 0.4


def compute_median(values: list[float]) -> float:
    """Compute the median of a non-empty list of floats."""
    if not values:
        raise ValueError("Cannot compute median of an empty sequence.")
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return float(ordered[mid])
    return float((ordered[mid - 1] + ordered[mid]) / 2.0)


def _compute_day_blended_value(
    available: list[tuple[str, float]],
    weights: dict[str, float],
    priors: dict[str, float],
) -> float:
    """Compute weighted average for one day, falling back to priors if weights sum to zero."""
    weight_sum = sum(weights[model_id] for model_id, _ in available)
    if weight_sum > 0.0:
        return sum(val * weights[model_id] for model_id, val in available) / weight_sum

    # Edge case: available model(s) never overlapped with peers on any day, so MAD weight is 0.
    prior_sum = sum(priors[model_id] for model_id, _ in available)
    if prior_sum > 0.0:
        return sum(val * priors[model_id] for model_id, val in available) / prior_sum

    return sum(val for _, val in available) / len(available)


def blend_variable(
    dates: list[str],
    model_predictions: dict[str, list[float | None]],
    priors: dict[str, float],
) -> tuple[dict[str, float], list[DailyBlendedPoint]]:
    """Run the non-ML MAD consensus weighting baseline for a single weather variable."""
    num_days = len(dates)
    for model_id, series in model_predictions.items():
        if len(series) != num_days:
            raise ValueError(
                f"Model '{model_id}' series length ({len(series)}) does not match dates length ({num_days})."
            )
        if model_id not in priors:
            raise ValueError(f"Missing prior weight for model '{model_id}'.")

    errors: dict[str, list[float]] = {model_id: [] for model_id in model_predictions}
    for day_idx in range(num_days):
        available = [
            (model_id, series[day_idx])
            for model_id, series in model_predictions.items()
            if series[day_idx] is not None
        ]
        if len(available) < 2:
            continue

        vals = [val for _, val in available]
        med = compute_median(vals)
        mad = compute_median([abs(val - med) for val in vals])
        scale = max(mad, _MIN_MAD_SCALE)
        for model_id, val in available:
            errors[model_id].append(abs(val - med) / scale)

    raw_weights: dict[str, float] = {}
    for model_id, model_errors in errors.items():
        if model_errors:
            mean_error = sum(model_errors) / len(model_errors)
            raw_weights[model_id] = priors[model_id] / (_DAMPING_OFFSET + mean_error)
        else:
            raw_weights[model_id] = 0.0

    total_raw = sum(raw_weights.values())
    weights: dict[str, float] = {
        model_id: (raw / total_raw if total_raw > 0.0 else 0.0)
        for model_id, raw in raw_weights.items()
    }

    blended_series: list[DailyBlendedPoint] = []
    for day_idx, date_str in enumerate(dates):
        available = [
            (model_id, series[day_idx])
            for model_id, series in model_predictions.items()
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

        vals = [val for _, val in available]
        lower = min(vals)
        upper = max(vals)
        blended_val = _compute_day_blended_value(available, weights, priors)
        blended_series.append(
            DailyBlendedPoint(
                date=date_str,
                blended=blended_val,
                lower=lower,
                upper=upper,
                spread=upper - lower,
                available_models=len(vals),
            )
        )

    return weights, blended_series
