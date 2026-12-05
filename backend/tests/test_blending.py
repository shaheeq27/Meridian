import pytest

from app.core.config import MODEL_PRIORS
from app.forecasting.blending import blend_variable, compute_median


def _js_parity_blend(rows: list[list[float | None]], priors: dict[str, float], model_ids: list[str]):
    """Reference port of frontend/src/Analysis.tsx blend() for parity assertions."""
    days = len(rows[0]) if rows else 0
    errors: list[list[float]] = [[] for _ in model_ids]
    for d in range(days):
        vals = [r[d] for r in rows if r[d] is not None]
        if len(vals) < 2:
            continue
        med = compute_median(vals)
        scale = max(compute_median([abs(v - med) for v in vals]), 0.5)
        for idx, r in enumerate(rows):
            if r[d] is not None:
                errors[idx].append(abs(r[d] - med) / scale)

    raw = [
        (priors[m] / (0.4 + sum(errors[idx]) / len(errors[idx]))) if errors[idx] else 0.0
        for idx, m in enumerate(model_ids)
    ]
    total = sum(raw) or 1.0
    weights = [r / total for r in raw]
    series = []
    for d in range(days):
        s = 0.0
        ws = 0.0
        vals: list[float] = []
        for idx, r in enumerate(rows):
            val = r[d]
            if val is not None:
                s += val * weights[idx]
                ws += weights[idx]
                vals.append(val)
        series.append((s / ws if ws else 0.0, min(vals), max(vals)))
    return dict(zip(model_ids, weights)), series


def test_compute_median_odd_even_and_empty() -> None:
    assert compute_median([9.0, 1.0, 5.0]) == 5.0
    assert compute_median([10.0, 2.0, 8.0, 4.0]) == 6.0
    assert compute_median([42.0]) == 42.0
    with pytest.raises(ValueError, match="empty"):
        compute_median([])


def test_blend_variable_numerical_parity_with_frontend_formula() -> None:
    dates = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]
    model_predictions: dict[str, list[float | None]] = {
        "ecmwf_ifs025": [12.0, 18.5, 4.0, 0.0],
        "ecmwf_aifs025_single": [13.0, 19.0, 4.5, 0.2],
        "gfs_seamless": [10.0, 14.0, 6.0, 0.5],
        "icon_seamless": [12.5, 18.0, 4.2, 0.1],
        "ukmo_seamless": [11.8, 17.5, 4.8, 0.0],
        "jma_seamless": [15.0, 22.0, 3.0, 1.2],
    }

    weights, points = blend_variable(dates, model_predictions, MODEL_PRIORS)

    model_ids = list(model_predictions.keys())
    rows = [model_predictions[m] for m in model_ids]
    expected_weights, expected_series = _js_parity_blend(rows, MODEL_PRIORS, model_ids)

    assert sum(weights.values()) == pytest.approx(1.0)
    for model_id in model_ids:
        assert weights[model_id] == pytest.approx(expected_weights[model_id])

    for point, (exp_v, exp_lo, exp_hi) in zip(points, expected_series):
        assert point.blended == pytest.approx(exp_v)
        assert point.lower == pytest.approx(exp_lo)
        assert point.upper == pytest.approx(exp_hi)
        assert point.spread == pytest.approx(exp_hi - exp_lo)
        assert point.available_models == 6


def test_blend_variable_downweights_outlier() -> None:
    dates = ["2026-12-01", "2026-12-02", "2026-12-03"]
    priors = {"m1": 1.0, "m2": 1.0, "m3": 1.0, "m4": 1.0, "outlier": 1.0}
    predictions: dict[str, list[float | None]] = {
        "m1": [10.0, 20.0, 30.0],
        "m2": [10.2, 20.1, 29.8],
        "m3": [9.9, 19.9, 30.2],
        "m4": [10.1, 20.2, 30.1],
        "outlier": [95.0, 110.0, 130.0],
    }

    weights, points = blend_variable(dates, predictions, priors)

    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["outlier"] < weights["m1"]
    assert weights["outlier"] < 0.02
    assert points[0].blended is not None
    assert 9.9 <= points[0].blended <= 12.0


def test_blend_variable_partial_null_and_all_null_days() -> None:
    dates = ["2026-12-01", "2026-12-02", "2026-12-03"]
    priors = {"a": 1.1, "b": 1.0, "c": 0.9}
    predictions: dict[str, list[float | None]] = {
        "a": [10.0, None, None],
        "b": [12.0, None, 25.0],
        "c": [None, None, None],
    }

    weights, points = blend_variable(dates, predictions, priors)

    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["c"] == 0.0

    # Day 0: 2 models available
    assert points[0].available_models == 2
    assert points[0].lower == 10.0
    assert points[0].upper == 12.0
    assert points[0].spread == 2.0
    assert points[0].blended is not None

    # Day 1: all models null -> strictly None (never 0 or Infinity)
    assert points[1].available_models == 0
    assert points[1].blended is None
    assert points[1].lower is None
    assert points[1].upper is None
    assert points[1].spread is None

    # Day 2: only 1 model available (skipped for deviation tracking, still blended using b)
    assert points[2].available_models == 1
    assert points[2].blended == pytest.approx(25.0)
    assert points[2].lower == 25.0
    assert points[2].upper == 25.0
    assert points[2].spread == 0.0


def test_blend_variable_single_model_no_overlap_fallback() -> None:
    dates = ["2026-12-01", "2026-12-02"]
    priors = {"a": 1.1, "b": 0.9}
    predictions: dict[str, list[float | None]] = {
        "a": [14.5, None],
        "b": [None, 28.0],
    }

    weights, points = blend_variable(dates, predictions, priors)

    assert weights == {"a": 0.0, "b": 0.0}
    assert points[0].blended == pytest.approx(14.5)
    assert points[0].available_models == 1
    assert points[1].blended == pytest.approx(28.0)
    assert points[1].available_models == 1


def test_blend_variable_validates_series_lengths_and_priors() -> None:
    with pytest.raises(ValueError, match="series length"):
        blend_variable(["2026-12-01", "2026-12-02"], {"a": [1.0]}, {"a": 1.0})

    with pytest.raises(ValueError, match="Missing prior"):
        blend_variable(["2026-12-01"], {"unknown": [1.0]}, {"a": 1.0})
