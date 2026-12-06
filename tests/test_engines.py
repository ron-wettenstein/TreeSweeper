"""Cross-engine parity: the compiled engine must agree with the FastEFPI (GTIL)
reference, and with the brute-force ``NaiveReference`` on a representative subset.

The engines share one float64 backend and one set of scoring consumers, so agreement
with ``approach="fast"`` is tight (only summation order differs). The sampled path is the
*shared* consumer, so it stays bit-for-bit across engines under a shared seed. When the
optional dependency is missing the engine is simply not parametrized (the base install
has no numba), so this file is a no-op there.

Run with: pytest -q   (or `python -m pytest tests/test_engines.py`).
"""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest
import xgboost as xgb

from test_correctness import (  # reuse the shared data/model makers and case matrices
    CATEGORICAL_FEATURE,
    _ALL_MODEL_CASES,
    _BINARY_MODEL_CASES,
    _CATEGORICAL_MODEL_CASES,
    _make_fitted_model,
    _make_regression_data,
    _xgboost_estimator,
)

from treesweeper import (
    Accuracy,
    F1,
    FastEFPI,
    LogLoss,
    MAE,
    MSE,
    NaiveReference,
    R2,
    Recall,
)

TIGHT_ATOL = 1e-9    # vs the fast engine: same float64 backend, only summation order differs
ATOL = 1e-4          # vs the brute-force oracle (same as the main suite)


def _available_engines():
    engines = []
    if importlib.util.find_spec("numba") is not None:
        engines.append(pytest.param("path_sweep", id="path_sweep"))
    return engines


ENGINES = _available_engines()


class _CustomMSE(MSE):
    """Not a built-in metric type -> exercises the shared (non-fused) fallback path."""


def _assert_dict_close(a: dict, b: dict, atol: float):
    assert set(a) == set(b)
    for k in a:
        np.testing.assert_allclose(a[k], b[k], atol=atol, rtol=atol)


# --------------------------------------------------------------------------- #
# Tight agreement with the fast engine, on every supported model type
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("approach", ENGINES)
@pytest.mark.parametrize("family,binary,nan", _ALL_MODEL_CASES)
def test_engine_matches_fast(approach, family, binary, nan):
    model, X, y = _make_fitted_model(family, binary, nan)
    _assert_engine_matches_fast(model, approach, X, y, binary)


@pytest.mark.parametrize("approach", ENGINES)
@pytest.mark.parametrize("family,binary,nan", _CATEGORICAL_MODEL_CASES)
def test_engine_categorical_edge_values_match_fast(approach, family, binary, nan):
    # The compiled engine re-implements GTIL's categorical test: NaN takes the default
    # direction, a value outside [0, 2**32 - 1] matches no category, and any other is
    # truncated to its integer category. Probe those edges plus unseen categories.
    model, X, y = _make_fitted_model(family, binary, nan)
    edge_values = [np.nan, -1.0, -0.5, -0.0, 0.7, 3.9, 7.0, 8.0, 99.0, 2.0**32, np.inf]
    X_edge = X.copy()
    X_edge[:, CATEGORICAL_FEATURE] = np.resize(edge_values, X.shape[0])
    _assert_engine_matches_fast(model, approach, X_edge, y, binary)


def _assert_engine_matches_fast(model, approach, X, y, binary):
    engine = FastEFPI(model, approach=approach)
    reference = FastEFPI(model, approach="fast")

    # predict
    np.testing.assert_allclose(engine.predict(X), reference.predict(X), atol=TIGHT_ATOL)

    # PDP (thresholds, per-interval values, NaN bin)
    ours, ref = engine.pdp(X, centered=True), reference.pdp(X, centered=True)
    assert set(ours) == set(ref)
    for feature, result in ours.items():
        expected = ref[feature]
        np.testing.assert_array_equal(result.thresholds, expected.thresholds)
        np.testing.assert_allclose(result.values, expected.values, atol=TIGHT_ATOL)
        if expected.nan_value is None:
            assert result.nan_value is None
        else:
            np.testing.assert_allclose(result.nan_value, expected.nan_value, atol=TIGHT_ATOL)

    # exact EFPI (fused loss primitive where available)
    metric = LogLoss() if binary else MSE()
    _assert_dict_close(
        engine.permutation_importance(X, y, metric=metric),
        reference.permutation_importance(X, y, metric=metric),
        TIGHT_ATOL,
    )


@pytest.mark.parametrize("approach", ENGINES)
@pytest.mark.parametrize(
    "binary,metric_classes",
    [(False, [MSE, MAE, R2, _CustomMSE]), (True, [LogLoss, Accuracy, Recall])],
)
def test_engine_exact_metrics_match_fast(approach, binary, metric_classes):
    # every fused loss primitive plus the shared fallback (_CustomMSE), on one nan model
    # per task; the engine is built once and reused across metrics.
    model, X, y = _make_fitted_model(_xgboost_estimator, binary=binary, nan=True)
    engine = FastEFPI(model, approach=approach)
    reference = FastEFPI(model, approach="fast")
    for metric_cls in metric_classes:
        _assert_dict_close(
            engine.permutation_importance(X, y, metric=metric_cls()),
            reference.permutation_importance(X, y, metric=metric_cls()),
            TIGHT_ATOL,
        )


@pytest.mark.parametrize("approach", ENGINES)
@pytest.mark.parametrize("family,binary,nan", _BINARY_MODEL_CASES)
def test_engine_sampled_matches_fast(approach, family, binary, nan):
    # Shared sampled consumer + same feature order and draw count -> identical
    # permutations under a shared seed; margins agree to float64 rounding.
    model, X, y = _make_fitted_model(family, binary, nan)
    ours = FastEFPI(model, approach=approach).permutation_importance(
        X, y, metric=F1(), repetitions=8, random_state=12345
    )
    reference = FastEFPI(model, approach="fast").permutation_importance(
        X, y, metric=F1(), repetitions=8, random_state=12345
    )
    _assert_dict_close(ours, reference, TIGHT_ATOL)


# --------------------------------------------------------------------------- #
# Independent brute-force oracle (representative subset; the oracle is slow)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("approach", ENGINES)
def test_engine_matches_naive(approach):
    model, X, y = _make_fitted_model(_xgboost_estimator, binary=False, nan=True)
    engine = FastEFPI(model, approach=approach)
    _assert_dict_close(
        engine.permutation_importance(X, y, metric=MSE()),
        NaiveReference(model).expected_importance_exact(X, y, MSE()),
        ATOL,
    )
    naive = NaiveReference(model).full_pdp(X, centered=True)
    for feature, result in engine.pdp(X, centered=True).items():
        unique_values, naive_values = naive[feature]  # ends with NaN (data has NaNs)
        np.testing.assert_allclose(
            result.evaluate(unique_values), naive_values, atol=ATOL, rtol=ATOL
        )


@pytest.mark.parametrize("approach", ENGINES)
def test_engine_single_feature_deep_nesting_matches_naive(approach):
    # every node splits on feature 0 -> maximal re-arming of the per-row sweep
    rng = np.random.default_rng(7)
    X = rng.normal(size=(300, 1))
    y = np.sin(3 * X[:, 0]) + 0.1 * rng.normal(size=300)
    model = xgb.XGBRegressor(n_estimators=10, max_depth=5, learning_rate=0.5, random_state=0)
    model.fit(X, y)

    engine = FastEFPI(model, approach=approach)
    naive = NaiveReference(model)
    _assert_dict_close(
        engine.permutation_importance(X, y, metric=MSE()),
        naive.expected_importance_exact(X, y, MSE()),
        ATOL,
    )
    pdp_ours, (unique_values, naive_values) = engine.pdp(X)[0], naive.full_pdp(X)[0]
    np.testing.assert_allclose(
        pdp_ours.evaluate(unique_values), naive_values, atol=ATOL, rtol=ATOL
    )


# --------------------------------------------------------------------------- #
# Model-type specifics
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("approach", ENGINES)
def test_engine_forest_rejects_nan_input(approach):
    from sklearn.ensemble import RandomForestRegressor

    X, y = _make_regression_data()
    model = RandomForestRegressor(n_estimators=10, max_depth=4, random_state=0).fit(X, y)
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        FastEFPI(model, approach=approach).pdp(X_nan)
    with pytest.raises(ValueError, match="NaN"):
        FastEFPI(model, approach=approach).permutation_importance(X_nan, y, metric=MSE())


@pytest.mark.parametrize("approach", ENGINES)
def test_engine_pdp_features_subset(approach):
    model, X, _ = _make_fitted_model(_xgboost_estimator, binary=False, nan=False)
    engine = FastEFPI(model, approach=approach)
    full = engine.pdp(X)
    subset = engine.pdp(X, features=[0, 2])
    assert set(subset) == {0, 2}
    for feature in subset:
        np.testing.assert_array_equal(subset[feature].values, full[feature].values)
