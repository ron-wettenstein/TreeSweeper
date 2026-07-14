"""Correctness tests for the compiled path-sweep engine:

  * ``PathSweepFPI`` (future_work.path_sweep: per-row pending-flip sweep)

Must match ``FastFPI`` tightly (same float64 backend, only summation order
differs) on every supported model type, through both consumer routes: the fused
in-kernel EFPI / PDP paths (built-in metrics) and the generic dense-matrix path
(custom metrics, sampled estimators). A brute-force ``NaiveReference`` subset
keeps an oracle that is independent of every sweep implementation.

Run with: pytest -q   (or `python -m pytest tests/future_work/test_numba_engines.py`).
"""
from __future__ import annotations

import numpy as np
import pytest
import xgboost as xgb

from test_correctness import (  # reuse the data/model makers and model matrix
    _ALL_MODEL_CASES,
    _BINARY_MODEL_CASES,
    _make_fitted_model,
    _make_regression_data,
    _xgboost_estimator,
)

from fastefpi import (
    Accuracy,
    F1,
    FastFPI,
    LogLoss,
    MAE,
    MSE,
    NaiveReference,
    R2,
    Recall,
)
from fastefpi.future_work.path_sweep import PathSweepFPI

ATOL = 1e-4          # vs the brute-force oracle (same as the main suite)
TIGHT_ATOL = 1e-9    # vs FastFPI: same float64 backend, only summation order differs

ENGINES = [
    pytest.param(PathSweepFPI, id="path-sweep"),
]


class _CustomMSE(MSE):
    """Not a known metric type -> exercises the generic dense-matrix fallback."""


def _assert_dict_close(a: dict, b: dict, atol: float):
    assert set(a) == set(b)
    for k in a:
        np.testing.assert_allclose(a[k], b[k], atol=atol, rtol=atol)


# --------------------------------------------------------------------------- #
# Tight agreement with FastFPI on every supported model type
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("engine_cls", ENGINES)
@pytest.mark.parametrize("family,binary,nan", _ALL_MODEL_CASES)
def test_predict_matches_fastefpi(engine_cls, family, binary, nan):
    model, X, _ = _make_fitted_model(family, binary, nan)
    np.testing.assert_allclose(
        engine_cls(model).predict(X), FastFPI(model).predict(X), atol=TIGHT_ATOL
    )


@pytest.mark.parametrize("engine_cls", ENGINES)
@pytest.mark.parametrize("family,binary,nan", _ALL_MODEL_CASES)
def test_pdp_matches_fastefpi(engine_cls, family, binary, nan):
    model, X, _ = _make_fitted_model(family, binary, nan)
    ours = engine_cls(model).pdp(X, centered=True)
    reference = FastFPI(model).pdp(X, centered=True)
    assert set(ours) == set(reference)
    for feature, result in ours.items():
        expected = reference[feature]
        np.testing.assert_array_equal(result.thresholds, expected.thresholds)
        np.testing.assert_allclose(result.values, expected.values, atol=TIGHT_ATOL)
        if expected.nan_value is None:
            assert result.nan_value is None
        else:
            np.testing.assert_allclose(result.nan_value, expected.nan_value, atol=TIGHT_ATOL)


@pytest.mark.parametrize("engine_cls", ENGINES)
@pytest.mark.parametrize("family,binary,nan", _ALL_MODEL_CASES)
def test_efpi_exact_matches_fastefpi(engine_cls, family, binary, nan):
    model, X, y = _make_fitted_model(family, binary, nan)
    metric = LogLoss() if binary else MSE()
    ours = engine_cls(model).permutation_importance(X, y, metric=metric)
    reference = FastFPI(model).permutation_importance(X, y, metric=metric)
    _assert_dict_close(ours, reference, TIGHT_ATOL)


@pytest.mark.parametrize("engine_cls", ENGINES)
@pytest.mark.parametrize(
    "metric_cls,binary",
    [(MSE, False), (MAE, False), (R2, False), (_CustomMSE, False),
     (LogLoss, True), (Accuracy, True), (Recall, True)],
)
def test_efpi_exact_all_metrics_matches_fastefpi(engine_cls, metric_cls, binary):
    # covers every fused loss primitive plus the generic fallback (_CustomMSE)
    model, X, y = _make_fitted_model(_xgboost_estimator, binary=binary, nan=True)
    ours = engine_cls(model).permutation_importance(X, y, metric=metric_cls())
    reference = FastFPI(model).permutation_importance(X, y, metric=metric_cls())
    _assert_dict_close(ours, reference, TIGHT_ATOL)


@pytest.mark.parametrize("engine_cls", ENGINES)
@pytest.mark.parametrize("family,binary,nan", _BINARY_MODEL_CASES)
def test_efpi_sampled_matches_fastefpi(engine_cls, family, binary, nan):
    # Same feature order and rng.permutation draw count as FastFPI -> identical
    # permutations under a shared seed; margins agree to float64 rounding.
    model, X, y = _make_fitted_model(family, binary, nan)
    ours = engine_cls(model).permutation_importance(
        X, y, metric=F1(), repetitions=8, random_state=12345
    )
    reference = FastFPI(model).permutation_importance(
        X, y, metric=F1(), repetitions=8, random_state=12345
    )
    _assert_dict_close(ours, reference, TIGHT_ATOL)


# --------------------------------------------------------------------------- #
# Independent brute-force oracle (representative subset; the oracle is slow)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("engine_cls", ENGINES)
def test_pdp_matches_naive_nan_data(engine_cls):
    model, X, _ = _make_fitted_model(_xgboost_estimator, binary=False, nan=True)
    ours = engine_cls(model).pdp(X, centered=True)
    naive = NaiveReference(model).full_pdp(X, centered=True)
    assert set(ours) == set(naive)
    for feature, result in ours.items():
        unique_values, naive_values = naive[feature]  # ends with NaN (data has NaNs)
        np.testing.assert_allclose(
            result.evaluate(unique_values), naive_values, atol=ATOL, rtol=ATOL
        )


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_efpi_exact_matches_naive(engine_cls):
    model, X, y = _make_fitted_model(_xgboost_estimator, binary=False, nan=True)
    ours = engine_cls(model).permutation_importance(X, y, metric=MSE())
    naive = NaiveReference(model).expected_importance_exact(X, y, MSE())
    _assert_dict_close(ours, naive, ATOL)


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_single_feature_deep_nesting_matches_naive(engine_cls):
    # every node splits on feature 0 -> maximal re-arming of the per-row sweep /
    # divergence machinery (a single-divergence traversal would be wrong here)
    rng = np.random.default_rng(7)
    X = rng.normal(size=(300, 1))
    y = np.sin(3 * X[:, 0]) + 0.1 * rng.normal(size=300)
    model = xgb.XGBRegressor(n_estimators=10, max_depth=5, learning_rate=0.5, random_state=0)
    model.fit(X, y)

    ours = engine_cls(model)
    naive = NaiveReference(model)
    _assert_dict_close(
        ours.permutation_importance(X, y, metric=MSE()),
        naive.expected_importance_exact(X, y, MSE()),
        ATOL,
    )
    pdp_ours, (unique_values, naive_values) = ours.pdp(X)[0], naive.full_pdp(X)[0]
    np.testing.assert_allclose(
        pdp_ours.evaluate(unique_values), naive_values, atol=ATOL, rtol=ATOL
    )


# --------------------------------------------------------------------------- #
# Model-type specifics
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("engine_cls", ENGINES)
def test_forest_rejects_nan_input(engine_cls):
    from sklearn.ensemble import RandomForestRegressor

    X, y = _make_regression_data()
    model = RandomForestRegressor(n_estimators=10, max_depth=4, random_state=0).fit(X, y)
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        engine_cls(model).pdp(X_nan)
    with pytest.raises(ValueError, match="NaN"):
        engine_cls(model).permutation_importance(X_nan, y, metric=MSE())


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_pdp_features_subset(engine_cls):
    model, X, _ = _make_fitted_model(_xgboost_estimator, binary=False, nan=False)
    full = engine_cls(model).pdp(X)
    subset = engine_cls(model).pdp(X, features=[0, 2])
    assert set(subset) == {0, 2}
    for feature in subset:
        np.testing.assert_array_equal(subset[feature].values, full[feature].values)
