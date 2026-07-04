"""Correctness tests for the treelite-free interval-DFS engine (`TraversalFPI`).

Two oracles:
  * ``FastFPI`` -- the validated existing implementation; agreement must be tight
    (same float64 backend, only summation order differs), on every model type.
  * ``NaiveReference`` -- the brute force, fully independent of both engines'
    sweep logic, on a representative subset (it is slow).

A dedicated single-feature model forces every node to split on the same feature,
exercising nested same-feature splits and the divergence "re-arming" that a
naive single-divergence traversal would get wrong.

Run with: pytest -q   (or `python -m pytest tests/future_work/test_interval_dfs.py`).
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
    AUCROC,
    Accuracy,
    F1,
    FastFPI,
    LogLoss,
    MAE,
    MSE,
    NaiveReference,
    Precision,
    R2,
    Recall,
)
from fastefpi.future_work.interval_dfs import TraversalFPI

ATOL = 1e-4          # vs the brute-force oracle (same as the main suite)
TIGHT_ATOL = 1e-9    # vs FastFPI: same float64 backend, only summation order differs


def _assert_dict_close(a: dict, b: dict, atol: float):
    assert set(a) == set(b)
    for k in a:
        np.testing.assert_allclose(a[k], b[k], atol=atol, rtol=atol)


# --------------------------------------------------------------------------- #
# Tight agreement with FastFPI on every supported model type
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("family,binary,nan", _ALL_MODEL_CASES)
def test_predict_matches_fastefpi(family, binary, nan):
    model, X, _ = _make_fitted_model(family, binary, nan)
    np.testing.assert_allclose(
        TraversalFPI(model).predict(X), FastFPI(model).predict(X), atol=TIGHT_ATOL
    )


@pytest.mark.parametrize("family,binary,nan", _ALL_MODEL_CASES)
def test_pdp_matches_fastefpi(family, binary, nan):
    model, X, _ = _make_fitted_model(family, binary, nan)
    ours = TraversalFPI(model).pdp(X, centered=True)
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


@pytest.mark.parametrize("family,binary,nan", _ALL_MODEL_CASES)
def test_efpi_exact_matches_fastefpi(family, binary, nan):
    model, X, y = _make_fitted_model(family, binary, nan)
    metric = LogLoss() if binary else MSE()
    ours = TraversalFPI(model).permutation_importance(X, y, metric=metric)
    reference = FastFPI(model).permutation_importance(X, y, metric=metric)
    _assert_dict_close(ours, reference, TIGHT_ATOL)


@pytest.mark.parametrize("family,binary,nan", _BINARY_MODEL_CASES)
def test_efpi_sampled_matches_fastefpi(family, binary, nan):
    # Same feature order and rng.permutation draw count as FastFPI -> identical
    # permutations under a shared seed; margins agree to float64 rounding.
    model, X, y = _make_fitted_model(family, binary, nan)
    ours = TraversalFPI(model).permutation_importance(
        X, y, metric=F1(), repetitions=8, random_state=12345
    )
    reference = FastFPI(model).permutation_importance(
        X, y, metric=F1(), repetitions=8, random_state=12345
    )
    _assert_dict_close(ours, reference, TIGHT_ATOL)


# --------------------------------------------------------------------------- #
# Independent brute-force oracle (representative subset; the oracle is slow)
# --------------------------------------------------------------------------- #
def test_pdp_matches_naive_nan_data():
    model, X, _ = _make_fitted_model(_xgboost_estimator, binary=False, nan=True)
    ours = TraversalFPI(model).pdp(X, centered=True)
    naive = NaiveReference(model).full_pdp(X, centered=True)
    assert set(ours) == set(naive)
    for feature, result in ours.items():
        unique_values, naive_values = naive[feature]  # ends with NaN (data has NaNs)
        np.testing.assert_allclose(
            result.evaluate(unique_values), naive_values, atol=ATOL, rtol=ATOL
        )


@pytest.mark.parametrize(
    "metric_cls,binary",
    [(MSE, False), (MAE, False), (R2, False), (LogLoss, True), (Accuracy, True), (Recall, True)],
)
def test_efpi_exact_matches_naive(metric_cls, binary):
    model, X, y = _make_fitted_model(_xgboost_estimator, binary=binary, nan=True)
    ours = TraversalFPI(model).permutation_importance(X, y, metric=metric_cls())
    naive = NaiveReference(model).expected_importance_exact(X, y, metric_cls())
    _assert_dict_close(ours, naive, ATOL)


@pytest.mark.parametrize("metric_cls", [F1, Precision, AUCROC])
def test_efpi_sampled_matches_naive(metric_cls, seed=12345, reps=8):
    model, X, y = _make_fitted_model(_xgboost_estimator, binary=True)
    ours = TraversalFPI(model).permutation_importance(
        X, y, metric=metric_cls(), repetitions=reps, random_state=seed
    )
    naive = NaiveReference(model).importance_sampled(
        X, y, metric_cls(), repetitions=reps, rng=np.random.default_rng(seed)
    )
    _assert_dict_close(ours, naive, ATOL)


# --------------------------------------------------------------------------- #
# Nested same-feature splits: every node splits on feature 0 -> maximal
# divergence re-arming (a single-divergence traversal would be wrong here)
# --------------------------------------------------------------------------- #
def test_single_feature_deep_nesting_matches_naive():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(300, 1))
    y = np.sin(3 * X[:, 0]) + 0.1 * rng.normal(size=300)
    model = xgb.XGBRegressor(n_estimators=10, max_depth=5, learning_rate=0.5, random_state=0)
    model.fit(X, y)

    ours = TraversalFPI(model)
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


def test_nan_data_single_feature_nesting_matches_naive():
    # NaN in the swept feature itself + nesting: exercises default-direction
    # routing inside the DFS and the NaN-bin bookkeeping together. Two features
    # keep the trees dense in repeated same-feature splits.
    rng = np.random.default_rng(11)
    X = rng.normal(size=(300, 2))
    X[rng.uniform(size=X.shape) < 0.15] = np.nan
    y = np.nan_to_num(np.sin(3 * X[:, 0]) + 0.5 * X[:, 1] ** 2)
    model = xgb.XGBRegressor(n_estimators=8, max_depth=5, learning_rate=0.4, random_state=0)
    model.fit(X, y)
    _assert_dict_close(
        TraversalFPI(model).permutation_importance(X, y, metric=MSE()),
        NaiveReference(model).expected_importance_exact(X, y, MSE()),
        ATOL,
    )


# --------------------------------------------------------------------------- #
# Model-type specifics
# --------------------------------------------------------------------------- #
def test_forest_rejects_nan_input():
    from sklearn.ensemble import RandomForestRegressor

    X, y = _make_regression_data()
    model = RandomForestRegressor(n_estimators=10, max_depth=4, random_state=0).fit(X, y)
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        TraversalFPI(model).pdp(X_nan)
    with pytest.raises(ValueError, match="NaN"):
        TraversalFPI(model).permutation_importance(X_nan, y, metric=MSE())
