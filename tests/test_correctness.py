"""Correctness tests: FastFPI must match the brute-force NaiveReference exactly
(to float tolerance) and agree with scikit-learn on the randomized path.

Coverage is organized along two orthogonal axes sharing the same test bodies:
  * metric coverage  -- every scoring function, on XGBoost models;
  * model coverage   -- every supported ensemble type (including NaN-containing
    data for the NaN-capable ones), with one task-appropriate metric.

Run with: pytest -q   (or `python tests/test_correctness.py` for a quick check).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import xgboost as xgb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastfpi import (  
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
from fastfpi.reference import SklearnReference  

ATOL = 1e-4
RTOL = 1e-4


# --------------------------------------------------------------------------- #
# Data and model makers
# --------------------------------------------------------------------------- #
def _make_regression_data(seed=4, n=400, d=5, nan=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    if nan:
        X[rng.uniform(size=X.shape) < 0.15] = np.nan
    # signal designed to force repeated/nested splits on the same feature
    y = np.nan_to_num(
        np.sin(2 * X[:, 0]) + 0.5 * X[:, 1] ** 2 - X[:, 2] * (X[:, 0] > 0) + 0.3 * X[:, 3]
    )
    return X, y


def _make_binary_classification_data(seed=5, n=400, d=5, nan=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    if nan:
        X[rng.uniform(size=X.shape) < 0.15] = np.nan
    logit = np.nan_to_num(1.5 * X[:, 0] - X[:, 1] + 0.8 * X[:, 0] * X[:, 2])
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y


def _xgboost_estimator(binary):
    cls = xgb.XGBClassifier if binary else xgb.XGBRegressor
    return cls(n_estimators=12, max_depth=4, learning_rate=0.3, random_state=0)


def _lightgbm_estimator(binary):
    import lightgbm as lgb

    cls = lgb.LGBMClassifier if binary else lgb.LGBMRegressor
    return cls(n_estimators=25, max_depth=4, verbose=-1)


def _hist_gradient_boosting_estimator(binary):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    cls = HistGradientBoostingClassifier if binary else HistGradientBoostingRegressor
    return cls(max_iter=25, max_depth=4)


def _random_forest_estimator(binary):
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    cls = RandomForestClassifier if binary else RandomForestRegressor
    return cls(n_estimators=15, max_depth=4, random_state=0)


def _extra_trees_estimator(binary):
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

    cls = ExtraTreesClassifier if binary else ExtraTreesRegressor
    return cls(n_estimators=15, max_depth=4, random_state=0)


def _make_fitted_model(family, binary=False, nan=False):
    """(fitted model, X, y) for a model family on the shared synthetic data."""
    X, y = _make_binary_classification_data(nan=nan) if binary else _make_regression_data(nan=nan)
    if nan:
        assert np.isnan(X).any()
    return family(binary).fit(X, y), X, y


# (id, family, binary, nan) -- every supported ensemble type; NaN-containing
# data only for the NaN-capable families (RF / ExtraTrees reject NaN inputs).
_MODELS = [
    ("xgb-reg", _xgboost_estimator, False, False),
    ("xgb-bin", _xgboost_estimator, True, False),
    ("xgb-reg-nan", _xgboost_estimator, False, True),
    ("xgb-bin-nan", _xgboost_estimator, True, True),
    ("lgbm-reg", _lightgbm_estimator, False, False),
    ("lgbm-bin", _lightgbm_estimator, True, False),
    ("hist-reg", _hist_gradient_boosting_estimator, False, False),
    ("hist-bin", _hist_gradient_boosting_estimator, True, False),
    ("rf-reg", _random_forest_estimator, False, False),
    ("rf-bin", _random_forest_estimator, True, False),
    ("et-reg", _extra_trees_estimator, False, False),
    ("et-bin", _extra_trees_estimator, True, False),
]


def _to_pytest_params(models):
    return [pytest.param(family, binary, nan, id=i) for i, family, binary, nan in models]


_ALL_MODEL_CASES = _to_pytest_params(_MODELS)
_BINARY_MODEL_CASES = _to_pytest_params([m for m in _MODELS if m[2]])


# --------------------------------------------------------------------------- #
# Shared check bodies
# --------------------------------------------------------------------------- #
def _assert_dict_close(a: dict, b: dict):
    assert set(a) == set(b)
    for k in a:
        np.testing.assert_allclose(a[k], b[k], atol=ATOL, rtol=RTOL)


def _check_efpi_exact(model, X, y, metric):
    fast = FastFPI(model).permutation_importance(X, y, metric=metric)
    naive = NaiveReference(model).expected_importance_exact(X, y, metric)
    _assert_dict_close(fast, naive)


def _check_efpi_sampled(model, X, y, metric, seed=12345, reps=8):
    fast = FastFPI(model).permutation_importance(
        X, y, metric=metric, repetitions=reps, random_state=seed
    )
    naive = NaiveReference(model).importance_sampled(
        X, y, metric, repetitions=reps, rng=np.random.default_rng(seed)
    )
    _assert_dict_close(fast, naive)


# --------------------------------------------------------------------------- #
# PDP: fast step-function == naive per-unique-value probing, on every model type
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("family,binary,nan", _ALL_MODEL_CASES)
def test_pdp_matches_naive(family, binary, nan):
    model, X, _ = _make_fitted_model(family, binary, nan)
    fpi = FastFPI(model)
    fast = fpi.pdp(X, centered=True)
    naive = NaiveReference(model).full_pdp(X, centered=True)
    assert set(fast) == set(naive)
    for f, res in fast.items():
        uniq, naive_vals = naive[f]  # uniq ends with NaN when the column has NaNs
        np.testing.assert_allclose(res.evaluate(uniq), naive_vals, atol=ATOL, rtol=RTOL)
        # NaN section present exactly for NaN-capable models
        if fpi.ensemble.supports_nan:
            assert res.nan_value is not None
        else:
            assert res.nan_value is None and np.isnan(res.evaluate(np.nan))


# --------------------------------------------------------------------------- #
# Exact (row-separable) EFPI: every exact metric, then every model type
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "metric_cls,binary",
    [(MSE, False), (MAE, False), (R2, False), (LogLoss, True), (Accuracy, True), (Recall, True)],
)
def test_efpi_exact_all_exact_metrics(metric_cls, binary):
    model, X, y = _make_fitted_model(_xgboost_estimator, binary=binary)
    _check_efpi_exact(model, X, y, metric_cls())


@pytest.mark.parametrize("family,binary,nan", _ALL_MODEL_CASES)
def test_efpi_exact_all_model_types(family, binary, nan):
    model, X, y = _make_fitted_model(family, binary, nan)
    _check_efpi_exact(model, X, y, LogLoss() if binary else MSE())


# --------------------------------------------------------------------------- #
# Sampled EFPI (non-separable metrics) -- exact match under a shared seed
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("metric_cls", [F1, Precision, AUCROC])
def test_efpi_sampled_all_sampled_metrics(metric_cls):
    model, X, y = _make_fitted_model(_xgboost_estimator, binary=True)
    _check_efpi_sampled(model, X, y, metric_cls())


@pytest.mark.parametrize("family,binary,nan", _BINARY_MODEL_CASES)
def test_efpi_sampled_all_model_types(family, binary, nan):
    model, X, y = _make_fitted_model(family, binary, nan)
    _check_efpi_sampled(model, X, y, F1())


# --------------------------------------------------------------------------- #
# scikit-learn cross-check: our exact R^2 EFPI vs sklearn's randomized FPI.
# sklearn samples permutations, so it converges toward our closed form (loose atol).
# --------------------------------------------------------------------------- #
def test_sklearn_agreement_regression():
    model, X, y = _make_fitted_model(_xgboost_estimator, binary=False)
    fast = FastFPI(model).permutation_importance(X, y, metric=R2())  # exact, no sampling
    skl = SklearnReference.permutation_importance(
        model, X, y, scoring="r2", n_repeats=50, random_state=0
    )
    fast_arr = np.array([fast[f] for f in sorted(fast)])
    skl_arr = np.array([skl[f] for f in sorted(fast)])
    np.testing.assert_allclose(fast_arr, skl_arr, atol=2e-2)


# --------------------------------------------------------------------------- #
# Model-type specifics
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("family", [_lightgbm_estimator, _hist_gradient_boosting_estimator], ids=["lgbm", "hist"])
def test_le_models_use_le_operator(family):
    from fastfpi import load_model

    model, _, _ = _make_fitted_model(family, binary=False)
    assert load_model(model).comparison_op == "<="


@pytest.mark.parametrize("family,binary,nan", _ALL_MODEL_CASES)
def test_predict_matches_native(family, binary, nan):
    # Our loaded / rebuilt model must reproduce the *native* library's own predictions
    # (mean P(class 1) for classifiers), for every supported family and NaN data.
    # This guards input-precision handling -- XGBoost routes splits on float32-cast
    # inputs, so `prepare_input` rounds to match (a float64 compare would flip
    # boundary rows to different leaves) -- and the additive standardization of the
    # averaging forests (RandomForest / ExtraTrees).
    model, X, _ = _make_fitted_model(family, binary, nan)
    native = model.predict_proba(X)[:, 1] if binary else model.predict(X)
    np.testing.assert_allclose(FastFPI(model).predict(X), native, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("family,binary", [(_random_forest_estimator, False), (_extra_trees_estimator, True)], ids=["rf-reg", "et-bin"])
def test_forest_rejects_nan_input(family, binary):
    model, X, y = _make_fitted_model(family, binary=binary)
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        FastFPI(model).pdp(X_nan)
    with pytest.raises(ValueError, match="NaN"):
        FastFPI(model).permutation_importance(X_nan, y, metric=MSE())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
