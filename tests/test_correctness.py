"""Correctness tests: the FastEFPI (GTIL) engine must match the brute-force
NaiveReference exactly (to float tolerance) and agree with scikit-learn on the
randomized path.

Coverage is organized along two orthogonal axes sharing the same test bodies:
  * metric coverage  -- every scoring function, on XGBoost models;
  * model coverage   -- every supported ensemble type (including NaN-containing
    data for the NaN-capable ones), with one task-appropriate metric.

Run with: pytest -q   (or `python -m pytest tests/test_correctness.py`).
"""
from __future__ import annotations

import numpy as np
import pytest
import xgboost as xgb

from treesweeper import (
    AUCROC,
    Accuracy,
    F1,
    FastEFPI,
    LogLoss,
    MAE,
    MSE,
    NaiveReference,
    Precision,
    R2,
    Recall,
)
from treesweeper.reference import SklearnReference  

# Three tolerance groups, one per kind of comparison (see the measured headroom):
#   * NAIVE_ATOL   -- vs our own float64 brute-force oracle. Same predictor, so the only
#                     error is float64 summation order (~1e-15) and the sampled path is
#                     bit-exact under a shared seed. Tight.
#   * SKLEARN_ATOL -- vs a native library's own predictions (our predict vs native, and
#                     our PDP vs sklearn's brute partial_dependence). Floored by float32:
#                     XGBoost accumulates leaves and compares split inputs in float32.
#   * REPEATS_CONVERGENCE_ATOL -- vs sklearn's *randomized* permutation_importance. Two
#                     independent Monte-Carlo estimates (50 permutations, different RNG
#                     streams), so they only agree to sampling noise. Loose by nature.
NAIVE_ATOL = 1e-10
SKLEARN_ATOL = 1e-5
REPEATS_CONVERGENCE_ATOL = 1e-2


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


# Non-identity-link models: the margin goes through exp (log-link objectives) or a
# sigmoid on a regressor, applied at the metric / PDP boundary (TreeEnsemble.link).
def _xgboost_poisson_estimator(binary):
    return xgb.XGBRegressor(
        objective="count:poisson", n_estimators=12, max_depth=4, learning_rate=0.3, random_state=0
    )


def _xgboost_logistic_regression_estimator(binary):
    return xgb.XGBRegressor(
        objective="reg:logistic", n_estimators=12, max_depth=4, learning_rate=0.3, random_state=0
    )


def _lightgbm_gamma_estimator(binary):
    import lightgbm as lgb

    return lgb.LGBMRegressor(objective="gamma", n_estimators=25, max_depth=4, verbose=-1)


def _xgboost_tweedie_estimator(binary):
    return xgb.XGBRegressor(
        objective="reg:tweedie", tweedie_variance_power=1.5,
        n_estimators=12, max_depth=4, learning_rate=0.3, random_state=0,
    )


def _lightgbm_tweedie_estimator(binary):
    import lightgbm as lgb

    return lgb.LGBMRegressor(
        objective="tweedie", tweedie_variance_power=1.5, n_estimators=25, max_depth=4, verbose=-1
    )


def _lightgbm_random_forest_estimator(binary):
    # boosting_type="rf" averages margins and keeps the objective's link on top
    import lightgbm as lgb

    cls = lgb.LGBMClassifier if binary else lgb.LGBMRegressor
    return cls(
        boosting_type="rf", objective="binary" if binary else "poisson",
        n_estimators=25, max_depth=4, subsample=0.8, subsample_freq=1, verbose=-1,
    )


def _hist_gradient_boosting_poisson_estimator(binary):
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(loss="poisson", max_iter=25, max_depth=4)


# Categorical-split models: column CATEGORICAL_FEATURE holds integer category codes and
# is split categorically (never swept); every other feature is numerical and swept.
CATEGORICAL_FEATURE = 1


def _with_categorical_column(X):
    """Bucket column CATEGORICAL_FEATURE into codes 0..7 (NaN kept), so the categories
    carry the signal the targets were built from (non-monotone for the regression)."""
    X = X.copy()
    column = X[:, CATEGORICAL_FEATURE]
    codes = np.digitize(column, [-1.5, -0.8, -0.3, 0.0, 0.3, 0.8, 1.5]).astype(np.float64)
    X[:, CATEGORICAL_FEATURE] = np.where(np.isnan(column), np.nan, codes)
    return X


def _xgboost_categorical_estimator(binary):
    cls = xgb.XGBClassifier if binary else xgb.XGBRegressor
    feature_types = ["c" if f == CATEGORICAL_FEATURE else "q" for f in range(5)]
    return cls(
        n_estimators=12, max_depth=4, learning_rate=0.3, random_state=0,
        enable_categorical=True, feature_types=feature_types,
    )


def _lightgbm_categorical_estimator(binary):
    return _lightgbm_estimator(binary)  # categorical via the fit parameter (_FIT_PARAMS)


def _hist_gradient_boosting_categorical_estimator(binary):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    cls = HistGradientBoostingClassifier if binary else HistGradientBoostingRegressor
    return cls(max_iter=25, max_depth=4, categorical_features=[CATEGORICAL_FEATURE])


_CATEGORICAL_FAMILIES = (
    _xgboost_categorical_estimator,
    _lightgbm_categorical_estimator,
    _hist_gradient_boosting_categorical_estimator,
)
_FIT_PARAMS = {_lightgbm_categorical_estimator: dict(categorical_feature=[CATEGORICAL_FEATURE])}


def _positive_target(y):
    return np.exp(0.5 * y)  # valid for Poisson / gamma / Tweedie objectives


def _zero_inflated_positive_target(y):
    # Tweedie with 1 < power < 2 is compound Poisson-gamma: a point mass at exactly zero
    # plus a positive continuous tail (which the gamma objective cannot fit).
    return np.where(y < 0, 0.0, _positive_target(y))


def _unit_interval_target(y):
    return 1.0 / (1.0 + np.exp(-y))  # valid for reg:logistic


# regression families whose objective restricts the target's range
_TARGET_TRANSFORMS = {
    _xgboost_poisson_estimator: _positive_target,
    _lightgbm_gamma_estimator: _positive_target,
    _xgboost_tweedie_estimator: _zero_inflated_positive_target,
    _lightgbm_tweedie_estimator: _zero_inflated_positive_target,
    _lightgbm_random_forest_estimator: _positive_target,
    _hist_gradient_boosting_poisson_estimator: _positive_target,
    _xgboost_logistic_regression_estimator: _unit_interval_target,
}


def _make_fitted_model(family, binary=False, nan=False):
    """(fitted model, X, y) for a model family on the shared synthetic data."""
    X, y = _make_binary_classification_data(nan=nan) if binary else _make_regression_data(nan=nan)
    if nan:
        assert np.isnan(X).any()
    if not binary and family in _TARGET_TRANSFORMS:
        y = _TARGET_TRANSFORMS[family](y)
    if family in _CATEGORICAL_FAMILIES:
        X = _with_categorical_column(X)
    return family(binary).fit(X, y, **_FIT_PARAMS.get(family, {})), X, y


# (id, family, binary, nan) -- every supported ensemble type and link (identity,
# sigmoid, exp), and categorical splits for every library that has them; NaN-containing
# data only for the NaN-capable families (scikit-learn RF / ExtraTrees reject NaN inputs).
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
    ("xgb-poisson-nan", _xgboost_poisson_estimator, False, True),
    ("xgb-logistic-reg", _xgboost_logistic_regression_estimator, False, False),
    ("lgbm-gamma", _lightgbm_gamma_estimator, False, False),
    ("xgb-tweedie-nan", _xgboost_tweedie_estimator, False, True),
    ("lgbm-tweedie", _lightgbm_tweedie_estimator, False, False),
    ("lgbm-rf-poisson-nan", _lightgbm_random_forest_estimator, False, True),
    ("lgbm-rf-bin", _lightgbm_random_forest_estimator, True, False),
    ("hist-poisson", _hist_gradient_boosting_poisson_estimator, False, False),
    ("xgb-cat-reg-nan", _xgboost_categorical_estimator, False, True),
    ("xgb-cat-bin", _xgboost_categorical_estimator, True, False),
    ("lgbm-cat-reg-nan", _lightgbm_categorical_estimator, False, True),
    ("lgbm-cat-bin", _lightgbm_categorical_estimator, True, False),
    ("hist-cat-reg", _hist_gradient_boosting_categorical_estimator, False, False),
    ("hist-cat-bin", _hist_gradient_boosting_categorical_estimator, True, False),
]


def _to_pytest_params(models):
    return [pytest.param(family, binary, nan, id=i) for i, family, binary, nan in models]


_ALL_MODEL_CASES = _to_pytest_params(_MODELS)
_BINARY_MODEL_CASES = _to_pytest_params([m for m in _MODELS if m[2]])
_CATEGORICAL_MODEL_CASES = _to_pytest_params([m for m in _MODELS if m[1] in _CATEGORICAL_FAMILIES])


# --------------------------------------------------------------------------- #
# Shared check bodies
# --------------------------------------------------------------------------- #
def _assert_dict_close(a: dict, b: dict, atol: float = NAIVE_ATOL):
    assert set(a) == set(b)
    for k in a:
        np.testing.assert_allclose(a[k], b[k], atol=atol, rtol=atol)


def _check_efpi_exact(model, X, y, metric):
    fast = FastEFPI(model, approach="fast").permutation_importance(X, y, metric=metric)
    naive = NaiveReference(model).expected_importance_exact(X, y, metric)
    _assert_dict_close(fast, naive)


def _check_efpi_sampled(model, X, y, metric, seed=12345, reps=8, atol: float = NAIVE_ATOL):
    fast = FastEFPI(model, approach="fast").permutation_importance(
        X, y, metric=metric, repetitions=reps, random_state=seed
    )
    naive = NaiveReference(model).importance_sampled(
        X, y, metric, repetitions=reps, rng=np.random.default_rng(seed)
    )
    _assert_dict_close(fast, naive, atol=atol)


# --------------------------------------------------------------------------- #
# PDP: fast step-function == naive per-unique-value probing, on every model type
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("family,binary,nan", _ALL_MODEL_CASES)
def test_pdp_matches_naive(family, binary, nan):
    model, X, _ = _make_fitted_model(family, binary, nan)
    fpi = FastEFPI(model, approach="fast")
    fast = fpi.pdp(X, centered=True)
    naive = NaiveReference(model).full_pdp(X, centered=True)
    assert set(fast) == set(naive)
    for f, res in fast.items():
        uniq, naive_vals = naive[f]  # uniq ends with NaN when the column has NaNs
        np.testing.assert_allclose(res.evaluate(uniq), naive_vals, atol=NAIVE_ATOL, rtol=NAIVE_ATOL)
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
@pytest.mark.parametrize("metric_cls", [F1, Precision])
def test_efpi_sampled_all_sampled_metrics(metric_cls):
    model, X, y = _make_fitted_model(_xgboost_estimator, binary=True)
    _check_efpi_sampled(model, X, y, metric_cls(), atol=NAIVE_ATOL)


@pytest.mark.parametrize("family,binary,nan", _BINARY_MODEL_CASES)
def test_efpi_sampled_all_model_types(family, binary, nan):
    model, X, y = _make_fitted_model(family, binary, nan)
    _check_efpi_sampled(model, X, y, F1())


# --------------------------------------------------------------------------- #
# scikit-learn cross-check: our exact R^2 EFPI vs sklearn's randomized FPI.
# sklearn samples permutations, so it converges toward our closed form (loose atol).
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "binary,metric_cls,scoring", [(False, R2, "r2"), (True, Accuracy, "accuracy")]
)
def test_sklearn_agreement_exact(binary, metric_cls, scoring):
    # R2 and Accuracy are row-linear, so our EFPI is exact/closed-form (no sampling);
    # sklearn's randomized FPI converges toward it and agrees to a loose atol.
    model, X, y = _make_fitted_model(_xgboost_estimator, binary=binary)
    fast = FastEFPI(model, approach="fast").permutation_importance(X, y, metric=metric_cls())
    skl = SklearnReference.permutation_importance(
        model, X, y, scoring=scoring, n_repeats=50, random_state=0
    )
    fast_arr = np.array([fast[f] for f in sorted(fast)])
    skl_arr = np.array([skl[f] for f in sorted(fast)])
    np.testing.assert_allclose(fast_arr, skl_arr, atol=REPEATS_CONVERGENCE_ATOL)


@pytest.mark.parametrize(
    "metric_cls,scoring", [(F1, "f1"), (Precision, "precision"), (AUCROC, "roc_auc")]
)
def test_sklearn_agreement_sampled(metric_cls, scoring):
    # Our *sampled* FPI path (used for non-row-linear metrics) vs sklearn's randomized
    # permutation_importance. Both draw 50 permutations from independent RNG streams, so
    # they are two Monte Carlo estimates of the same quantity that agree to a loose atol.
    model, X, y = _make_fitted_model(_xgboost_estimator, binary=True)
    fast = FastEFPI(model, approach="fast").permutation_importance(
        X, y, metric=metric_cls(), repetitions=50, random_state=0
    )
    skl = SklearnReference.permutation_importance(
        model, X, y, scoring=scoring, n_repeats=50, random_state=0
    )
    fast_arr = np.array([fast[f] for f in sorted(fast)])
    skl_arr = np.array([skl[f] for f in sorted(fast)])
    np.testing.assert_allclose(fast_arr, skl_arr, atol=REPEATS_CONVERGENCE_ATOL)


# --------------------------------------------------------------------------- #
# scikit-learn cross-check: our full PDP vs sklearn's brute-force partial_dependence,
# probed at every observed feature value, for every supported model type.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("family,binary,nan", _ALL_MODEL_CASES)
def test_sklearn_pdp_agreement(family, binary, nan):
    # Independent PDP cross-check vs sklearn, probed at every observed value per column.
    # method="brute" (in SklearnReference.full_pdp) makes sklearn use our PDP definition
    # rather than its tree-recursion default for forests. The grid is rounded to float32
    # (the precision tree libraries compare inputs at) so values near a split threshold
    # route the same way on both sides. Uncentered to compare absolute levels.
    model, X, _ = _make_fitted_model(family, binary, nan)
    ours = FastEFPI(model, approach="fast").pdp(X, centered=False)
    grids = {}
    for feature in ours:
        column = X[:, feature]
        observed = np.unique(column[~np.isnan(column)]).astype(np.float32).astype(np.float64)
        grids[feature] = np.unique(observed)  # dedupe values that collide after rounding
    assert grids  # the synthetic models always split on several features
    skl = SklearnReference.full_pdp(model, X, grids)
    for feature, grid in grids.items():
        np.testing.assert_allclose(
            ours[feature].evaluate(grid), np.asarray(skl[feature]["average"])[0],
            atol=SKLEARN_ATOL, rtol=SKLEARN_ATOL,
        )


# --------------------------------------------------------------------------- #
# Model-type specifics
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("family", [_lightgbm_estimator, _hist_gradient_boosting_estimator], ids=["lgbm", "hist"])
def test_le_models_use_le_operator(family):
    from treesweeper import load_model

    model, _, _ = _make_fitted_model(family, binary=False)
    assert load_model(model).comparison_op == "<="


@pytest.mark.parametrize("family,binary,nan", _ALL_MODEL_CASES)
def test_predict_matches_native(family, binary, nan):
    # Our loaded / rebuilt model must reproduce the *native* library's own predictions
    # (mean P(class 1) for classifiers), for every supported family and NaN data.
    # This guards input-precision handling -- XGBoost routes splits on float32-cast
    # inputs, so `prepare_input` rounds to match (a float64 compare would flip
    # boundary rows to different leaves) -- the additive standardization of the
    # averaging forests (RandomForest / ExtraTrees / LightGBM rf), and the link
    # (exp for log-link objectives, sigmoid for reg:logistic).
    model, X, _ = _make_fitted_model(family, binary, nan)
    native = model.predict_proba(X)[:, 1] if binary else model.predict(X)
    np.testing.assert_allclose(
        FastEFPI(model, approach="fast").predict(X), native, atol=SKLEARN_ATOL, rtol=SKLEARN_ATOL
    )


@pytest.mark.parametrize(
    "family",
    [
        _xgboost_poisson_estimator,
        _xgboost_tweedie_estimator,
        _lightgbm_gamma_estimator,
        _lightgbm_tweedie_estimator,
        _lightgbm_random_forest_estimator,
        _hist_gradient_boosting_poisson_estimator,
    ],
    ids=["xgb-poisson", "xgb-tweedie", "lgbm-gamma", "lgbm-tweedie", "lgbm-rf-poisson", "hist-poisson"],
)
def test_log_link_objectives_load_exp_link(family):
    # Log-link objectives must be scored through exp(margin). The model-matrix tests above
    # check the numbers; this pins that each objective actually takes the exp path.
    from treesweeper import load_model

    model, _, _ = _make_fitted_model(family, binary=False)
    assert load_model(model).link == "exp"


@pytest.mark.parametrize(
    "library,params,target,match",
    [
        pytest.param("xgb", dict(objective="binary:hinge"), "binary", "hinge", id="xgb-hinge"),
        pytest.param("xgb", dict(objective="binary:logitraw"), "binary", "logitraw", id="xgb-logitraw"),
        pytest.param("lgbm", dict(sigmoid=2.0), "binary", "sigmoid_alpha", id="lgbm-sigmoid-scale"),
        pytest.param("lgbm", dict(objective="cross_entropy_lambda"), "unit", "logarithm_one_plus_exp", id="lgbm-xentlambda"),
        pytest.param("lgbm", dict(reg_sqrt=True), "positive", "signed_square", id="lgbm-reg-sqrt"),
    ],
)
def test_unsupported_output_transform_rejected(library, params, target, match):
    # Output transforms other than identity / sigmoid / exp must fail at load, not be
    # silently scored on the wrong (margin) scale.
    from treesweeper import load_model

    binary = target == "binary"
    if library == "xgb":
        cls = xgb.XGBClassifier if binary else xgb.XGBRegressor
    else:
        import lightgbm as lgb

        cls = lgb.LGBMClassifier if binary else lgb.LGBMRegressor
        params = dict(params, verbose=-1)
    X, y = _make_binary_classification_data() if binary else _make_regression_data()
    if target == "unit":
        y = _unit_interval_target(y)
    elif target == "positive":
        y = _positive_target(y)
    with pytest.raises(NotImplementedError, match=match):
        load_model(cls(n_estimators=3, max_depth=2, **params).fit(X, y))


@pytest.mark.parametrize("family,binary,nan", _CATEGORICAL_MODEL_CASES)
def test_categorical_features_not_swept(family, binary, nan):
    # Categorical splits are parsed and routed like the native model (the matrix tests
    # above check the numbers). The categorical feature has no order to sweep, so it is
    # absent from the results, while every numerical feature is still explained.
    from treesweeper import load_model

    model, X, y = _make_fitted_model(family, binary, nan)
    ensemble = load_model(model)
    assert any(tree.is_categorical.any() for tree in ensemble.trees)
    assert ensemble.categorical_features == [CATEGORICAL_FEATURE]
    swept = ensemble.numerical_features
    assert swept and CATEGORICAL_FEATURE not in swept
    explainer = FastEFPI(model, approach="fast")
    assert sorted(explainer.pdp(X)) == swept
    assert sorted(explainer.permutation_importance(X, y)) == swept


@pytest.mark.parametrize("family,binary", [(_random_forest_estimator, False), (_extra_trees_estimator, True)], ids=["rf-reg", "et-bin"])
def test_forest_rejects_nan_input(family, binary):
    model, X, y = _make_fitted_model(family, binary=binary)
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        FastEFPI(model, approach="fast").pdp(X_nan)
    with pytest.raises(ValueError, match="NaN"):
        FastEFPI(model, approach="fast").permutation_importance(X_nan, y, metric=MSE())
