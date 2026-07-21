"""Public API surface: the FastEFPI explainer, auto-selection, and functional wrappers.

Correctness of the numbers lives in test_correctness / test_engines; here we pin the API
behavior: approach validation, lazy auto-selection from model+data size, engine reuse
across tasks, the numba nudge, and the functional one-shot calls.
"""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest
import xgboost as xgb

import treesweeper.api as api
from treesweeper import FastEFPI, MSE, R2, partial_dependence, permutation_importance

_HAS_NUMBA = importlib.util.find_spec("numba") is not None


def _model(n=400):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 5))
    y = np.sin(X[:, 0]) + X[:, 1] ** 2 - X[:, 2]
    return xgb.XGBRegressor(n_estimators=12, max_depth=4, random_state=0).fit(X, y), X, y


def test_auto_small_uses_fast():
    model, X, y = _model()  # small n, few trees -> compile step would dominate
    exp = FastEFPI(model)
    exp.permutation_importance(X, y, metric=MSE())
    assert exp.approach_used == "fast"


def test_unknown_approach_raises_before_parse():
    with pytest.raises(ValueError, match="Unknown approach"):
        FastEFPI(object(), approach="nope")  # object() never gets parsed


def test_explicit_fast_approach():
    model, X, _ = _model()
    exp = FastEFPI(model, approach="fast")
    exp.predict(X)
    assert exp.approach_used == "fast"


def test_functional_matches_class():
    model, X, y = _model()
    functional = permutation_importance(model, X, y, approach="fast", metric=R2())
    method = FastEFPI(model, approach="fast").permutation_importance(X, y, metric=R2())
    assert set(functional) == set(method)
    for k in functional:
        assert abs(functional[k] - method[k]) < 1e-12
    # partial_dependence wrapper returns the same feature set as the method
    assert set(partial_dependence(model, X, approach="fast")) == set(method)


def test_engine_reused_across_tasks():
    model, X, y = _model()
    exp = FastEFPI(model, approach="fast")
    exp.permutation_importance(X, y, metric=MSE())
    algorithm = exp._algorithms["fast"]
    exp.pdp(X)
    assert exp._algorithms["fast"] is algorithm  # one construction serves importance + PDP


def test_auto_prints_numba_hint_when_missing(monkeypatch, capsys):
    monkeypatch.setattr(api, "_numba_available", lambda: False)
    api._numba_hint_shown = False  # reset the once-per-process guard for the test
    model, X, y = _model(n=api.AUTO_SMALL_ROWS + 100)  # non-tiny by row count
    exp = FastEFPI(model, approach="auto")
    exp.permutation_importance(X, y, metric=MSE())
    assert exp.approach_used == "fast"
    assert "numba" in capsys.readouterr().out


@pytest.mark.skipif(not _HAS_NUMBA, reason="path_sweep needs numba")
def test_auto_large_uses_path_sweep():
    model, X, y = _model(n=api.AUTO_SMALL_ROWS + 500)  # non-tiny -> compiled engine
    exp = FastEFPI(model, approach="auto")
    exp.permutation_importance(X, y, metric=MSE())
    assert exp.approach_used == "path_sweep"


@pytest.mark.skipif(not _HAS_NUMBA, reason="path_sweep needs numba")
def test_auto_reselects_engine_per_call_data_size():
    # "auto" decides per call from that call's row count; the model is parsed once and
    # each engine is constructed at most once, shared across the switches.
    model, X, y = _model()
    exp = FastEFPI(model, approach="auto")
    exp.permutation_importance(X, y, metric=MSE())
    assert exp.approach_used == "fast"

    X_large = np.repeat(X, api.AUTO_SMALL_ROWS // len(X) + 1, axis=0)  # past the threshold
    exp.predict(X_large)
    assert exp.approach_used == "path_sweep"
    exp.predict(X)  # back below the threshold: the cached fast engine is reused
    assert exp.approach_used == "fast"

    assert set(exp._algorithms) == {"fast", "path_sweep"}
    fast_engine, sweep_engine = exp._algorithms["fast"], exp._algorithms["path_sweep"]
    assert fast_engine.ensemble is sweep_engine.ensemble  # one shared model parse


# --------------------------------------------------------------------------- #
# Input validation: y shape
# --------------------------------------------------------------------------- #
def test_column_vector_y_matches_flat_y():
    # (n, 1) labels used to broadcast against (n,) predictions to an (n, n) matrix
    # inside every metric -- silently wrong importances. Now flattened up front.
    model, X, y = _model()
    flat = FastEFPI(model, approach="fast").permutation_importance(X, y, metric=MSE())
    column = FastEFPI(model, approach="fast").permutation_importance(
        X, y.reshape(-1, 1), metric=MSE()
    )
    assert flat == column


def test_y_length_mismatch_raises():
    model, X, y = _model()
    with pytest.raises(ValueError, match="rows"):
        FastEFPI(model, approach="fast").permutation_importance(X, y[:-10], metric=MSE())


def test_y_wide_2d_raises():
    model, X, y = _model()
    with pytest.raises(ValueError, match="1-D"):
        FastEFPI(model, approach="fast").permutation_importance(
            X, np.column_stack([y, y]), metric=MSE()
        )


# --------------------------------------------------------------------------- #
# PDP features= subset actually skips the sweep on the fast engine
# --------------------------------------------------------------------------- #
def test_pdp_features_subset_fast_engine():
    model, X, _ = _model()
    exp = FastEFPI(model, approach="fast")
    full = exp.pdp(X)
    subset = exp.pdp(X, features=[0, 2])
    assert set(subset) == {0, 2}
    for feature in subset:
        np.testing.assert_array_equal(subset[feature].values, full[feature].values)
        np.testing.assert_array_equal(subset[feature].thresholds, full[feature].thresholds)
