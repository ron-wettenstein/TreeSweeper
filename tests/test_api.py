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

import fastefpi.api as api
from fastefpi import FastEFPI, MSE, R2, partial_dependence, permutation_importance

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
    algorithm = exp._algorithm
    exp.pdp(X)
    assert exp._algorithm is algorithm  # one construction serves importance + PDP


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
