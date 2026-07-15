"""Shared benchmarking utilities: timing, model training, correctness, and the
cost-counting estimator for the (infeasible-at-scale) brute-force baseline.

The exact brute-force EFPI does exactly ``n * F`` full-model batch predictions plus
``n * F`` metric evaluations (one prediction per replacement value, per feature). At
large ``n`` that is ``O(n^2)`` predictions and cannot be run. We therefore *measure*
the cost of a single full prediction on the real ``n x F`` data and a single metric
evaluation, and multiply by the exact operation count:

    naive_time  ~=  n * F * (t_predict + t_metric)

Only the essential work is counted (predictions + metric), so the estimate is a
*lower bound* on the true brute-force time and the reported speedups are conservative.
On small datasets where the full brute force is runnable we check the estimate against
the measured time (see ``run_datasets.py``).
"""
from __future__ import annotations

import platform
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from fastefpi import FastEFPI, MSE, LogLoss, NaiveReference
from fastefpi.scoring import ScoringFunction


def best_of(fn: Callable[[], object], repeats: int = 1) -> float:
    """Best (min) wall-clock time over ``repeats`` runs, in seconds."""
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def machine_spec() -> str:
    return f"{platform.processor() or platform.machine()} | {platform.system()} {platform.release()} | Python {platform.python_version()}"


def train_xgb(X, y, task: str, n_estimators: int, max_depth: int, seed: int = 0):
    import xgboost as xgb

    common = dict(n_estimators=n_estimators, max_depth=max_depth,
                  learning_rate=0.3, random_state=seed, n_jobs=-1, tree_method="hist")
    model = (xgb.XGBClassifier(**common) if task == "binary" else xgb.XGBRegressor(**common))
    return model.fit(X, y)


def train_lgb(X, y, task: str, n_estimators: int, max_depth: int, seed: int = 0):
    """LightGBM. Grows leaf-wise, so tree complexity is set by ``num_leaves`` rather
    than ``max_depth``; we tie ``num_leaves`` to the depth (``2**depth - 1``, clamped
    to LightGBM's 131072 max) so depth actually drives the node count K."""
    import lightgbm as lgb

    num_leaves = min(2 ** max_depth - 1, 131072)
    common = dict(n_estimators=n_estimators, max_depth=max_depth, num_leaves=num_leaves,
                  min_child_samples=5, learning_rate=0.3, random_state=seed,
                  n_jobs=-1, verbose=-1)
    model = (lgb.LGBMClassifier(**common) if task == "binary" else lgb.LGBMRegressor(**common))
    return model.fit(X, y)


def default_metric(task: str) -> ScoringFunction:
    return LogLoss() if task == "binary" else MSE()


@dataclass
class BenchRow:
    name: str
    task: str
    n: int
    n_features: int
    n_trees: int
    max_depth: int
    fast_seconds: float
    naive_seconds: float          # measured or estimated
    naive_estimated: bool         # True => extrapolated via cost counting
    speedup: float
    max_abs_error: float          # vs full brute force (nan if not computed)
    sklearn_fpi_seconds: float = float("nan")  # one sklearn permutation_importance, n_repeats=1 (nan if skipped)


def time_fast(model, X, y, metric: ScoringFunction, repeats: int = 1,
              approach: str = "fast") -> tuple[float, dict]:
    fpi = FastEFPI(model, approach=approach)
    warmup_n = min(len(X), 10_000)
    fpi.permutation_importance(X[:warmup_n], y[:warmup_n], metric=metric)   # warmup: builds/caches float64 model
    seconds = best_of(lambda: fpi.permutation_importance(X, y, metric=metric), repeats)
    return seconds, fpi.permutation_importance(X, y, metric=metric)


def sklearn_scoring(task: str) -> str:
    """scikit-learn scoring string matching ``default_metric`` (MSE / LogLoss)."""
    return "neg_log_loss" if task == "binary" else "neg_mean_squared_error"


def time_sklearn_fpi_seconds(model, X, y, task: str, repeats: int = 1) -> float:
    """Wall-clock seconds for ONE scikit-learn ``permutation_importance`` with
    ``n_repeats=1`` -- a baseline score plus a single permuted re-score per feature
    (``F + 1`` full-model predictions total). This is the vanilla sklearn feature
    importance a practitioner would run; we time exactly one repetition so it is
    directly comparable to a single ``FastEFPI.permutation_importance`` pass.

    Best of ``repeats`` timings (default 1: measured once, since on the larger
    datasets this baseline is slow and we only need its order of magnitude)."""
    from fastefpi import SklearnReference

    scoring = sklearn_scoring(task)
    return best_of(
        lambda: SklearnReference.permutation_importance(
            model, X, y, scoring=scoring, n_repeats=1, random_state=0
        ),
        repeats,
    )


def estimate_naive_seconds(model, X, y, metric: ScoringFunction, repeats: int = 5) -> float:
    """Cost-counting lower-bound estimate of the brute-force time (see module docstring).
    Times one full prediction on the real n x F data and one metric evaluation."""
    ref = NaiveReference(model)
    n, n_features = X.shape
    n_active = len(ref._features())          # only features with splits are permuted
    ref._predict(X[:min(n, 10_000)])         # warmup / cache
    t_predict = best_of(lambda: ref._predict(X), repeats)
    preds = ref._predict(X)
    t_metric = best_of(lambda: metric(y, preds), repeats)
    return n * n_active * (t_predict + t_metric)


def run_full_naive(model, X, y, metric: ScoringFunction) -> tuple[float, dict]:
    """Actually run the exact brute force (feasible only for small n). Returns
    (seconds, importance dict)."""
    ref = NaiveReference(model)
    start = time.perf_counter()
    importance = ref.expected_importance_exact(X, y, metric)
    return time.perf_counter() - start, importance


def max_abs_error(a: dict, b: dict) -> float:
    keys = sorted(set(a) & set(b))
    if not keys:
        return float("nan")
    return float(max(abs(a[k] - b[k]) for k in keys))
