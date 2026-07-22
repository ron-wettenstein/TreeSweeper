"""Shared benchmarking utilities: timing, model training, correctness, and the
cost-counting estimator for the (infeasible-at-scale) brute-force EFPI baseline.

The exact brute-force EFPI does exactly ``n * F_active`` full-model batch predictions
plus ``n * F_active`` metric evaluations -- one prediction per replacement value
(``n`` of them) per feature that actually appears in a split (``F_active`` of them).
At large ``n`` that is ``O(n^2)`` predictions and cannot be run. We therefore *measure*
the cost of a single full prediction on the real ``n x F`` data and a single metric
evaluation, and multiply by the exact operation count:

    naive_time  ~=  n * F_active * (t_predict + t_metric)

Only the essential work is counted (predictions + metric) and ``t_predict`` /
``t_metric`` are best-of times, so the estimate is a *lower bound* on the true
brute-force time and the reported speedups are conservative. On the datasets where
the full brute force is actually run (breast_cancer always; california with
``--run_slow_naive_approaches``) we validate the estimate against the measured time --
see the appendix summary printed by ``run_benchmarks.py``.
"""
from __future__ import annotations

import platform
import time
from typing import Callable, NamedTuple, Optional

import numpy as np
import pandas as pd

from treesweeper import (
    MSE, Accuracy, Correlation, F1, FastEFPI, LogLoss, NaiveReference, R2,
)
from treesweeper.scoring import ScoringFunction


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

    # n_jobs=1 (not -1): XGBoost's n_jobs also controls predict, and every treesweeper
    # engine (GTIL, numba path_sweep) predicts single-threaded, so multi-threaded
    # XGBoost/sklearn predicts would be an apples-to-oranges speed comparison.
    common = dict(n_estimators=n_estimators, max_depth=max_depth,
                  learning_rate=0.3, random_state=seed, n_jobs=1, tree_method="hist")
    model = (xgb.XGBClassifier(**common) if task == "binary" else xgb.XGBRegressor(**common))
    return model.fit(X, y)


def train_lgb(X, y, task: str, n_estimators: int, max_depth: int, seed: int = 0,
              num_leaves: Optional[int] = None):
    """LightGBM. Grows leaf-wise, so tree complexity is set by ``num_leaves`` rather
    than ``max_depth``. ``num_leaves`` (clamped to LightGBM's 131072 max):
      * ``None`` (default) -> ``2**depth - 1``, i.e. tie the leaf budget to the depth
        (a full depth-``d`` tree), so depth drives the node count K;
      * an explicit int -> a fixed leaf budget regardless of depth (e.g. 100), so the
        tree can grow deeper without adding leaves once the budget is hit.
    Either way ``max_depth`` still hard-caps how deep any path can go."""
    import lightgbm as lgb

    leaf_budget = 2 ** max_depth - 1 if num_leaves is None else num_leaves
    leaf_budget = min(leaf_budget, 131072)
    common = dict(n_estimators=n_estimators, max_depth=max_depth, num_leaves=leaf_budget,
                  min_child_samples=5, learning_rate=0.3, random_state=seed,
                  n_jobs=-1, verbose=-1)
    model = (lgb.LGBMClassifier(**common) if task == "binary" else lgb.LGBMRegressor(**common))
    return model.fit(X, y)


def default_metric(task: str) -> ScoringFunction:
    return LogLoss() if task == "binary" else MSE()


def exact_efpi_metric(task: str) -> ScoringFunction:
    """Metric for the exact-EFPI table: Accuracy (classification) / R2 (regression) --
    both row-linear, so they admit the closed-form exact path."""
    return Accuracy() if task == "binary" else R2()


def sampled_fpi_metric(task: str) -> ScoringFunction:
    """Metric for the 5-repeat sampled-FPI table: F1 (classification) / Pearson
    correlation (regression) -- both non-row-linear, so they need the sampled path."""
    return F1() if task == "binary" else Correlation()


def pearson_scorer(y_true, y_pred) -> float:
    """Pearson r, for use as a plain custom scikit-learn scorer (no built-in scorer
    *string* exists for this -- ``get_scorer_names()`` has no correlation entry)."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    if np.std(y_true) == 0 or np.std(y_pred) == 0:
        return 0.0
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def sklearn_fpi_scoring(task: str):
    """scikit-learn ``permutation_importance`` ``scoring=`` value matching
    ``sampled_fpi_metric``: the ``"f1"`` string for classification, a
    ``make_scorer(pearson_scorer)`` for regression."""
    if task == "binary":
        return "f1"
    from sklearn.metrics import make_scorer

    return make_scorer(pearson_scorer)


def to_feature_frame(X: np.ndarray) -> pd.DataFrame:
    """Wrap ``X`` as a DataFrame with columns ``f0..f{F-1}`` -- XGBoost's own default
    feature-naming convention, so a DataFrame-trained model dumps identical
    split-feature ids as an ndarray-trained one. This lets one XGBoost model (trained
    here) serve treesweeper, scikit-learn, *and* woodelf (which keys its threshold grid
    off ``data.columns``) without training three separate copies."""
    return pd.DataFrame(np.asarray(X), columns=[f"f{i}" for i in range(X.shape[1])])


def time_fast(model, X, y, metric: ScoringFunction, approach: str = "fast",
              repetitions: Optional[int] = None, random_state=None) -> tuple[float, dict]:
    """Warm up (compile/cache, capped to 10K rows), then time ONE
    ``permutation_importance`` call on the full data -- no repeat-and-take-best."""
    fpi = FastEFPI(model, approach=approach)
    warmup_n = min(len(X), 10_000)
    fpi.permutation_importance(X[:warmup_n], y[:warmup_n], metric=metric,
                                repetitions=repetitions, random_state=random_state)
    start = time.perf_counter()
    importance = fpi.permutation_importance(X, y, metric=metric, repetitions=repetitions,
                                             random_state=random_state)
    return time.perf_counter() - start, importance


def time_pdp(model, X, approach: str = "fast") -> tuple[float, dict]:
    """Warm up (capped to 10K rows), then time ONE full-resolution ``.pdp(X)`` call."""
    fpi = FastEFPI(model, approach=approach)
    warmup_n = min(len(X), 10_000)
    fpi.pdp(X[:warmup_n])
    start = time.perf_counter()
    result = fpi.pdp(X)
    return time.perf_counter() - start, result


class NaiveEstimate(NamedTuple):
    """Cost-counting lower-bound breakdown of the brute-force EFPI time
    (see the module docstring). ``seconds == n * n_active * (t_predict + t_metric)``;
    the components are kept so the appendix can report where the estimate comes from."""
    seconds: float
    t_predict: float   # one full-data predict on the real n x F data, best-of
    t_metric: float    # one metric evaluation, best-of
    n: int
    n_active: int      # F_active: features that actually appear in a split


def estimate_naive_seconds(model, X, y, metric: ScoringFunction, repeats: int = 5) -> NaiveEstimate:
    """Cost-counting lower-bound estimate of the brute-force EFPI time (see module
    docstring). Times one full prediction on the real n x F data and one metric
    evaluation, and returns the full breakdown."""
    ref = NaiveReference(model)
    n, _n_features = X.shape
    n_active = len(ref._features())          # only features with splits are permuted
    ref._predict(X[:min(n, 10_000)])         # warmup / cache
    t_predict = best_of(lambda: ref._predict(X), repeats)
    preds = ref._predict(X)
    t_metric = best_of(lambda: metric(y, preds), repeats)
    return NaiveEstimate(
        seconds=n * n_active * (t_predict + t_metric),
        t_predict=t_predict, t_metric=t_metric, n=n, n_active=n_active,
    )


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
