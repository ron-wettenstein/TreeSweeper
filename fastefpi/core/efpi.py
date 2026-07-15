"""Engine-agnostic expected-feature-permutation-importance (EFPI) consumers.

Both functions take an ``algo`` -- any :class:`fastefpi.algorithms.base.EFPIAlgorithm`
-- and read its split-prediction stream; they contain no engine-specific logic, so
every algorithm shares one exact path and one sampled path (and stays bit-for-bit with
the others under a shared seed). An engine may still *override* these on its own class
when it has a faster specialization (e.g. PathSweep's fused numba kernels); these remain
the correctness reference and the fallback for metrics without a specialization.

``efpi_exact`` streams per interval (O(n) working memory, empty intervals skipped) and is
valid for any row-linear metric: the interval-count-weighted mean of the per-interval
metric equals the closed-form expectation because such a metric is affine in a sum of
per-row terms. ``efpi_sampled`` is the estimator for non-row-linear metrics (F1, AUCROC,
Precision): it stacks each feature's interval matrix once and gathers permuted columns.
"""
from __future__ import annotations

import numpy as np

from fastefpi.scoring import ScoringFunction
from fastefpi.core.result_types import bin_ids, interval_counts, to_prediction


def efpi_exact(algo, X: np.ndarray, y: np.ndarray, metric: ScoringFunction) -> dict[int, float]:
    """Exact closed-form EFPI for a row-linear ``metric`` (no sampling).

    ``E_f[score] = sum_intervals (rows_in_interval / n) * metric(y, pred@interval)``,
    streamed straight off ``algo.iter_split_predictions`` so only one interval's
    predictions are ever held at once. Empty intervals contribute exactly 0 and skip the
    metric call."""
    baseline_score = metric(y, algo.predict(X))
    n_rows = X.shape[0]
    expected_score: dict[int, float] = {}
    interval_row_counts = np.empty(0, dtype=np.intp)
    for split_pred in algo.iter_split_predictions(X, progress_desc="EFPI (exact)"):
        if split_pred.feature not in expected_score:  # first interval of a new feature
            expected_score[split_pred.feature] = 0.0
            thresholds = algo.ensemble.distinct_thresholds(split_pred.feature)
            interval_row_counts = interval_counts(
                X, split_pred.feature, thresholds, algo.ensemble.searchsorted_side
            )
        row_count = interval_row_counts[split_pred.interval_index]
        if row_count:  # empty intervals contribute exactly 0 -> skip the metric
            interval_pred = to_prediction(split_pred.predictions, algo.is_classifier)
            expected_score[split_pred.feature] += metric(y, interval_pred) * row_count / n_rows
    return {
        feature: metric.signed_importance(score - baseline_score)
        for feature, score in expected_score.items()
    }


def efpi_sampled(
    algo,
    X: np.ndarray,
    y: np.ndarray,
    metric: ScoringFunction,
    repetitions: int,
    rng,
    batch_size: int | None = None,
) -> dict[int, float]:
    """Sampled EFPI estimator for a non-row-linear ``metric``.

    Per feature: bin the column once, draw ``repetitions`` permutations, and gather the
    permuted interval predictions (permuting a column == permuting its bin ids). The
    per-feature draw sequence is fixed by the feature order of
    ``algo.matrix_per_feature`` and ``rng``, so every engine matches ``NaiveReference``
    (and each other) bit-for-bit under a shared seed.

    ``batch_size`` processes the repetitions in batches of that size (default: all at
    once), capping the permutation/gather buffers at O(batch_size * n). Results are
    identical for every batch size: the permutations are drawn in the same rng order
    and each repetition's score is accumulated in the same sequence."""
    baseline_score = metric(y, algo.predict(X))
    n_rows = X.shape[0]
    batch = repetitions if batch_size is None else min(batch_size, repetitions)
    importance: dict[int, float] = {}
    for feature, thresholds, interval_preds in algo.matrix_per_feature(
        X, progress_desc="EFPI (sampled)"
    ):
        row_bins = bin_ids(X[:, feature], thresholds, algo.ensemble.searchsorted_side)
        score_sum = 0.0
        for batch_start in range(0, repetitions, batch):
            batch_reps = min(batch, repetitions - batch_start)
            perms = np.empty((batch_reps, n_rows), dtype=np.intp)
            for rep in range(batch_reps):
                perms[rep] = rng.permutation(n_rows)
            permuted_bins = row_bins[perms]                                    # [batch, n]
            permuted_margins = interval_preds[np.arange(n_rows)[None, :], permuted_bins]  # gather
            permuted_preds = to_prediction(permuted_margins, algo.is_classifier)
            for rep in range(batch_reps):
                score_sum += metric(y, permuted_preds[rep])
        importance[feature] = metric.signed_importance(score_sum / repetitions - baseline_score)
    return importance
