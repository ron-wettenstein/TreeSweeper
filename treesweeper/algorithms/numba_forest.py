"""Shared numba infrastructure for the compiled path-sweep engine.

The engine is fully **row-by-row**: every kernel walks the rows in one outer loop
and holds only per-row scratch, so a call's working memory is O(T*D + F + max_s)
(trees x path length work buffers, per-feature tables, one margin row) regardless
of ``n`` -- there are no global (row, tree, feature) work lists. This module holds
the pieces around the sweep itself:

  * a flat, numba-friendly view of the forest (:class:`NumbaForestData`) with a
    precomputed ``node_bin`` -- each split node's threshold position inside its
    own feature's sorted distinct thresholds, so the kernels route by integer
    bin comparisons instead of float threshold lookups -- and ``feature_trees``,
    the static per-(feature, tree) presence mask that lets per-feature kernels
    skip trees that never split on the feature;
  * the in-kernel consumers: :func:`_row_efpi_score` / :func:`_row_pdp_accumulate`
    evaluate the loss / link only where the margin actually changes, so the fused
    paths never materialize the (n, s) matrix;
  * the drivers on :class:`NumbaEngineBase`: ``efpi_fused`` / ``pdp_fused`` run the
    engine's fused kernel (one descent per row, all features consumed in place) and
    ``feature_matrices`` runs the per-feature matrix kernel to serve the dense
    contract of the sampled / custom-metric paths.

Engines subclass :class:`NumbaEngineBase` and provide the ``_fused_kernel`` /
``_matrix_kernel`` staticmethods (signatures in :mod:`path_sweep`). Everything runs
in float64 on ``prepare_input``-rounded rows, matching the GTIL backend.

All kernels are deliberately **single-threaded** (``@njit`` without
``parallel=True``) so benchmark comparisons are like for like; the row loops
are embarrassingly parallel if a threaded variant is ever wanted.
"""
from __future__ import annotations

from typing import Iterator, Optional

import numpy as np
from numba import njit

from treesweeper.core.model_operations import TreeEnsemble
from treesweeper.core.result_types import interval_counts
from treesweeper.scoring import MAE, MSE, Accuracy, LogLoss, R2, Recall, ScoringFunction

# fused-kernel consumer modes
MODE_EFPI = 1    # per-row weighted loss over bins -> per-feature expected-loss sums
MODE_PDP = 2     # per-bin link sums

# fused loss primitives (MODE_EFPI)
LOSS_SQ = 0        # (y - p)^2                      -> MSE, R2
LOSS_ABS = 1       # |y - p|                        -> MAE
LOSS_LOGLOSS = 2   # clipped binary cross-entropy   -> LogLoss (param = eps)
LOSS_ACCURACY = 3  # 1[(p >= param) == y]           -> Accuracy (param = threshold)
LOSS_TP = 4        # 1[p >= 0.5 and y == 1]         -> Recall numerator

# inverse links applied to the margin in-kernel (ids for TreeEnsemble.link)
LINK_IDENTITY = 0
LINK_SIGMOID = 1
LINK_EXP = 2
LINK_IDS = {"identity": LINK_IDENTITY, "sigmoid": LINK_SIGMOID, "exp": LINK_EXP}


# --------------------------------------------------------------------------- #
# Flat forest + per-feature threshold tables
# --------------------------------------------------------------------------- #
class NumbaForestData:
    """Numba-ready flat arrays for a :class:`TreeEnsemble`.

    All trees are concatenated; child ids are global. ``node_bin[v]`` is the
    index of split node ``v``'s threshold within ``thresholds[feature[v]]``
    (its own feature's sorted distinct thresholds).

    A categorical split keeps ``Tree``'s NaN threshold, which is how the kernels
    recognize it; its sorted left-going categories are
    ``category_values[category_offsets[v]:category_offsets[v + 1]]``. Both are
    ``None`` for a model without categorical splits: numba prunes the kernels'
    ``category_offsets is not None`` branch at compile time for that argument type,
    so the numerical hot loop keeps no categorical lookup call (which costs ~15% in
    the loop even when never taken). Categorical features are never swept, so they
    get no thresholds / ``node_bin``.
    """

    def __init__(self, ensemble: TreeEnsemble):
        trees = ensemble.trees
        sizes = np.array([t.feature.shape[0] for t in trees], dtype=np.int64)
        offsets = np.concatenate(([0], np.cumsum(sizes)))
        per_node_offset = np.repeat(offsets[:-1], sizes)

        def cat(name: str) -> np.ndarray:
            return np.concatenate([getattr(t, name) for t in trees])

        self.n_trees = len(trees)
        self.root_of_tree = offsets[:-1].astype(np.int32)
        self.feature = cat("feature").astype(np.int32)          # -1 at leaves
        self.threshold = cat("threshold").astype(np.float64)    # NaN at categorical splits
        left, right = cat("left"), cat("right")
        self.left = np.where(left >= 0, left + per_node_offset, -1).astype(np.int32)
        self.right = np.where(right >= 0, right + per_node_offset, -1).astype(np.int32)
        self.default_left = cat("default_left").astype(np.uint8)
        self.leaf_value = cat("leaf_value").astype(np.float64)
        self.op_le = ensemble.comparison_op == "<="
        self.base_score = float(sum(ensemble.base_scores)) if ensemble.base_scores else 0.0
        is_categorical = cat("is_categorical")
        self.category_offsets: Optional[np.ndarray] = None
        self.category_values: Optional[np.ndarray] = None
        if is_categorical.any():
            category_counts = np.concatenate([np.diff(t.category_offsets) for t in trees])
            self.category_offsets = np.concatenate(([0], np.cumsum(category_counts))).astype(np.int64)
            self.category_values = cat("category_values").astype(np.int64)

        # per-feature sorted distinct thresholds, straight from the flat arrays
        # (equals ensemble.distinct_thresholds without the python node walk)
        split_mask = (self.feature >= 0) & ~is_categorical
        self.numerical_features = [int(f) for f in np.unique(self.feature[split_mask])]
        self.thresholds = {
            f: np.unique(self.threshold[self.feature == f]) for f in self.numerical_features
        }
        node_bin = np.zeros(self.feature.shape[0], dtype=np.int32)
        for f in self.numerical_features:
            mask = self.feature == f
            # exact float match: both arrays come from the same float64 source
            node_bin[mask] = np.searchsorted(self.thresholds[f], self.threshold[mask])
        self.node_bin = node_bin

        # static per-(feature, tree) presence: per-feature kernels skip trees
        # that never split on the feature ([f] is a contiguous (T,) row)
        feature_trees = np.zeros((ensemble.n_features, self.n_trees), dtype=np.uint8)
        for t in range(self.n_trees):
            segment = self.feature[offsets[t]:offsets[t + 1]]
            for f in np.unique(segment[segment >= 0]):
                feature_trees[f, t] = 1
        self.feature_trees = feature_trees

        # longest root->leaf path (node count), sizes the per-row scratch buffers
        parent = np.where(cat("parent") >= 0, cat("parent") + per_node_offset, -1)
        depth = np.zeros(parent.shape[0], dtype=np.int64)
        current = parent.copy()
        while (alive := current >= 0).any():
            depth[alive] += 1
            current = np.where(alive, parent[np.maximum(current, 0)], -1)
        self.max_path = int(depth.max()) + 2 if depth.size else 2


# --------------------------------------------------------------------------- #
# Categorical routing + prediction kernel
# --------------------------------------------------------------------------- #
MAX_CATEGORY = float(np.iinfo(np.uint32).max)  # largest value GTIL maps to a category id


@njit(cache=True)
def _category_goes_left(x, node, category_offsets, category_values):
    """Whether non-NaN ``x`` goes left at categorical split ``node``, mirroring treelite
    GTIL: a value outside ``[0, 2**32 - 1]`` matches no category; any other is
    truncated to its integer category and looked up in the node's sorted list."""
    if x < 0.0 or x > MAX_CATEGORY:
        return False
    category = np.int64(x)
    lo = category_offsets[node]
    hi = category_offsets[node + 1]
    while lo < hi:  # binary search
        mid = (lo + hi) >> 1
        value = category_values[mid]
        if value == category:
            return True
        if value < category:
            lo = mid + 1
        else:
            hi = mid
    return False


@njit(cache=True)
def predict_margin_kernel(
    X, root_of_tree, feature, threshold, left, right, default_left, leaf_value,
    category_offsets, category_values, op_le, out,
):
    n = X.shape[0]
    n_trees = root_of_tree.shape[0]
    for i in range(n):
        acc = 0.0
        for t in range(n_trees):
            node = root_of_tree[t]
            fv = feature[node]
            while fv >= 0:
                x = X[i, fv]
                th = threshold[node]
                if x != x:
                    go_left = default_left[node] != 0
                elif category_offsets is not None and th != th:  # categorical split
                    go_left = _category_goes_left(x, node, category_offsets, category_values)
                elif op_le:
                    go_left = x <= th
                else:
                    go_left = x < th
                node = left[node] if go_left else right[node]
                fv = feature[node]
            acc += leaf_value[node]
        out[i] = acc


# --------------------------------------------------------------------------- #
# In-kernel consumers (used by the engine's fused kernel)
# --------------------------------------------------------------------------- #
@njit(inline="always")
def _link_value(margin, link_id):
    if link_id == LINK_SIGMOID:
        return 1.0 / (1.0 + np.exp(-margin))
    if link_id == LINK_EXP:
        return np.exp(margin)
    return margin


@njit(inline="always")
def _loss_value(margin, y_i, loss_id, param, link_id):
    p = _link_value(margin, link_id)
    if loss_id == LOSS_SQ:
        d = y_i - p
        return d * d
    if loss_id == LOSS_ABS:
        return abs(y_i - p)
    if loss_id == LOSS_LOGLOSS:
        pc = min(max(p, param), 1.0 - param)
        return -(y_i * np.log(pc) + (1.0 - y_i) * np.log(1.0 - pc))
    if loss_id == LOSS_ACCURACY:
        predicted = 1.0 if p >= param else 0.0
        return 1.0 if predicted == y_i else 0.0
    # LOSS_TP: true-positive indicator at the fixed 0.5 threshold
    return 1.0 if (p >= 0.5 and y_i == 1.0) else 0.0


@njit(inline="always")
def _row_efpi_score(row, n_cols, y_i, weights, loss_id, param, link_id):
    """Sum_b weights[b] * loss(y_i, row[b]), re-evaluating the loss only when
    the margin changes between (populated) bins -- O(prediction changes)
    transcendentals instead of O(bins)."""
    acc = 0.0
    previous = np.inf  # leaf sums are finite -> safe sentinel
    loss = 0.0
    for b in range(n_cols):
        w = weights[b]
        if w != 0.0:
            margin = row[b]
            if margin != previous:
                loss = _loss_value(margin, y_i, loss_id, param, link_id)
                previous = margin
            acc += loss * w
    return acc


@njit(inline="always")
def _row_pdp_accumulate(row, n_cols, acc_bins, link_id):
    """acc_bins[b] += link(row[b]), reusing the link value while the margin is
    unchanged between adjacent bins."""
    previous = np.inf
    value = 0.0
    for b in range(n_cols):
        margin = row[b]
        if margin != previous:
            value = _link_value(margin, link_id)
            previous = margin
        acc_bins[b] += value


# --------------------------------------------------------------------------- #
# Engine base: per-call tables + drivers around the row-by-row kernels
# --------------------------------------------------------------------------- #
_DUMMY_F8_1D = np.zeros(1, dtype=np.float64)


class NumbaEngineBase:
    """Tables and drivers shared by the compiled engines. Subclasses set
    ``_fused_kernel`` / ``_matrix_kernel`` (staticmethod numba kernels;
    signatures in :mod:`path_sweep`)."""

    _fused_kernel = None
    _matrix_kernel = None

    def __init__(self, ensemble: TreeEnsemble):
        self.ens = ensemble
        self.data = NumbaForestData(ensemble)
        # packed per-feature bin layout: feature f's bins (finite intervals +
        # NaN bin when supported) live at bin_offsets[f]:bin_offsets[f+1] in
        # every packed per-bin array (fused-kernel weights / PDP sums)
        n_features = ensemble.n_features
        extra_bins = 2 if ensemble.supports_nan else 1
        s_of = np.zeros(n_features, dtype=np.int64)
        for f in self.data.numerical_features:
            s_of[f] = self.data.thresholds[f].shape[0]
        n_cols_of = np.where(s_of > 0, s_of + extra_bins, 0)
        self.s_of = s_of
        self.bin_offsets = np.zeros(n_features + 1, dtype=np.int64)
        np.cumsum(n_cols_of, out=self.bin_offsets[1:])
        self.max_cols = int(max(n_cols_of.max(), 1)) if n_features else 1

    # -- shared per-call preprocessing ---------------------------------------- #
    def _prepared(self, X: np.ndarray) -> np.ndarray:
        X = self.ens.prepare_input(X)
        if not self.ens.supports_nan and np.isnan(X).any():
            raise ValueError(
                "X contains NaN but this model type (RandomForest / ExtraTrees) "
                "rejects NaN inputs."
            )
        return X

    def predict_margin(self, X: np.ndarray) -> np.ndarray:
        d = self.data
        X = self.ens.prepare_input(X)
        out = np.empty(X.shape[0], dtype=np.float64)
        predict_margin_kernel(
            X, d.root_of_tree, d.feature, d.threshold, d.left, d.right,
            d.default_left, d.leaf_value, d.category_offsets, d.category_values,
            d.op_le, out,
        )
        return out + d.base_score

    def _run_fused(self, X, mode, feature_mask, y, weights_flat, loss_id, param,
                   link_id, acc_f, baseline_out, bins_flat, inc_link, total_link):
        d = self.data
        full_margin = np.empty(X.shape[0], dtype=np.float64)
        self._fused_kernel(
            X, y, d.root_of_tree, d.feature, d.threshold, d.left, d.right,
            d.default_left, d.leaf_value, d.category_offsets, d.category_values,
            d.node_bin, d.op_le,
            self.ens.supports_nan, d.base_score, d.max_path,
            self.s_of, self.bin_offsets, feature_mask, self.max_cols,
            mode, weights_flat, loss_id, param, link_id,
            acc_f, baseline_out, bins_flat, inc_link, total_link, full_margin,
        )
        return full_margin

    # -- fused consumers ------------------------------------------------------ #
    def efpi_fused(
        self, X, y, loss_id: int, param: float, link_id: int
    ) -> tuple[dict[int, float], np.ndarray]:
        """Exact expected score per feature for one fused loss primitive:
        ``E_f = mean_i sum_b weight_b * loss(y_i, margin_ib)`` with bin weights
        from the empirical column distribution. One row-by-row kernel pass over
        all features; no dense matrix. Also returns the full-model margin (a
        by-product of the descent) for the baseline."""
        X = self._prepared(X)
        n = X.shape[0]
        y = np.ascontiguousarray(y, dtype=np.float64)
        weights_flat = np.zeros(self.bin_offsets[-1], dtype=np.float64)
        for f in self.data.numerical_features:
            offset = self.bin_offsets[f]
            n_cols = self.bin_offsets[f + 1] - offset
            counts = interval_counts(
                X, f, self.data.thresholds[f], self.ens.searchsorted_side
            )
            weights_flat[offset:offset + n_cols] = counts[:n_cols].astype(np.float64) / n
        # the swept features only: the descent also meets categorical features
        feature_mask = np.zeros(self.ens.n_features, dtype=np.uint8)
        feature_mask[self.data.numerical_features] = 1
        loss_sums = np.zeros(self.ens.n_features, dtype=np.float64)
        baseline_sum = np.zeros(1, dtype=np.float64)
        full_margin = self._run_fused(
            X, MODE_EFPI, feature_mask, y, weights_flat, loss_id, param,
            link_id, loss_sums, baseline_sum,
            _DUMMY_F8_1D, _DUMMY_F8_1D, _DUMMY_F8_1D,
        )
        # loss_sums[f] holds sum_i (E_if - baseline_i) over rows where f is on the
        # path; rows where it is not contribute their baseline loss unchanged.
        expected = {
            f: float((loss_sums[f] + baseline_sum[0]) / n) for f in self.data.numerical_features
        }
        return expected, full_margin

    def pdp_fused(
        self, X, link_id: int, features: Optional[set] = None
    ) -> tuple[list[tuple[int, np.ndarray, np.ndarray]], np.ndarray]:
        """Per selected feature ``(feature, thresholds, per-bin link means)``
        (NaN bin last when supported) without materializing the margin matrix,
        plus the full-model margin for the centering term."""
        X = self._prepared(X)
        n = X.shape[0]
        selected = [
            f for f in self.data.numerical_features if features is None or f in features
        ]
        feature_mask = np.zeros(self.ens.n_features, dtype=np.uint8)
        for f in selected:
            feature_mask[f] = 1
        bins_flat = np.zeros(self.bin_offsets[-1], dtype=np.float64)
        incident_link = np.zeros(self.ens.n_features, dtype=np.float64)
        total_link = np.zeros(1, dtype=np.float64)
        full_margin = self._run_fused(
            X, MODE_PDP, feature_mask, _DUMMY_F8_1D, _DUMMY_F8_1D, 0, 0.0,
            link_id, _DUMMY_F8_1D, _DUMMY_F8_1D,
            bins_flat, incident_link, total_link,
        )
        # bins_flat holds link sums over rows where f is on the path; every other
        # row contributes its full-model link to every bin of f.
        results = []
        for f in selected:
            offset = self.bin_offsets[f]
            n_cols = self.bin_offsets[f + 1] - offset
            non_incident = total_link[0] - incident_link[f]
            values = (bins_flat[offset:offset + n_cols] + non_incident) / n
            results.append((f, self.data.thresholds[f], values))
        return results, full_margin

    # -- generic contract: dense per-feature matrices ------------------------- #
    def feature_matrices(
        self, X: np.ndarray, features: Optional[set] = None
    ) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        """Yields ``(feature, thresholds[s], margins[n, s+2])`` per feature;
        the NaN column is last and absent for models that reject NaN. ``features``
        skips the sweep kernel for unselected features (``None`` = all). One
        full-forest descent per (row, selected feature), restricted to the trees
        that split on the feature."""
        X = self._prepared(X)
        d = self.data
        n = X.shape[0]
        raw_margin = np.empty(n, dtype=np.float64)
        predict_margin_kernel(
            X, d.root_of_tree, d.feature, d.threshold, d.left, d.right,
            d.default_left, d.leaf_value, d.category_offsets, d.category_values,
            d.op_le, raw_margin,
        )
        full_margin = raw_margin + d.base_score
        for f in d.numerical_features:
            if features is not None and f not in features:
                continue
            thresholds = d.thresholds[f]
            n_cols = self.bin_offsets[f + 1] - self.bin_offsets[f]
            margins = np.empty((n, n_cols), dtype=np.float64)  # kernel writes rows whole
            self._matrix_kernel(
                X, f, thresholds.shape[0], d.feature_trees[f], full_margin,
                d.root_of_tree, d.feature, d.threshold, d.left, d.right,
                d.default_left, d.leaf_value, d.category_offsets, d.category_values,
                d.node_bin, d.op_le, self.ens.supports_nan, d.max_path, margins,
            )
            yield f, thresholds, margins


# --------------------------------------------------------------------------- #
# Metric -> fused loss primitive
# --------------------------------------------------------------------------- #
def _fused_loss_spec(metric: ScoringFunction) -> Optional[tuple[int, float]]:
    """(loss_id, param) when the metric maps to a fused primitive, else None.
    Exact type match only -- user subclasses fall back to the generic path."""
    metric_type = type(metric)
    if metric_type in (MSE, R2):
        return LOSS_SQ, 0.0
    if metric_type is MAE:
        return LOSS_ABS, 0.0
    if metric_type is LogLoss:
        return LOSS_LOGLOSS, metric.eps
    if metric_type is Accuracy:
        return LOSS_ACCURACY, metric.threshold
    if metric_type is Recall:
        return LOSS_TP, 0.0
    return None
