"""Shared numba infrastructure for the compiled sweep engines.

The compiled path-sweep engine (:mod:`path_sweep`) uses the skeleton around
the per-(row, tree) core loop:

  * a flat, numba-friendly view of the forest (:class:`NumbaForestData`) with a
    precomputed ``node_bin`` -- each split node's threshold position inside its
    own feature's sorted distinct thresholds, so the kernels route by integer
    bin comparisons instead of float threshold lookups;
  * one **main descent** over all (row, tree) pairs that produces the full-model
    margin and, per pair, the distinct features on the row's actual prediction
    path (a feature not on the path cannot change that pair's prediction: the
    conditional walk routes identically and never meets it). A first pass counts
    per (row, feature); the fill pass then writes every incidence directly into
    its final slot of the (feature, row)-grouped work list -- no sorting;
  * the drivers: :meth:`NumbaEngineBase.feature_matrices` (dense per-feature
    matrices) and the **fused consumers** -- exact EFPI and PDP computed inside
    the kernel from a per-row bin buffer, evaluating the loss / link only where
    the margin actually changes. The fused paths never materialize the (n, s)
    matrix.

Engines subclass :class:`NumbaEngineBase` and provide ``_sweep_kernel`` with the
shared signature (see :mod:`path_sweep`); :class:`NumbaFPIMixin` routes the
public API to the fused paths for the built-in row-linear metrics and falls
back to the dense-matrix path for anything else. Everything runs in float64 on
``prepare_input``-rounded rows, matching the GTIL backend to summation order.

All kernels are deliberately **single-threaded** (``@njit`` without
``parallel=True``) so benchmark comparisons are like for like; the row loops
are embarrassingly parallel if a threaded variant is ever wanted.
"""
from __future__ import annotations

from typing import Iterator, Optional

import numpy as np
from numba import njit

from fastefpi.pdp_and_fpi import PDPResult, interval_counts, to_prediction
from fastefpi.scoring import MAE, MSE, Accuracy, LogLoss, R2, Recall, ScoringFunction
from fastefpi.tree_operations import TreeEnsemble

# sweep-kernel modes
MODE_MATRIX = 0  # write the dense (n, s+2) margin matrix
MODE_EFPI = 1    # per-row weighted loss over bins -> out_rows
MODE_PDP = 2     # per-bin link sums -> out_bins

# fused loss primitives (MODE_EFPI)
LOSS_SQ = 0        # (y - p)^2                      -> MSE, R2
LOSS_ABS = 1       # |y - p|                        -> MAE
LOSS_LOGLOSS = 2   # clipped binary cross-entropy   -> LogLoss (param = eps)
LOSS_ACCURACY = 3  # 1[(p >= param) == y]           -> Accuracy (param = threshold)
LOSS_TP = 4        # 1[p >= 0.5 and y == 1]         -> Recall numerator


# --------------------------------------------------------------------------- #
# Flat forest + per-feature threshold tables
# --------------------------------------------------------------------------- #
class NumbaForestData:
    """Numba-ready flat arrays for a :class:`TreeEnsemble`.

    All trees are concatenated; child ids are global. ``node_bin[v]`` is the
    index of split node ``v``'s threshold within ``thresholds[feature[v]]``
    (its own feature's sorted distinct thresholds).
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
        self.threshold = cat("threshold").astype(np.float64)
        left, right = cat("left"), cat("right")
        self.left = np.where(left >= 0, left + per_node_offset, -1).astype(np.int32)
        self.right = np.where(right >= 0, right + per_node_offset, -1).astype(np.int32)
        self.default_left = cat("default_left").astype(np.uint8)
        self.leaf_value = cat("leaf_value").astype(np.float64)
        self.op_le = ensemble.comparison_op == "<="
        self.base_score = float(sum(ensemble.base_scores)) if ensemble.base_scores else 0.0

        # per-feature sorted distinct thresholds, straight from the flat arrays
        # (equals ensemble.distinct_thresholds without the python node walk)
        split_mask = self.feature >= 0
        self.features = [int(f) for f in np.unique(self.feature[split_mask])]
        self.thresholds = {
            f: np.unique(self.threshold[self.feature == f]) for f in self.features
        }
        node_bin = np.zeros(self.feature.shape[0], dtype=np.int32)
        for f in self.features:
            mask = self.feature == f
            # exact float match: both arrays come from the same float64 source
            node_bin[mask] = np.searchsorted(self.thresholds[f], self.threshold[mask])
        self.node_bin = node_bin

        # longest root->leaf path (node count), sizes the per-row scratch buffers
        parent = np.where(cat("parent") >= 0, cat("parent") + per_node_offset, -1)
        depth = np.zeros(parent.shape[0], dtype=np.int64)
        current = parent.copy()
        while (alive := current >= 0).any():
            depth[alive] += 1
            current = np.where(alive, parent[np.maximum(current, 0)], -1)
        self.max_path = int(depth.max()) + 2 if depth.size else 2


# --------------------------------------------------------------------------- #
# Kernels shared by both engines
# --------------------------------------------------------------------------- #
@njit(cache=True)
def predict_margin_kernel(
    X, root_of_tree, feature, threshold, left, right, default_left, leaf_value,
    op_le, out,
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
                if x != x:
                    go_left = default_left[node] != 0
                elif op_le:
                    go_left = x <= threshold[node]
                else:
                    go_left = x < threshold[node]
                node = left[node] if go_left else right[node]
                fv = feature[node]
            acc += leaf_value[node]
        out[i] = acc


@njit(cache=True)
def descent_count_kernel(
    X, root_of_tree, feature, threshold, left, right, default_left, leaf_value,
    op_le, max_path,
    pair_leaf,   # (n_trees * n,) float64 out: actual leaf per pair (t * n + i)
    counts,      # (n, n_features) int32 out (zeroed): path incidences per feature
):
    """Route every (row, tree) pair by the row's actual values; record the leaf
    margin per pair and how many trees put each feature on this row's path."""
    n = X.shape[0]
    n_trees = root_of_tree.shape[0]
    seen = np.empty(max_path, np.int32)
    for i in range(n):
        for t in range(n_trees):
            node = root_of_tree[t]
            m = 0
            fv = feature[node]
            while fv >= 0:
                is_dup = False
                for k in range(m):
                    if seen[k] == fv:
                        is_dup = True
                        break
                if not is_dup:
                    seen[m] = fv
                    m += 1
                    counts[i, fv] += 1
                x = X[i, fv]
                if x != x:
                    go_left = default_left[node] != 0
                elif op_le:
                    go_left = x <= threshold[node]
                else:
                    go_left = x < threshold[node]
                node = left[node] if go_left else right[node]
                fv = feature[node]
            pair_leaf[t * n + i] = leaf_value[node]


@njit(cache=True)
def descent_fill_kernel(
    X, root_of_tree, feature, threshold, left, right, default_left,
    op_le, max_path,
    slot_start,    # (n, n_features) int64: first slot of (feature, row) in `pairs`
    pairs,         # (M,) int32 out: pair ids grouped by feature, then row
    entry_nodes,   # (M,) int32 out: first f-node on the pair's path, per entry
):
    """Second descent: write every (feature, pair) incidence directly into its
    final (feature, row)-grouped slot -- no sorting. The first f-node on the
    path is recorded so the sweep kernels can skip the shared (f-independent)
    prefix of every conditional walk."""
    n = X.shape[0]
    n_trees = root_of_tree.shape[0]
    n_features = slot_start.shape[1]
    seen = np.empty(max_path, np.int32)
    cursor = np.empty(n_features, np.int64)
    for i in range(n):
        for f in range(n_features):
            cursor[f] = slot_start[i, f]
        for t in range(n_trees):
            node = root_of_tree[t]
            m = 0
            fv = feature[node]
            while fv >= 0:
                is_dup = False
                for k in range(m):
                    if seen[k] == fv:
                        is_dup = True
                        break
                if not is_dup:
                    seen[m] = fv
                    m += 1
                    pairs[cursor[fv]] = np.int32(t * n + i)
                    entry_nodes[cursor[fv]] = node
                    cursor[fv] += 1
                x = X[i, fv]
                if x != x:
                    go_left = default_left[node] != 0
                elif op_le:
                    go_left = x <= threshold[node]
                else:
                    go_left = x < threshold[node]
                node = left[node] if go_left else right[node]
                fv = feature[node]


# --------------------------------------------------------------------------- #
# In-kernel consumers (shared by both engines' sweep kernels)
# --------------------------------------------------------------------------- #
@njit(inline="always")
def _loss_value(margin, y_i, loss_id, param, apply_sigmoid):
    p = 1.0 / (1.0 + np.exp(-margin)) if apply_sigmoid else margin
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
def _row_efpi_score(row, n_cols, y_i, weights, loss_id, param, apply_sigmoid):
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
                loss = _loss_value(margin, y_i, loss_id, param, apply_sigmoid)
                previous = margin
            acc += loss * w
    return acc


@njit(inline="always")
def _row_pdp_accumulate(row, n_cols, acc_bins, apply_sigmoid):
    """acc_bins[b] += link(row[b]), reusing the link value while the margin is
    unchanged between adjacent bins."""
    previous = np.inf
    value = 0.0
    for b in range(n_cols):
        margin = row[b]
        if margin != previous:
            value = 1.0 / (1.0 + np.exp(-margin)) if apply_sigmoid else margin
            previous = margin
        acc_bins[b] += value


# --------------------------------------------------------------------------- #
# Engine base: preprocessing + drivers around the per-feature sweep kernel
# --------------------------------------------------------------------------- #
_DUMMY_F8_1D = np.zeros(1, dtype=np.float64)
_DUMMY_F8_2D = np.zeros((1, 1), dtype=np.float64)


class NumbaEngineBase:
    """Preprocessing and drivers shared by the compiled engines. Subclasses set
    ``_sweep_kernel`` (staticmethod numba kernel; signature in :mod:`path_sweep`)."""

    _sweep_kernel = None

    def __init__(self, ensemble: TreeEnsemble):
        self.ens = ensemble
        self.data = NumbaForestData(ensemble)

    def predict_margin(self, X: np.ndarray) -> np.ndarray:
        d = self.data
        X = self.ens.prepare_input(X)
        out = np.empty(X.shape[0], dtype=np.float64)
        predict_margin_kernel(
            X, d.root_of_tree, d.feature, d.threshold, d.left, d.right,
            d.default_left, d.leaf_value, d.op_le, out,
        )
        return out + d.base_score

    # -- shared per-X preprocessing ------------------------------------------ #
    def _prepare_sweep(self, X: np.ndarray):
        """prepare_input + the two descent passes. Returns ``(X, pair_leaf,
        full_margin, feature_offsets, pairs, entry_nodes, row_ptr_of)`` where
        ``pairs`` / ``entry_nodes`` are the (feature, row)-grouped work lists
        (pair id + its first f-node) and ``row_ptr_of(f)`` builds one feature's
        row CSR pointer."""
        ens, d = self.ens, self.data
        X = ens.prepare_input(X)
        if not ens.supports_nan and np.isnan(X).any():
            raise ValueError(
                "X contains NaN but this model type (RandomForest / ExtraTrees) "
                "rejects NaN inputs."
            )
        n = X.shape[0]
        if n * d.n_trees >= 2**31:
            raise NotImplementedError("row x tree pair count exceeds int32 range")

        pair_leaf = np.empty(n * d.n_trees, dtype=np.float64)
        counts = np.zeros((n, ens.n_features), dtype=np.int32)
        descent_count_kernel(
            X, d.root_of_tree, d.feature, d.threshold, d.left, d.right,
            d.default_left, d.leaf_value, d.op_le, d.max_path, pair_leaf, counts,
        )
        full_margin = pair_leaf.reshape(d.n_trees, n).sum(axis=0) + d.base_score

        totals = counts.sum(axis=0, dtype=np.int64)                  # (F,)
        feature_offsets = np.zeros(ens.n_features + 1, dtype=np.int64)
        np.cumsum(totals, out=feature_offsets[1:])
        column_cum = np.zeros((n, ens.n_features), dtype=np.int64)   # exclusive per column
        np.cumsum(counts[:-1], axis=0, out=column_cum[1:])
        slot_start = column_cum + feature_offsets[:-1]
        pairs = np.empty(feature_offsets[-1], dtype=np.int32)
        entry_nodes = np.empty(feature_offsets[-1], dtype=np.int32)
        descent_fill_kernel(
            X, d.root_of_tree, d.feature, d.threshold, d.left, d.right,
            d.default_left, d.op_le, d.max_path, slot_start, pairs, entry_nodes,
        )

        def row_ptr_of(f: int) -> np.ndarray:
            row_ptr = np.empty(n + 1, dtype=np.int64)
            row_ptr[:n] = column_cum[:, f]
            row_ptr[n] = totals[f]
            return row_ptr

        return X, pair_leaf, full_margin, feature_offsets, pairs, entry_nodes, row_ptr_of

    def _run_kernel(self, context, f, mode, M, y, weights, loss_id, param,
                    apply_sigmoid, out_rows, out_bins):
        X, pair_leaf, full_margin, feature_offsets, pairs, entry_nodes, row_ptr_of = context
        d = self.data
        s = d.thresholds[f].shape[0]
        block = slice(feature_offsets[f], feature_offsets[f + 1])
        self._sweep_kernel(
            X, f, s, row_ptr_of(f), pairs[block], entry_nodes[block],
            d.feature, d.threshold, d.left, d.right,
            d.default_left, d.leaf_value, d.node_bin, d.op_le,
            self.ens.supports_nan, pair_leaf, full_margin, d.max_path,
            mode, M, y, weights, loss_id, param, apply_sigmoid,
            out_rows, out_bins,
        )

    def _n_cols(self, s: int) -> int:
        return s + 2 if self.ens.supports_nan else s + 1

    # -- generic contract: dense per-feature matrices ------------------------- #
    def feature_matrices(self, X: np.ndarray) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        """Yields ``(feature, thresholds[s], margins[n, s+2])`` per feature;
        the NaN column is last and absent for models that reject NaN."""
        context = self._prepare_sweep(X)
        n = context[0].shape[0]
        for f in self.data.features:
            thresholds = self.data.thresholds[f]
            margins = np.zeros((n, self._n_cols(thresholds.shape[0])))
            self._run_kernel(
                context, f, MODE_MATRIX, margins, _DUMMY_F8_1D, _DUMMY_F8_1D,
                0, 0.0, False, _DUMMY_F8_1D, _DUMMY_F8_1D,
            )
            yield f, thresholds, margins

    # -- fused consumers ------------------------------------------------------ #
    def efpi_fused(
        self, X, y, loss_id: int, param: float, apply_sigmoid: bool
    ) -> tuple[dict[int, float], np.ndarray]:
        """Exact expected score per feature for one fused loss primitive:
        ``E_f = mean_i sum_b weight_b * loss(y_i, margin_ib)`` with bin weights
        from the empirical column distribution. No dense matrix. Also returns
        the full-model margin (a by-product of the sweep) for the baseline."""
        context = self._prepare_sweep(X)
        X_prepared, full_margin = context[0], context[2]
        n = X_prepared.shape[0]
        y = np.ascontiguousarray(y, dtype=np.float64)
        out_rows = np.empty(n, dtype=np.float64)
        expected: dict[int, float] = {}
        for f in self.data.features:
            thresholds = self.data.thresholds[f]
            weights = interval_counts(
                X_prepared, f, thresholds, self.ens.searchsorted_side
            )[: self._n_cols(thresholds.shape[0])].astype(np.float64) / n
            self._run_kernel(
                context, f, MODE_EFPI, _DUMMY_F8_2D, y, weights,
                loss_id, param, apply_sigmoid, out_rows, _DUMMY_F8_1D,
            )
            expected[f] = float(out_rows.mean())
        return expected, full_margin

    def pdp_fused(
        self, X, apply_sigmoid: bool, features: Optional[set] = None
    ) -> tuple[list[tuple[int, np.ndarray, np.ndarray]], np.ndarray]:
        """Per selected feature ``(feature, thresholds, per-bin link means)``
        (NaN bin last when supported) without materializing the margin matrix,
        plus the full-model margin for the centering term."""
        context = self._prepare_sweep(X)
        n, full_margin = context[0].shape[0], context[2]
        results = []
        for f in self.data.features:
            if features is not None and f not in features:
                continue
            thresholds = self.data.thresholds[f]
            out_bins = np.zeros(self._n_cols(thresholds.shape[0]))
            self._run_kernel(
                context, f, MODE_PDP, _DUMMY_F8_2D, _DUMMY_F8_1D, _DUMMY_F8_1D,
                0, 0.0, apply_sigmoid, _DUMMY_F8_1D, out_bins,
            )
            results.append((f, thresholds, out_bins / n))
        return results, full_margin


# --------------------------------------------------------------------------- #
# Public-API mixin: route to the fused paths where possible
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


class NumbaFPIMixin:
    """Overrides the dense-matrix consumers of ``TraversalFPI`` with the fused
    in-kernel ones for built-in metrics / PDP; anything else falls through to
    the generic matrix path."""

    def pdp(self, X, features=None, centered: bool = True) -> dict[int, PDPResult]:
        wanted_features = None if features is None else set(features)
        per_feature, full_margin = self._engine.pdp_fused(
            X, self.is_classifier, wanted_features
        )
        center = (
            float(np.mean(to_prediction(full_margin, self.is_classifier)))
            if centered else 0.0
        )
        results: dict[int, PDPResult] = {}
        for feature, thresholds, bin_means in per_feature:
            values = bin_means - center
            if self.ensemble.supports_nan:
                finite_values, nan_value = values[:-1], float(values[-1])
            else:
                finite_values, nan_value = values, None
            results[feature] = PDPResult(
                feature,
                thresholds,
                np.ascontiguousarray(finite_values),
                nan_value,
                self.ensemble.searchsorted_side,
            )
        return results

    def _efpi_linear(self, X, y, metric: ScoringFunction) -> dict[int, float]:
        spec = _fused_loss_spec(metric)
        if spec is None:  # unknown metric: generic dense-matrix path
            return super()._efpi_linear(X, y, metric)
        loss_id, param = spec
        y = np.asarray(y, dtype=np.float64)
        expected_primitive, full_margin = self._engine.efpi_fused(
            X, y, loss_id, param, self.is_classifier
        )
        baseline_score = metric(y, to_prediction(full_margin, self.is_classifier))
        n = X.shape[0]
        metric_type = type(metric)
        importance: dict[int, float] = {}
        for feature, primitive_mean in expected_primitive.items():
            if metric_type is R2:
                # R2 = 1 - SS_res / SS_tot with label-only SS_tot; primitive is E[MSE]
                ss_tot = float(np.sum((y - y.mean()) ** 2))
                expected = 1.0 - n * primitive_mean / ss_tot if ss_tot > 0 else 0.0
            elif metric_type is Recall:
                # primitive is E[TP] / n; P is label-only
                positives = float(np.sum(y == 1))
                expected = n * primitive_mean / positives if positives > 0 else 0.0
            else:  # MSE / MAE / LogLoss / Accuracy: primitive is the metric itself
                expected = primitive_mean
            importance[feature] = metric.signed_importance(expected - baseline_score)
        return importance
