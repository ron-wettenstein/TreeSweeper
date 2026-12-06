"""Per-row path sweep: the telescoping threshold sweep run independently per row,
compiled with numba. O(n*T*D^2) time in the benign case, O(T*D + F + max_s)
working memory -- scratch is per row and reused, never per (row, tree, feature).

Idea (per-row version of the GTIL sweep)
----------------------------------------
The global sweep predicts, per distinct threshold ``th`` of feature ``f``, the
sub-tree of every ``f``-node at ``th``. For one row most of those are zero: node
``v``'s sub-tree contributes only if the row reaches ``v``, and the rows reaching
``v`` when ``f`` sits just below ``th`` are exactly those whose *current
prediction path* (``f`` pinned to the current interval) passes through ``v`` --
both probe values route identically at every other ``f``-split, so the current
path alone decides it.

So instead of building sub-tree ensembles and predicting them on everyone, each
row sweeps ``f`` left to right maintaining its own path (:func:`_sweep_feature`,
one (row, feature) group of incident pairs per call -- a plain ``@njit`` so
per-call overhead amortizes over the group, unlike an ``inline="always"`` helper
per pair which measurably slows the hot loop):

  1. descend once with ``f`` leftmost (every ``f``-split routes left), stashing
     each ``f``-node on the path -- the *pending flips*, tagged with threshold
     bin. This stack is the O(1) "which sub-trees are on my path" lookup;
  2. the next change is at the smallest pending bin ``j``: replace the path below
     that node by re-descending from its right child (that re-descent *is* the
     sub-tree prediction, O(D) not a full-model eval). Deeper pending flips left
     the path and are dropped; new ``f``-nodes met on the way down (still routing
     left) become pending. The leaf delta lands in interval column ``j + 1``;
  3. repeat until no flips pend. Each node enters the path at most once per sweep
     (the value only grows), so a sweep costs O((P + 1) * D), ``P`` = number of
     changes -- O(D^2) per (row, tree) in the benign case, never worse than
     O(K * D).

Only (row, tree) pairs whose *actual* path contains an ``f``-node can change, and
both kernels find them row by row -- no materialized incidence list:

  * :func:`path_sweep_fused_kernel` (exact EFPI / PDP): per row, one forest
    descent collects all features' path incidences into O(T*D) scratch, a per-row
    counting sort groups them by feature, and each sweep is consumed in place
    (loss / link evaluated only where the margin changes; see :mod:`numba_forest`).
    Rows that never meet a feature contribute their full-model term, added once
    by the driver.
  * :func:`path_sweep_matrix_kernel` (dense per-feature matrices for the sampled
    and custom-metric paths): per (row, selected feature), one descent restricted
    to the trees splitting on the feature (static ``feature_trees`` mask).

The NaN bin is one extra default-direction descent per incident pair.
Single-threaded by design (see :mod:`numba_forest`).
"""
from __future__ import annotations

from typing import Iterator, Optional

import numpy as np
from numba import njit

from treesweeper.core.model_operations import SplitPrediction
from treesweeper.core.result_types import PDPResult, to_prediction
from treesweeper.scoring import R2, Recall, ScoringFunction
from treesweeper.algorithms.efpi_algorithm import EFPIAlgorithm
from treesweeper.algorithms.numba_forest import (
    LINK_IDS,
    MODE_EFPI,
    NumbaEngineBase,
    _category_goes_left,
    _fused_loss_spec,
    _link_value,
    _loss_value,
    _row_efpi_score,
    _row_pdp_accumulate,
)


@njit(cache=True)
def _sweep_feature(
    X, i, f, s, base, entry_nodes, actual_leaves,
    feature, threshold, left, right, default_left, leaf_value,
    category_offsets, category_values, node_bin, op_le,
    supports_nan, pend_node, pend_bin, row,
):
    """Sweep one (row, feature) group and leave the full margin-per-bin vector in
    ``row[0:n_cols]``. ``base`` is the row's full-model margin; ``entry_nodes[e]``
    is the first ``f``-node on the e-th incident pair's actual prediction path
    (the walk above it is ``f``-independent, so every conditional walk can start
    there); ``actual_leaves[e]`` that pair's actual leaf. ``row`` is zeroed here,
    deltas land in ``row[bin + 1]`` and are prefix-summed on top of the seed.
    With no incident pairs every bin is the plain ``base``. ``f`` is numerical
    (only those are swept); other nodes may be categorical splits (NaN threshold)."""
    n_cols = s + 2 if supports_nan else s + 1
    for b in range(n_cols):
        row[b] = 0.0
    seed_corr = 0.0
    nan_corr = 0.0
    for e in range(entry_nodes.shape[0]):
        start = entry_nodes[e]
        actual_leaf = actual_leaves[e]

        # -- leftmost-interval descent: every f-split routes left -------------- #
        node = start
        n_pending = 0
        fv = feature[node]
        while fv >= 0:
            if fv == f:
                pend_node[n_pending] = node
                pend_bin[n_pending] = node_bin[node]
                n_pending += 1
                node = left[node]
            else:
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
        current_leaf = leaf_value[node]
        seed_corr += current_leaf - actual_leaf

        # -- sweep: flip the smallest pending bin, re-descend ------------------ #
        while n_pending > 0:
            flip = 0
            j = pend_bin[0]
            for k in range(1, n_pending):
                if pend_bin[k] < j:
                    j = pend_bin[k]
                    flip = k
            node = right[pend_node[flip]]
            n_pending = flip  # deeper pending nodes left the path
            fv = feature[node]
            while fv >= 0:
                if fv == f:
                    jj = node_bin[node]
                    if jj <= j:  # already crossed -> routes right
                        node = right[node]
                    else:
                        pend_node[n_pending] = node
                        pend_bin[n_pending] = jj
                        n_pending += 1
                        node = left[node]
                else:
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
            new_leaf = leaf_value[node]
            row[j + 1] += new_leaf - current_leaf
            current_leaf = new_leaf

        # -- NaN bin: f routes via its learned default direction --------------- #
        if supports_nan:
            node = start
            fv = feature[node]
            while fv >= 0:
                if fv == f:
                    go_left = default_left[node] != 0
                else:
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
            nan_corr += leaf_value[node] - actual_leaf

    # -- deltas -> margins: seed into column 0, prefix-sum the rest ------------ #
    row[0] += base + seed_corr
    for b in range(1, s + 1):
        row[b] += row[b - 1]
    if supports_nan:
        row[s + 1] = base + nan_corr


@njit(cache=True)
def path_sweep_fused_kernel(
    X, y,
    root_of_tree, feature, threshold, left, right, default_left, leaf_value,
    category_offsets, category_values,
    node_bin, op_le, supports_nan, base_score, max_path,
    s_of, bin_offsets, feature_mask, max_cols,
    mode, weights_flat, loss_id, param, link_id,
    loss_sums, baseline_sum, bins_flat, incident_link, total_link, full_margin,
):
    """One pass over the rows serving both fused consumers. Per row: one descent
    of the whole forest (yields the row's margin and every feature's path
    incidences), a counting sort grouping the incidences by feature, then each
    incident feature's sweep consumed in place. All scratch is allocated once and
    reused across rows: O(T*D + F + max_s).

    MODE_EFPI: ``loss_sums[f] += sum_b w_fb * loss(margin_fb) - baseline_loss``
    per incident row, ``baseline_sum[0] += baseline_loss`` for every row.
    MODE_PDP: ``bins_flat[f-block] += link(margin_fb)`` per incident row,
    ``incident_link[f] += link(margin)`` alongside, ``total_link[0] += link(margin)``
    for every row -- the driver adds the non-incident rows' contribution per bin."""
    n = X.shape[0]
    n_trees = root_of_tree.shape[0]
    n_features = s_of.shape[0]

    incidence_cap = n_trees * max_path
    tree_leaf = np.empty(n_trees, np.float64)
    inc_feature = np.empty(incidence_cap, np.int32)
    inc_tree = np.empty(incidence_cap, np.int32)
    inc_entry = np.empty(incidence_cap, np.int32)
    sorted_entry = np.empty(incidence_cap, np.int32)
    sorted_leaf = np.empty(incidence_cap, np.float64)
    group_start = np.empty(n_features + 1, np.int64)
    cursor = np.empty(n_features, np.int64)
    counts = np.zeros(n_features, np.int64)
    pend_node = np.empty(max_path, np.int32)
    pend_bin = np.empty(max_path, np.int32)
    seen = np.empty(max_path, np.int32)
    row = np.empty(max_cols, np.float64)

    for i in range(n):
        # -- main descent: route every tree by the row's actual values --------- #
        m = 0
        margin = 0.0
        for t in range(n_trees):
            node = root_of_tree[t]
            n_seen = 0
            fv = feature[node]
            while fv >= 0:
                is_dup = False
                for k in range(n_seen):
                    if seen[k] == fv:
                        is_dup = True
                        break
                if not is_dup:  # first f-node on this pair's path
                    seen[n_seen] = fv
                    n_seen += 1
                    inc_feature[m] = fv
                    inc_tree[m] = t
                    inc_entry[m] = node
                    m += 1
                    counts[fv] += 1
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
            tree_leaf[t] = leaf_value[node]
            margin += leaf_value[node]
        margin += base_score
        full_margin[i] = margin

        # -- the row's full-model consumer term --------------------------------- #
        if mode == MODE_EFPI:
            base_value = _loss_value(margin, y[i], loss_id, param, link_id)
            baseline_sum[0] += base_value
        else:
            base_value = _link_value(margin, link_id)
            total_link[0] += base_value

        # -- stable counting sort: incidences grouped by feature, tree order --- #
        group_start[0] = 0
        for f in range(n_features):
            group_start[f + 1] = group_start[f] + counts[f]
            cursor[f] = group_start[f]
            counts[f] = 0  # reset for the next row
        for k in range(m):
            fv = inc_feature[k]
            pos = cursor[fv]
            sorted_entry[pos] = inc_entry[k]
            sorted_leaf[pos] = tree_leaf[inc_tree[k]]
            cursor[fv] += 1

        # -- per incident feature: sweep, then consume in place ---------------- #
        for f in range(n_features):
            lo = group_start[f]
            hi = group_start[f + 1]
            if lo == hi or feature_mask[f] == 0:
                continue
            s = s_of[f]
            n_cols = s + 2 if supports_nan else s + 1
            _sweep_feature(
                X, i, f, s, margin, sorted_entry[lo:hi], sorted_leaf[lo:hi],
                feature, threshold, left, right, default_left, leaf_value,
                category_offsets, category_values,
                node_bin, op_le, supports_nan, pend_node, pend_bin, row,
            )
            offset = bin_offsets[f]
            if mode == MODE_EFPI:
                score = _row_efpi_score(
                    row, n_cols, y[i], weights_flat[offset:offset + n_cols],
                    loss_id, param, link_id,
                )
                loss_sums[f] += score - base_value
            else:
                _row_pdp_accumulate(
                    row, n_cols, bins_flat[offset:offset + n_cols], link_id
                )
                incident_link[f] += base_value


@njit(cache=True)
def path_sweep_matrix_kernel(
    X, f, s, tree_mask, full_margin,
    root_of_tree, feature, threshold, left, right, default_left, leaf_value,
    category_offsets, category_values,
    node_bin, op_le, supports_nan, max_path,
    M,
):
    """Fill one feature's dense margin matrix ``M[n, s+2]`` (rows are written
    whole, so the caller may pass uninitialized memory; the NaN column is absent
    when unsupported). Per row: descend the trees that split on ``f``
    (``tree_mask``) with the row's actual values to collect each pair's first
    ``f``-node and actual leaf, then sweep the group. Scratch is O(T + D)."""
    n = X.shape[0]
    n_trees = root_of_tree.shape[0]
    entry_buf = np.empty(n_trees, np.int32)   # at most one entry per tree
    leaf_buf = np.empty(n_trees, np.float64)
    pend_node = np.empty(max_path, np.int32)
    pend_bin = np.empty(max_path, np.int32)
    for i in range(n):
        count = 0
        for t in range(n_trees):
            if tree_mask[t] == 0:
                continue
            node = root_of_tree[t]
            entry = np.int32(-1)
            fv = feature[node]
            while fv >= 0:
                if fv == f and entry < 0:
                    entry = node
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
            if entry >= 0:  # f is on this row's path in this tree
                entry_buf[count] = entry
                leaf_buf[count] = leaf_value[node]
                count += 1
        _sweep_feature(
            X, i, f, s, full_margin[i], entry_buf[:count], leaf_buf[:count],
            feature, threshold, left, right, default_left, leaf_value,
            category_offsets, category_values,
            node_bin, op_le, supports_nan, pend_node, pend_bin, M[i],
        )


class PathSweepEngine(NumbaEngineBase):
    """Sweep backend running the compiled row-by-row path sweep."""

    _fused_kernel = staticmethod(path_sweep_fused_kernel)
    _matrix_kernel = staticmethod(path_sweep_matrix_kernel)


class PathSweepAlgorithm(EFPIAlgorithm):
    """Compiled per-row path-sweep engine (``approach="path_sweep"``).

    Supplies the split-prediction stream from the numba engine's native dense per-feature
    matrices, and overrides the exact-EFPI and PDP paths with fused in-kernel consumers
    for the built-in row-linear metrics -- the loss / link is evaluated only where the
    margin changes and the full ``(n, s+2)`` matrix is never materialized. Custom metrics
    fall back to the shared streaming consumer; the sampled path is the shared one
    unchanged (so it stays bit-for-bit with the other engines under a shared seed)."""

    _engine_cls = PathSweepEngine

    def __init__(self, model):
        self._load(model)
        self._engine = self._engine_cls(self.ensemble)

    # -- prediction + split-prediction streams ------------------------------- #
    def predict_margin(self, X: np.ndarray) -> np.ndarray:
        return self._engine.predict_margin(X)

    def matrix_per_feature(self, X, progress_desc: Optional[str] = None):
        """Native dense per-feature matrices straight from the compiled sweep."""
        yield from self._engine.feature_matrices(X)

    def iter_split_predictions(
        self,
        X: np.ndarray,
        features: Optional[set] = None,
        progress_desc: Optional[str] = None,
    ) -> Iterator[SplitPrediction]:
        """Per-interval stream, drained from the native dense matrices (the sweep kernel
        is skipped for features outside ``features``). Only the shared generic consumers
        use this (custom metrics); the built-in metrics take the fused paths below."""
        for feature, thresholds, margins in self._engine.feature_matrices(X, features):
            s = thresholds.shape[0]
            yield SplitPrediction(feature, 0, None, margins[:, 0].copy())
            for k in range(1, s + 1):
                yield SplitPrediction(feature, k, float(thresholds[k - 1]), margins[:, k].copy())
            if self.ensemble.supports_nan:
                yield SplitPrediction(
                    feature, s + 1, float("nan"), margins[:, s + 1].copy(), is_nan=True
                )

    # -- fused overrides ----------------------------------------------------- #
    def pdp(self, X, features=None, centered: bool = True) -> dict[int, PDPResult]:
        wanted_features = None if features is None else set(features)
        per_feature, full_margin = self._engine.pdp_fused(X, LINK_IDS[self.link], wanted_features)
        center = (
            float(np.mean(to_prediction(full_margin, self.link))) if centered else 0.0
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

    def _efpi_exact(self, X, y, metric: ScoringFunction) -> dict[int, float]:
        spec = _fused_loss_spec(metric)
        if spec is None:  # custom row-linear metric -> shared streaming consumer
            return super()._efpi_exact(X, y, metric)
        loss_id, param = spec
        y = np.asarray(y, dtype=np.float64)
        expected_primitive, full_margin = self._engine.efpi_fused(
            X, y, loss_id, param, LINK_IDS[self.link]
        )
        baseline_score = metric(y, to_prediction(full_margin, self.link))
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
