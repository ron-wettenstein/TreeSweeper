"""Per-row path sweep: the telescoping threshold sweep run independently per row,
compiled with numba. Complexity O(n*T*D^2) time for the benign case (see below)
with O(T*D + F + max_s) working memory -- scratch is per row and reused, never
per (row, tree, feature).

Idea (per-row version of the GTIL sweep)
----------------------------------------
The global sweep predicts, per distinct threshold ``th`` of feature ``f``, the
sub-trees of every ``f``-node at ``th``. For one row most of those predictions are
zero: the sub-tree of node ``v`` contributes only if the row actually reaches
``v``. And the rows that reach ``v`` when ``f`` sits just below ``th`` are exactly
the rows whose *current prediction path* (with ``f`` pinned to the current
interval) passes through ``v`` -- both probe values route identically at every
other ``f``-split, so reaching ``v`` is decided by the current path alone.

So instead of building sub-tree ensembles and predicting them on everyone, each
row maintains its own prediction path while ``f``'s value sweeps left to right
(:func:`_sweep_feature`, one (row, feature) group of incident pairs per call --
a plain ``@njit`` function so the per-call overhead amortizes over the group's
pair sweeps, unlike an ``inline="always"`` helper per pair which measurably
slows the hot loop):

  1. descend once with ``f`` in the leftmost interval (every ``f``-split routes
     left), stashing each ``f``-node encountered on the path -- the *pending
     flips*, each tagged with its threshold bin. This stack is the O(1)
     "which sub-trees participate in my path" lookup;
  2. the next prediction change happens at the smallest pending bin ``j``: the
     path below that node is replaced by re-descending from its right child
     (that re-descent *is* the sub-tree prediction, O(D) instead of a model
     evaluation over all rows). Deeper pending flips left the path, so they are
     dropped; new ``f``-nodes met on the way down (still routing left) become
     pending. The leaf delta lands in interval column ``j + 1``;
  3. repeat until no flips are pending. Each node enters the path at most once
     per sweep (the value only grows), so a sweep costs O((P + 1) * D) with
     ``P`` = number of prediction changes -- O(D^2) per (row, tree) in the
     benign case, never worse than O(K * D).

Only (row, tree) pairs whose *actual* prediction path contains an ``f``-node can
change, and both kernels find them row by row -- there is no materialized
incidence list:

  * :func:`path_sweep_fused_kernel` (exact EFPI / PDP): per row, one descent of
    the whole forest collects the path incidences of *all* features into O(T*D)
    scratch, a per-row counting sort groups them by feature, and each incident
    feature's sweep is consumed in place (loss / link evaluated only where the
    margin changes; see :mod:`numba_forest`). Rows that never meet a feature
    contribute their full-model term, added once by the driver.
  * :func:`path_sweep_matrix_kernel` (dense per-feature matrices for the
    custom-metric streaming path): per (row, selected feature), one descent
    restricted to the trees that split on the feature (static ``feature_trees``
    mask).
  * :func:`path_sweep_sampled_kernel` (sampled FPI -- F1, AUCROC, ...): the same
    per-(row, feature) walk, but each repetition's permuted margin is gathered
    straight from the row's O(s) bin vector, so the dense matrix is never built;
    ``batch_size`` batches the repetitions to cap memory at O(batch * n)
    (see ``SAMPLED_EFPI.md``).

The NaN bin is one extra default-direction descent per incident pair.
Single-threaded by design (see :mod:`numba_forest`).
"""
from __future__ import annotations

from typing import Iterator, Optional

import numpy as np
from numba import njit

from fastefpi.core.model_operations import SplitPrediction
from fastefpi.core.result_types import PDPResult, bin_ids, to_prediction
from fastefpi.scoring import R2, Recall, ScoringFunction
from fastefpi.algorithms.base import EFPIAlgorithm
from fastefpi.algorithms.numba_forest import (
    MODE_EFPI,
    NumbaEngineBase,
    _fused_loss_spec,
    _loss_value,
    _row_efpi_score,
    _row_pdp_accumulate,
)


@njit(cache=True)
def _sweep_feature(
    X, i, f, s, base, entry_nodes, actual_leaves,
    feature, threshold, left, right, default_left, leaf_value, node_bin, op_le,
    supports_nan, pend_node, pend_bin, row,
):
    """Sweep one (row, feature) group and leave the full margin-per-bin vector in
    ``row[0:n_cols]``. ``base`` is the row's full-model margin; ``entry_nodes[e]``
    is the first ``f``-node on the e-th incident pair's actual prediction path
    (the walk above it is ``f``-independent, so every conditional walk can start
    there); ``actual_leaves[e]`` that pair's actual leaf. ``row`` is zeroed here,
    deltas land in ``row[bin + 1]`` and are prefix-summed on top of the seed.
    With no incident pairs every bin is the plain ``base``."""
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
                if x != x:
                    go_left = default_left[node] != 0
                elif op_le:
                    go_left = x <= threshold[node]
                else:
                    go_left = x < threshold[node]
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
                    if x != x:
                        go_left = default_left[node] != 0
                    elif op_le:
                        go_left = x <= threshold[node]
                    else:
                        go_left = x < threshold[node]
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
                    if x != x:
                        go_left = default_left[node] != 0
                    elif op_le:
                        go_left = x <= threshold[node]
                    else:
                        go_left = x < threshold[node]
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
    node_bin, op_le, supports_nan, base_score, max_path,
    s_of, bin_offsets, feature_mask, max_cols,
    mode, weights_flat, loss_id, param, apply_sigmoid,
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
                if x != x:
                    go_left = default_left[node] != 0
                elif op_le:
                    go_left = x <= threshold[node]
                else:
                    go_left = x < threshold[node]
                node = left[node] if go_left else right[node]
                fv = feature[node]
            tree_leaf[t] = leaf_value[node]
            margin += leaf_value[node]
        margin += base_score
        full_margin[i] = margin

        # -- the row's full-model consumer term --------------------------------- #
        if mode == MODE_EFPI:
            base_value = _loss_value(margin, y[i], loss_id, param, apply_sigmoid)
            baseline_sum[0] += base_value
        else:
            base_value = 1.0 / (1.0 + np.exp(-margin)) if apply_sigmoid else margin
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
                node_bin, op_le, supports_nan, pend_node, pend_bin, row,
            )
            offset = bin_offsets[f]
            if mode == MODE_EFPI:
                score = _row_efpi_score(
                    row, n_cols, y[i], weights_flat[offset:offset + n_cols],
                    loss_id, param, apply_sigmoid,
                )
                loss_sums[f] += score - base_value
            else:
                _row_pdp_accumulate(
                    row, n_cols, bins_flat[offset:offset + n_cols], apply_sigmoid
                )
                incident_link[f] += base_value


@njit(cache=True)
def _collect_feature_entries(
    X, i, f, tree_mask,
    root_of_tree, feature, threshold, left, right, default_left, leaf_value, op_le,
    entry_buf, leaf_buf,
):
    """Descend the ``tree_mask``-selected trees with row ``i``'s actual values and
    record, per tree whose path meets an ``f``-node, that first node and the pair's
    actual leaf (the inputs of :func:`_sweep_feature`). Returns the pair count."""
    count = 0
    for t in range(root_of_tree.shape[0]):
        if tree_mask[t] == 0:
            continue
        node = root_of_tree[t]
        entry = np.int32(-1)
        fv = feature[node]
        while fv >= 0:
            if fv == f and entry < 0:
                entry = node
            x = X[i, fv]
            if x != x:
                go_left = default_left[node] != 0
            elif op_le:
                go_left = x <= threshold[node]
            else:
                go_left = x < threshold[node]
            node = left[node] if go_left else right[node]
            fv = feature[node]
        if entry >= 0:  # f is on this row's path in this tree
            entry_buf[count] = entry
            leaf_buf[count] = leaf_value[node]
            count += 1
    return count


@njit(cache=True)
def path_sweep_matrix_kernel(
    X, f, s, tree_mask, full_margin,
    root_of_tree, feature, threshold, left, right, default_left, leaf_value,
    node_bin, op_le, supports_nan, max_path,
    M,
):
    """Fill one feature's dense margin matrix ``M[n, s+2]`` (rows are written
    whole, so the caller may pass uninitialized memory; the NaN column is absent
    when unsupported). Per row: collect the incident pairs, sweep the group into
    the matrix row. Scratch is O(T + D)."""
    n = X.shape[0]
    n_trees = root_of_tree.shape[0]
    entry_buf = np.empty(n_trees, np.int32)   # at most one entry per tree
    leaf_buf = np.empty(n_trees, np.float64)
    pend_node = np.empty(max_path, np.int32)
    pend_bin = np.empty(max_path, np.int32)
    for i in range(n):
        count = _collect_feature_entries(
            X, i, f, tree_mask, root_of_tree, feature, threshold, left, right,
            default_left, leaf_value, op_le, entry_buf, leaf_buf,
        )
        _sweep_feature(
            X, i, f, s, full_margin[i], entry_buf[:count], leaf_buf[:count],
            feature, threshold, left, right, default_left, leaf_value,
            node_bin, op_le, supports_nan, pend_node, pend_bin, M[i],
        )


@njit(cache=True)
def path_sweep_sampled_kernel(
    X, f, s, tree_mask, full_margin,
    root_of_tree, feature, threshold, left, right, default_left, leaf_value,
    node_bin, op_le, supports_nan, max_path,
    permuted_bins, out_margins,
):
    """Fused sampled-FPI gather for one feature: per row, sweep the row's O(s)
    margin-per-bin vector (same walk as the matrix kernel) and immediately read
    each repetition's donor bin out of it --
    ``out_margins[r, i] = row_margins[permuted_bins[r, i]]`` -- so only the row
    vector ever exists; the ``(n, s+2)`` matrix is never materialized. Scratch is
    O(T + D + s)."""
    n = X.shape[0]
    n_trees = root_of_tree.shape[0]
    n_reps = permuted_bins.shape[0]
    n_cols = s + 2 if supports_nan else s + 1
    entry_buf = np.empty(n_trees, np.int32)
    leaf_buf = np.empty(n_trees, np.float64)
    pend_node = np.empty(max_path, np.int32)
    pend_bin = np.empty(max_path, np.int32)
    row = np.empty(n_cols, np.float64)
    for i in range(n):
        count = _collect_feature_entries(
            X, i, f, tree_mask, root_of_tree, feature, threshold, left, right,
            default_left, leaf_value, op_le, entry_buf, leaf_buf,
        )
        _sweep_feature(
            X, i, f, s, full_margin[i], entry_buf[:count], leaf_buf[:count],
            feature, threshold, left, right, default_left, leaf_value,
            node_bin, op_le, supports_nan, pend_node, pend_bin, row,
        )
        for r in range(n_reps):
            out_margins[r, i] = row[permuted_bins[r, i]]


class PathSweepEngine(NumbaEngineBase):
    """Sweep backend running the compiled row-by-row path sweep."""

    _fused_kernel = staticmethod(path_sweep_fused_kernel)
    _matrix_kernel = staticmethod(path_sweep_matrix_kernel)
    _sampled_kernel = staticmethod(path_sweep_sampled_kernel)


class PathSweepAlgorithm(EFPIAlgorithm):
    """Compiled per-row path-sweep engine (``approach="path_sweep"``).

    Supplies the split-prediction stream from the numba engine's native dense per-feature
    matrices, and overrides all three importance/PDP paths with fused in-kernel consumers:
    exact EFPI and PDP for the built-in row-linear metrics (loss / link evaluated only
    where the margin changes), and the sampled estimator for *any* metric (each
    repetition's donor bin gathered straight from the per-row sweep vector, see
    ``SAMPLED_EFPI.md``) -- so the ``(n, s+2)`` matrix is never materialized on any of
    them. Custom row-linear metrics fall back to the shared streaming consumer. The
    sampled override scores the identical permuted vectors in the identical order as the
    shared consumer, so it stays bit-for-bit with the other engines (and
    ``NaiveReference``) under a shared seed, for every ``batch_size``."""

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
        per_feature, full_margin = self._engine.pdp_fused(X, self.is_classifier, wanted_features)
        center = (
            float(np.mean(to_prediction(full_margin, self.is_classifier))) if centered else 0.0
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

    def _efpi_sampled(
        self, X, y, metric: ScoringFunction, repetitions: int, rng,
        batch_size: Optional[int] = None,
    ) -> dict[int, float]:
        """Fused sampled estimator (any metric): draws the same permutations in the
        same order as the shared consumer, but gathers each repetition's permuted
        margins inside the kernel -- O(batch * n) working memory instead of
        O(n * (s + repetitions)), at one sweep pass per batch. Bit-for-bit equal to
        the shared consumer for every ``batch_size``."""
        engine = self._engine
        X = engine._prepared(X)
        full_margin = engine.predict_margin(X)
        baseline_score = metric(y, to_prediction(full_margin, self.is_classifier))
        n_rows = X.shape[0]
        batch = repetitions if batch_size is None else min(batch_size, repetitions)
        importance: dict[int, float] = {}
        for feature in engine.data.features:
            thresholds = engine.data.thresholds[feature]
            row_bins = bin_ids(X[:, feature], thresholds, self.ensemble.searchsorted_side)
            score_sum = 0.0
            for batch_start in range(0, repetitions, batch):
                batch_reps = min(batch, repetitions - batch_start)
                permuted_bins = np.empty((batch_reps, n_rows), dtype=np.int64)
                for rep in range(batch_reps):
                    permuted_bins[rep] = row_bins[rng.permutation(n_rows)]
                permuted_margins = engine.sampled_margins(
                    X, feature, permuted_bins, full_margin
                )
                permuted_preds = to_prediction(permuted_margins, self.is_classifier)
                for rep in range(batch_reps):
                    score_sum += metric(y, permuted_preds[rep])
            importance[feature] = metric.signed_importance(
                score_sum / repetitions - baseline_score
            )
        return importance

    def _efpi_exact(self, X, y, metric: ScoringFunction) -> dict[int, float]:
        spec = _fused_loss_spec(metric)
        if spec is None:  # custom row-linear metric -> shared streaming consumer
            return super()._efpi_exact(X, y, metric)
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
