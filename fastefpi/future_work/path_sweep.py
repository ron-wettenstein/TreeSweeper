"""Per-row path sweep: the telescoping threshold sweep run independently per row,
compiled with numba. Complexity O(n*T*D^2) for the benign case (see below).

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
row maintains its own prediction path while ``f``'s value sweeps left to right:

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
change (shared main descent from :mod:`numba_forest` selects them); the NaN bin
is one extra default-direction descent per affected pair. The kernel serves the
dense-matrix contract and the fused EFPI / PDP consumers (see
:mod:`numba_forest`). Single-threaded by design (see :mod:`numba_forest`).
"""
from __future__ import annotations

import numpy as np
from numba import njit

from fastefpi.model_io import load_model
from fastefpi.pdp_and_fpi import bin_ids, to_prediction
from fastefpi.scoring import LogLoss, MSE, ScoringFunction
from fastefpi.future_work.numba_forest import (
    MODE_EFPI,
    MODE_MATRIX,
    MODE_PDP,
    NumbaEngineBase,
    NumbaFPIMixin,
    _fused_loss_spec,
    _row_efpi_score,
    _row_pdp_accumulate,
)


@njit(cache=True)
def path_sweep_kernel(
    X, f, s, row_ptr, pairs, entry_nodes,
    feature, threshold, left, right, default_left, leaf_value,
    node_bin, op_le, supports_nan, pair_leaf, full_margin, max_path,
    mode, M, y, weights, loss_id, param, apply_sigmoid, out_rows, out_bins,
):
    """Per row: column 0 the leftmost-interval margin, columns ``1..s``
    cumulative interval margins, last column the NaN-bin margin (when
    ``supports_nan``) -- written to ``M`` (``mode == MODE_MATRIX``) or consumed
    in place (fused EFPI / PDP modes). Single-threaded by design."""
    n = X.shape[0]
    n_cols = s + 2 if supports_nan else s + 1
    pend_node = np.empty(max_path, np.int32)
    pend_bin = np.empty(max_path, np.int32)
    row_scratch = np.empty(n_cols if mode != MODE_MATRIX else 0, np.float64)
    for i in range(n):
        if mode == MODE_MATRIX:
            row = M[i]  # zero-initialized by the caller
        else:
            row = row_scratch
            for b in range(n_cols):
                row[b] = 0.0
        seed_corr = 0.0
        nan_corr = 0.0
        for e in range(row_ptr[i], row_ptr[i + 1]):
            p = pairs[e]
            # first f-node on this pair's path; the walk above it is
            # f-independent, so every conditional walk can start here
            start = entry_nodes[e]

            # -- leftmost-interval descent: every f-split routes left ---------- #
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
            seed_corr += current_leaf - pair_leaf[p]

            # -- sweep: flip the smallest pending bin, re-descend --------------- #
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

            # -- NaN bin: f routes via its learned default direction ------------ #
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
                nan_corr += leaf_value[node] - pair_leaf[p]

        # -- deltas -> margins: seed into column 0, prefix-sum the rest -------- #
        base = full_margin[i]
        row[0] += base + seed_corr
        for b in range(1, s + 1):
            row[b] += row[b - 1]
        if supports_nan:
            row[s + 1] = base + nan_corr

        if mode == MODE_EFPI:
            out_rows[i] = _row_efpi_score(
                row, n_cols, y[i], weights, loss_id, param, apply_sigmoid
            )
        elif mode == MODE_PDP:
            _row_pdp_accumulate(row, n_cols, out_bins, apply_sigmoid)


class PathSweepEngine(NumbaEngineBase):
    """Sweep backend running the compiled per-row path sweep."""

    _sweep_kernel = staticmethod(path_sweep_kernel)


class PathSweepFPI(NumbaFPIMixin):
    """Drop-in ``FastFPI`` replacement running on the per-row path-sweep engine."""

    _engine_cls = PathSweepEngine

    def __init__(self, model):
        self.ensemble = load_model(model)
        self.is_classifier = self.ensemble.is_classifier
        self._engine = self._engine_cls(self.ensemble)

    def predict_margin(self, X) -> np.ndarray:
        return self._engine.predict_margin(X)

    def predict(self, X) -> np.ndarray:
        return to_prediction(self.predict_margin(X), self.is_classifier)

    def permutation_importance(self, X, y, metric=None, repetitions=None, random_state=None):
        if metric is None:
            metric = LogLoss() if self.is_classifier else MSE()
        X = self.ensemble.prepare_input(X)
        y = np.asarray(y)

        if metric.is_row_linear:
            return self._efpi_linear(X, y, metric)
        if repetitions is None:
            raise ValueError(
                "A non-row-separable scoring function (e.g. F1, AUCROC) requires "
                "`repetitions` for the sampled estimator."
            )
        rng = np.random.default_rng(random_state)
        return self._efpi_sampled(X, y, metric, repetitions, rng)

    def _efpi_linear(self, X, y, metric: ScoringFunction) -> dict[int, float]:
        """Override to provide generic fallback for unknown row-linear metrics."""
        spec = _fused_loss_spec(metric)
        if spec is not None:
            return super()._efpi_linear(X, y, metric)
        return self._efpi_linear_generic_fallback(X, y, metric)

    def _efpi_linear_generic_fallback(self, X, y, metric: ScoringFunction) -> dict[int, float]:
        """Dense matrix fallback for unknown row-linear metrics."""
        baseline_score = metric(y, self.predict(X))
        n_rows = X.shape[0]
        importance: dict[int, float] = {}
        for feature, thresholds, interval_preds in self._engine.feature_matrices(X):
            preds = to_prediction(interval_preds, self.is_classifier)
            per_interval_scores = np.array([metric(y, preds[:, i]) for i in range(preds.shape[1])])
            per_interval_counts = np.bincount(
                bin_ids(X[:, feature], thresholds, self.ensemble.searchsorted_side),
                minlength=len(per_interval_scores)
            )
            expected_score = (per_interval_scores * per_interval_counts).sum() / n_rows
            importance[feature] = metric.signed_importance(expected_score - baseline_score)
        return importance

    def _efpi_sampled(self, X, y, metric: ScoringFunction, repetitions: int, rng) -> dict[int, float]:
        baseline_score = metric(y, self.predict(X))
        n_rows = X.shape[0]
        importance: dict[int, float] = {}
        for feature, thresholds, interval_preds in self._engine.feature_matrices(X):
            row_bins = bin_ids(X[:, feature], thresholds, self.ensemble.searchsorted_side)
            preds = to_prediction(interval_preds, self.is_classifier)

            perms = np.empty((repetitions, n_rows), dtype=np.intp)
            for rep in range(repetitions):
                perms[rep] = rng.permutation(n_rows)
            permuted_bins = row_bins[perms]
            permuted_margins = interval_preds[np.arange(n_rows)[None, :], permuted_bins]
            permuted_preds = to_prediction(permuted_margins, self.is_classifier)

            score_sum = 0.0
            for rep in range(repetitions):
                score_sum += metric(y, permuted_preds[rep])
            importance[feature] = metric.signed_importance(score_sum / repetitions - baseline_score)
        return importance
