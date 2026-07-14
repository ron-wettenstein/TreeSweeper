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

from typing import Iterator, Optional

import numpy as np
from numba import njit

from fastefpi.core.model_operations import SplitPrediction
from fastefpi.core.result_types import PDPResult, to_prediction
from fastefpi.scoring import R2, Recall, ScoringFunction
from fastefpi.algorithms.base import EFPIAlgorithm
from fastefpi.algorithms.numba_forest import (
    MODE_EFPI,
    MODE_MATRIX,
    MODE_PDP,
    NumbaEngineBase,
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
