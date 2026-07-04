"""Interval-DFS engine: a treelite-free reimplementation of the FastFPI sweep.

Self-contained experimental engine (nothing in the existing package is modified).
:class:`TraversalFPI` mirrors the public ``FastFPI`` API (``pdp``,
``permutation_importance``, ``predict``) but replaces the per-threshold
sub-model machinery (``SubtreeBuilder`` + one ``ModelBuilder.commit`` and GTIL
predict per distinct threshold) with vectorized numpy traversals of the flat
node arrays.

Algorithm
---------
For a row ``x`` and a tree, the prediction as a function of feature ``f``'s
value is piecewise constant. The pieces are enumerated by a traversal whose
state carries the validity range of ``f`` as an *inclusive bin-index interval*
``[lo, hi]`` over the feature's global sorted distinct thresholds:

  * a node splitting on another feature routes by ``x`` (NaN via the learned
    default direction) -- one successor state;
  * a node splitting on ``f`` at threshold ``ths[j]`` sends bins ``<= j`` left
    and bins ``>= j+1`` right (this holds for both ``<`` and ``<=`` because the
    bin ids are built with the matching ``searchsorted`` side) -- the state
    *diverges* into both children when ``j`` falls inside ``[lo, hi)``, and
    empty ranges are dropped, which also neutralizes duplicate thresholds on a
    path.

Each leaf reached is one piece; per (row, tree) the pieces partition bins
``0..s`` exactly, so the enumeration is exact -- including under nested
same-feature splits, where a diverged path diverges again ("re-arming").

Only (row, tree) pairs whose *actual* prediction path contains an ``f``-node
can have a non-constant piece function (the conditional path follows the real
path until the first ``f``-node), so one shared main descent selects, per
feature, exactly the pairs that need the DFS. All other pairs are handled by
bookkeeping off the full-model margin. Summing path-feature incidences over
features gives at most D per (row, tree), hence total work O(n*T*D^2) plus
O(D) per extra divergence (worst case O(n*T*K*D), matching the existing sweep,
reached only when predictions genuinely change at every threshold).

Output contract matches ``SplitValuePredictor.matrix_per_feature``: per feature
an ``(n, s+2)`` float64 raw-margin matrix whose columns are the ``s+1`` finite
intervals followed by the NaN bin (absent for models that reject NaN), aligned
1:1 with ``bin_ids``. Everything runs in float64 on ``prepare_input``-rounded
rows, so routing and accumulation match the existing GTIL-based backend.
"""
from __future__ import annotations

from typing import Iterator, Optional

import numpy as np

from fastefpi.model_io import load_model
from fastefpi.pdp_and_fpi import PDPResult, bin_ids, interval_counts, to_prediction
from fastefpi.scoring import LogLoss, MSE, ScoringFunction
from fastefpi.tree_operations import TreeEnsemble

_EMPTY_I8 = np.empty(0, dtype=np.int64)
_EMPTY_F8 = np.empty(0, dtype=np.float64)


class _FlatForest:
    """All trees concatenated into flat arrays indexed by a global node id."""

    def __init__(self, ensemble: TreeEnsemble):
        trees = ensemble.trees
        sizes = np.array([t.feature.shape[0] for t in trees], dtype=np.int64)
        offsets = np.concatenate(([0], np.cumsum(sizes)))
        self.n_trees = len(trees)
        self.root_of_tree = offsets[:-1].copy()  # (T,) global id of each root
        per_node_offset = np.repeat(offsets[:-1], sizes)

        def cat(name: str) -> np.ndarray:
            return np.concatenate([getattr(t, name) for t in trees])

        self.feature = cat("feature").astype(np.int64)       # -1 at leaves
        self.threshold = cat("threshold").astype(np.float64)
        left, right = cat("left"), cat("right")
        self.left = np.where(left >= 0, left + per_node_offset, -1)
        self.right = np.where(right >= 0, right + per_node_offset, -1)
        self.default_left = cat("default_left").astype(bool)
        self.leaf_value = cat("leaf_value").astype(np.float64)


class IntervalDFSEngine:
    """Produces per-feature margin matrices via vectorized interval-DFS."""

    def __init__(self, ensemble: TreeEnsemble):
        self.ens = ensemble
        self.forest = _FlatForest(ensemble)
        self.base_score = float(sum(ensemble.base_scores)) if ensemble.base_scores else 0.0

    # -- routing -------------------------------------------------------------- #
    def _go_left(
        self, values: np.ndarray, thresholds: np.ndarray, default_left: np.ndarray
    ) -> np.ndarray:
        if self.ens.comparison_op == "<":
            cond = values < thresholds
        else:
            cond = values <= thresholds
        missing = np.isnan(values)
        if missing.any():
            cond = np.where(missing, default_left, cond)
        return cond

    # -- shared main descent ---------------------------------------------------#
    def _main_descent(
        self, X: np.ndarray, record_path_features: bool
    ) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Route every (tree, row) pair down its tree. Pair ``p`` is
        ``tree_index * n + row_index``. Returns ``(pair_row, pair_leaf_margin,
        path_features)`` where ``path_features[p, level]`` is the split feature
        the pair saw at that depth (-1 once it settled in a leaf)."""
        fr = self.forest
        n = X.shape[0]
        pair_row = np.tile(np.arange(n, dtype=np.int64), fr.n_trees)
        node = np.repeat(fr.root_of_tree, n)
        n_pairs = node.shape[0]
        path_feature_columns: list[np.ndarray] = []
        alive = np.flatnonzero(fr.feature[node] >= 0)
        while alive.size:
            nd = node[alive]
            split_feature = fr.feature[nd]
            if record_path_features:
                column = np.full(n_pairs, -1, dtype=np.int64)
                column[alive] = split_feature
                path_feature_columns.append(column)
            go_left = self._go_left(
                X[pair_row[alive], split_feature], fr.threshold[nd], fr.default_left[nd]
            )
            node[alive] = np.where(go_left, fr.left[nd], fr.right[nd])
            alive = alive[fr.feature[node[alive]] >= 0]
        pair_leaf_margin = fr.leaf_value[node]
        path_features = None
        if record_path_features:
            path_features = (
                np.stack(path_feature_columns, axis=1)
                if path_feature_columns
                else np.empty((n_pairs, 0), dtype=np.int64)
            )
        return pair_row, pair_leaf_margin, path_features

    def predict_margin(self, X: np.ndarray) -> np.ndarray:
        X = self.ens.prepare_input(X)
        _, pair_leaf_margin, _ = self._main_descent(X, record_path_features=False)
        n = X.shape[0]
        return pair_leaf_margin.reshape(self.forest.n_trees, n).sum(axis=0) + self.base_score

    # -- feature -> affected pairs ---------------------------------------------#
    @staticmethod
    def _pairs_by_feature(path_features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Deduplicated (feature, pair) incidences of the main paths, sorted by
        feature then pair. Total size <= n_pairs * depth, i.e. O(D) per pair."""
        n_pairs, depth = path_features.shape
        flat_feature = path_features.ravel()
        flat_pair = np.tile(np.arange(n_pairs, dtype=np.int64), (depth, 1)).T.ravel()
        keep = flat_feature >= 0
        keys = np.unique(flat_feature[keep] * n_pairs + flat_pair[keep])
        return keys // n_pairs, keys % n_pairs

    # -- per-feature construction ----------------------------------------------#
    def _nan_bin_margin(
        self,
        X: np.ndarray,
        feature: int,
        pairs_f: np.ndarray,
        rows_f: np.ndarray,
        pair_leaf_margin: np.ndarray,
        full_margin: np.ndarray,
    ) -> np.ndarray:
        """Full-model margin per row when ``feature`` is set to NaN: re-route the
        affected pairs with ``feature`` forced onto its default direction and swap
        their leaf into the cached full margin."""
        fr = self.forest
        n = X.shape[0]
        node = fr.root_of_tree[pairs_f // n]
        alive = np.flatnonzero(fr.feature[node] >= 0)
        while alive.size:
            nd = node[alive]
            split_feature = fr.feature[nd]
            values = X[rows_f[alive], split_feature]
            values = np.where(split_feature == feature, np.nan, values)  # f := NaN
            go_left = self._go_left(values, fr.threshold[nd], fr.default_left[nd])
            node[alive] = np.where(go_left, fr.left[nd], fr.right[nd])
            alive = alive[fr.feature[node[alive]] >= 0]
        correction = np.bincount(
            rows_f, weights=fr.leaf_value[node] - pair_leaf_margin[pairs_f], minlength=n
        )
        return full_margin + correction

    def _feature_matrix(
        self,
        X: np.ndarray,
        feature: int,
        thresholds: np.ndarray,
        pairs_f: np.ndarray,
        pair_row: np.ndarray,
        pair_leaf_margin: np.ndarray,
        full_margin: np.ndarray,
    ) -> np.ndarray:
        fr = self.forest
        n = X.shape[0]
        n_thresholds = thresholds.shape[0]  # bins 0..n_thresholds inclusive

        if pairs_f.size == 0:  # feature never on any prediction path -> constant
            n_columns = n_thresholds + 1 + (1 if self.ens.supports_nan else 0)
            return np.tile(full_margin[:, None], (1, n_columns))

        rows_f = pair_row[pairs_f]

        # ---- interval DFS: enumerate every pair's pieces ---------------------#
        state_pair = np.arange(pairs_f.shape[0], dtype=np.int64)  # index into pairs_f
        state_node = fr.root_of_tree[pairs_f // n]
        state_lo = np.zeros(pairs_f.shape[0], dtype=np.int64)
        state_hi = np.full(pairs_f.shape[0], n_thresholds, dtype=np.int64)
        piece_pair: list[np.ndarray] = []
        piece_lo: list[np.ndarray] = []
        piece_value: list[np.ndarray] = []
        while state_node.size:
            node_feature = fr.feature[state_node]
            at_leaf = node_feature < 0
            if at_leaf.any():
                piece_pair.append(state_pair[at_leaf])
                piece_lo.append(state_lo[at_leaf])
                piece_value.append(fr.leaf_value[state_node[at_leaf]])
                keep = ~at_leaf
                state_pair, state_node = state_pair[keep], state_node[keep]
                state_lo, state_hi = state_lo[keep], state_hi[keep]
                node_feature = node_feature[keep]
                if not state_node.size:
                    break

            on_f = node_feature == feature
            other = ~on_f
            if other.any():
                nd = state_node[other]
                go_left = self._go_left(
                    X[rows_f[state_pair[other]], node_feature[other]],
                    fr.threshold[nd],
                    fr.default_left[nd],
                )
                routed_node = np.where(go_left, fr.left[nd], fr.right[nd])
                routed_pair = state_pair[other]
                routed_lo, routed_hi = state_lo[other], state_hi[other]
            else:
                routed_node = routed_pair = routed_lo = routed_hi = _EMPTY_I8

            if on_f.any():
                nd = state_node[on_f]
                # exact float match: thresholds and node arrays share one float64 source
                j = np.searchsorted(thresholds, fr.threshold[nd])
                pair_, lo, hi = state_pair[on_f], state_lo[on_f], state_hi[on_f]
                to_left = lo <= j        # bins <= j exist in the range
                to_right = hi >= j + 1   # bins >= j+1 exist in the range
                left_node = fr.left[nd][to_left]
                left_pair, left_lo = pair_[to_left], lo[to_left]
                left_hi = np.minimum(hi, j)[to_left]
                right_node = fr.right[nd][to_right]
                right_pair, right_hi = pair_[to_right], hi[to_right]
                right_lo = np.maximum(lo, j + 1)[to_right]
            else:
                left_node = left_pair = left_lo = left_hi = _EMPTY_I8
                right_node = right_pair = right_lo = right_hi = _EMPTY_I8

            state_node = np.concatenate([routed_node, left_node, right_node])
            state_pair = np.concatenate([routed_pair, left_pair, right_pair])
            state_lo = np.concatenate([routed_lo, left_lo, right_lo])
            state_hi = np.concatenate([routed_hi, left_hi, right_hi])

        pieces_pair = np.concatenate(piece_pair)
        pieces_lo = np.concatenate(piece_lo)
        pieces_value = np.concatenate(piece_value)

        # ---- pieces -> seed margin + per-boundary deltas ----------------------#
        order = np.lexsort((pieces_lo, pieces_pair))
        pieces_pair, pieces_lo, pieces_value = (
            pieces_pair[order], pieces_lo[order], pieces_value[order],
        )
        first = np.ones(pieces_pair.shape[0], dtype=bool)
        first[1:] = pieces_pair[1:] != pieces_pair[:-1]
        assert (pieces_lo[first] == 0).all(), "each pair's pieces must start at bin 0"

        # seed: swap each affected pair's actual leaf for its leftmost-bin leaf
        seed_correction = np.bincount(
            rows_f[pieces_pair[first]],
            weights=pieces_value[first] - pair_leaf_margin[pairs_f[pieces_pair[first]]],
            minlength=n,
        )
        seed_margin = full_margin + seed_correction

        later = np.flatnonzero(~first)  # sorted by (pair, lo): predecessor is index-1
        delta_flat = rows_f[pieces_pair[later]] * (n_thresholds + 1) + pieces_lo[later]
        delta_value = pieces_value[later] - pieces_value[later - 1]

        margins = np.bincount(
            delta_flat, weights=delta_value, minlength=n * (n_thresholds + 1)
        ).reshape(n, n_thresholds + 1)
        np.cumsum(margins, axis=1, out=margins)
        margins += seed_margin[:, None]

        if self.ens.supports_nan:
            nan_margin = self._nan_bin_margin(
                X, feature, pairs_f, rows_f, pair_leaf_margin, full_margin
            )
            margins = np.column_stack([margins, nan_margin])
        return margins

    # -- public driver -----------------------------------------------------------#
    def feature_matrices(self, X: np.ndarray) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        """Yields ``(feature, thresholds[s], margins[n, s+2])`` -- same contract
        (and feature order) as ``SplitValuePredictor.matrix_per_feature``; the NaN
        column is last and absent for models that reject NaN."""
        ens = self.ens
        X = ens.prepare_input(X)
        if not ens.supports_nan and np.isnan(X).any():
            raise ValueError(
                "X contains NaN but this model type (RandomForest / ExtraTrees) "
                "rejects NaN inputs."
            )
        pair_row, pair_leaf_margin, path_features = self._main_descent(
            X, record_path_features=True
        )
        n = X.shape[0]
        full_margin = (
            pair_leaf_margin.reshape(self.forest.n_trees, n).sum(axis=0) + self.base_score
        )
        incidence_feature, incidence_pair = self._pairs_by_feature(path_features)
        for feature in ens.features_with_splits():
            thresholds = ens.distinct_thresholds(feature)
            start, stop = np.searchsorted(incidence_feature, [feature, feature + 1])
            yield feature, thresholds, self._feature_matrix(
                X,
                feature,
                thresholds,
                incidence_pair[start:stop],
                pair_row,
                pair_leaf_margin,
                full_margin,
            )


# --------------------------------------------------------------------------- #
# Public API (mirrors FastFPI)
# --------------------------------------------------------------------------- #
class TraversalFPI:
    """Drop-in ``FastFPI`` replacement running on the interval-DFS engine."""

    def __init__(self, model):
        self.ensemble = load_model(model)
        self.is_classifier = self.ensemble.is_classifier
        self._engine = IntervalDFSEngine(self.ensemble)

    # -- helpers ------------------------------------------------------------- #
    def predict_margin(self, X) -> np.ndarray:
        return self._engine.predict_margin(X)

    def predict(self, X) -> np.ndarray:
        return to_prediction(self.predict_margin(X), self.is_classifier)

    # -- PDP ----------------------------------------------------------------- #
    def pdp(self, X, features=None, centered: bool = True) -> dict[int, PDPResult]:
        X = self.ensemble.prepare_input(X)
        center = float(np.mean(self.predict(X))) if centered else 0.0
        wanted_features = None if features is None else set(features)
        results: dict[int, PDPResult] = {}
        for feature, thresholds, margins in self._engine.feature_matrices(X):
            if wanted_features is not None and feature not in wanted_features:
                continue
            values = to_prediction(margins, self.is_classifier).mean(axis=0) - center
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

    # -- permutation importance --------------------------------------------- #
    def permutation_importance(
        self,
        X,
        y,
        metric: Optional[ScoringFunction] = None,
        repetitions: Optional[int] = None,
        random_state=None,
    ) -> dict[int, float]:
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
        baseline_score = metric(y, self.predict(X))
        n_rows = X.shape[0]
        importance: dict[int, float] = {}
        for feature, thresholds, margins in self._engine.feature_matrices(X):
            interval_row_counts = interval_counts(
                X, feature, thresholds, self.ensemble.searchsorted_side
            )
            expected_score = 0.0
            for k in range(margins.shape[1]):
                row_count = interval_row_counts[k]
                if row_count:  # empty intervals contribute exactly 0 -> skip the metric
                    interval_pred = to_prediction(margins[:, k], self.is_classifier)
                    expected_score += metric(y, interval_pred) * row_count / n_rows
            importance[feature] = metric.signed_importance(expected_score - baseline_score)
        return importance

    def _efpi_sampled(self, X, y, metric: ScoringFunction, repetitions: int, rng) -> dict[int, float]:
        baseline_score = metric(y, self.predict(X))
        n_rows = X.shape[0]
        importance: dict[int, float] = {}
        for feature, thresholds, margins in self._engine.feature_matrices(X):
            row_bins = bin_ids(X[:, feature], thresholds, self.ensemble.searchsorted_side)
            perms = np.empty((repetitions, n_rows), dtype=np.intp)
            for rep in range(repetitions):
                perms[rep] = rng.permutation(n_rows)
            permuted_bins = row_bins[perms]                                    # [reps, n]
            permuted_margins = margins[np.arange(n_rows)[None, :], permuted_bins]  # gather
            permuted_preds = to_prediction(permuted_margins, self.is_classifier)
            score_sum = 0.0
            for rep in range(repetitions):
                score_sum += metric(y, permuted_preds[rep])
            importance[feature] = metric.signed_importance(score_sum / repetitions - baseline_score)
        return importance
