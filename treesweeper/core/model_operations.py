"""Internal tree representation, sub-tree / ensemble construction, GTIL prediction,
and the split-value prediction sweep that powers PDP and EFPI.

Everything that produces a prediction goes through treelite GTIL on *raw margins*
(``pred_margin=True``) so the additive decomposition used by the sweep stays valid
for both regressors and binary classifiers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np
import treelite


# --------------------------------------------------------------------------- #
# Internal structural representation
# --------------------------------------------------------------------------- #
@dataclass
class Tree:
    """A single tree as flat arrays indexed by a contiguous node id.

    Leaves are marked by ``feature == -1``. A categorical split sends a value whose
    integer category is in its list (``category_values[category_offsets[n]:
    category_offsets[n + 1]]``, sorted) *left*, any other non-NaN value right, and NaN
    via ``default_left``; ``model_io`` normalizes every source library to this form.
    """

    feature: np.ndarray           # int64, split feature per node, -1 at leaves
    threshold: np.ndarray         # float64, numerical split threshold (NaN at categorical splits)
    left: np.ndarray              # int64 child id, -1 at leaves
    right: np.ndarray             # int64 child id, -1 at leaves
    default_left: np.ndarray      # bool, NaN routing
    leaf_value: np.ndarray        # float64, leaf output (0 at internal nodes)
    parent: np.ndarray            # int64, parent id, -1 at root
    is_categorical: np.ndarray    # bool, categorical split
    category_offsets: np.ndarray  # int64 (n_nodes + 1,), CSR offsets into category_values
    category_values: np.ndarray   # int64, left-going categories of each categorical split

    def is_leaf(self, n: int) -> bool:
        return self.feature[n] == -1

    def categories(self, n: int) -> list[int]:
        """Sorted left-going categories of categorical split ``n``."""
        return self.category_values[self.category_offsets[n]:self.category_offsets[n + 1]].tolist()

    def path_to_root(self, n: int) -> list[int]:
        path = []
        while n != -1:
            path.append(int(n))
            n = int(self.parent[n])
        path.reverse()
        return path

    def has_feature_ancestor(self, n: int, feature: int) -> bool:
        return any(self.feature[p] == feature for p in self.path_to_root(n)[:-1])

    def has_same_threshold_feature_ancestor(self, n: int, feature: int, threshold: float) -> bool:
        return any(
            self.feature[p] == feature and float(self.threshold[p]) == threshold
            for p in self.path_to_root(n)[:-1]
        )


@dataclass(frozen=True)
class SplitNode:
    tree_idx: int
    node_id: int
    feature: int
    threshold: float


class TreeEnsemble:
    """Structural view of the whole forest (no prediction logic here)."""

    def __init__(
        self,
        trees: list[Tree],
        n_features: int,
        base_scores: tuple[float, ...],
        threshold_type: str,
        leaf_output_type: str,
        comparison_op: str = "<",
        task: str = "regression",
        link: str = "identity",
        supports_nan: bool = True,
        input_threshold_type: str = "float64",
    ):
        self.trees = trees
        self.n_features = n_features
        self.base_scores = base_scores
        self.threshold_type = threshold_type
        self.leaf_output_type = leaf_output_type
        self.comparison_op = comparison_op  # "<" or "<="
        self.task = task  # "regression" | "binary" (picks the default metric)
        # Inverse link mapping the raw margin to the model's prediction:
        # "identity" | "sigmoid" | "exp". Applied only at the metric / PDP boundary.
        self.link = link
        self.supports_nan = supports_nan  # False: model rejects NaN inputs -> no NaN bin
        # Precision the *source* model routes splits at: XGBoost casts inputs to
        # float32, LightGBM / sklearn are float64. See `prepare_input`.
        self.input_threshold_type = input_threshold_type
        self._splits: Optional[dict[int, list[SplitNode]]] = None
        self._full_model: Optional[treelite.Model] = None

    def prepare_input(self, X: np.ndarray) -> np.ndarray:
        """Contiguous float64 view of ``X`` with feature values rounded to the
        *source* model's split precision. XGBoost trains and evaluates splits on
        float32-cast inputs, so comparing our (float32-derived) thresholds against
        raw float64 values would route boundary rows to different leaves than the
        deployed model. Rounding here reproduces the native model to ~1e-6; LightGBM /
        sklearn are natively float64 and pass through unchanged. Leaf accumulation and
        the split-value sweep still run in float64 (only the data rows are rounded).
        Idempotent, and NaN-preserving (missing values still route via defaults)."""
        X = np.ascontiguousarray(X, dtype=np.float64)
        if self.input_threshold_type == "float32":
            X = X.astype(np.float32).astype(np.float64)
        return X

    @property
    def is_classifier(self) -> bool:
        return self.task == "binary"

    @property
    def searchsorted_side(self) -> str:
        """``np.searchsorted`` side matching the split semantics: "right" for
        ``x < threshold`` (XGBoost), "left" for ``x <= threshold`` (the others)."""
        return "right" if self.comparison_op == "<" else "left"

    def splits_by_feature(self) -> dict[int, list[SplitNode]]:
        """Numerical split nodes per feature. Categorical splits are left out: the sweep
        needs an order only on the swept feature, so categorical features are never
        swept, and their splits are just f-independent routing for every swept feature."""
        if self._splits is None:
            d: dict[int, list[SplitNode]] = {}
            for ti, t in enumerate(self.trees):
                internal = np.where((t.feature != -1) & ~t.is_categorical)[0]
                for n in internal:
                    f = int(t.feature[n])
                    d.setdefault(f, []).append(
                        SplitNode(ti, int(n), f, float(t.threshold[n]))
                    )
            self._splits = d
        return self._splits

    @property
    def numerical_features(self) -> list[int]:
        """The swept features: every feature with a numerical split (categorical features
        are excluded, see :meth:`splits_by_feature`)."""
        return sorted(self.splits_by_feature().keys())

    @property
    def categorical_features(self) -> list[int]:
        """Features split categorically; not swept, so absent from PDP / EFPI results."""
        return sorted({int(f) for t in self.trees for f in t.feature[t.is_categorical]})

    def distinct_thresholds(self, feature: int) -> np.ndarray:
        """Sorted distinct split thresholds of ``feature`` -- the interval starts of
        the sweep, aligned with ``SplitPrediction.interval_index`` (and ``bin_ids``)."""
        return np.unique([sn.threshold for sn in self.splits_by_feature()[feature]])

    def full_model(self) -> treelite.Model:
        """The float64 treelite rebuild of the whole forest (cached). The single
        prediction backend shared by the engines and ``NaiveReference``."""
        if self._full_model is None:
            self._full_model = SubtreeBuilder(self).full_model()
        return self._full_model


# --------------------------------------------------------------------------- #
# Sub-tree / ensemble construction (treelite ModelBuilder)
# --------------------------------------------------------------------------- #
def _alloc(nodes: list) -> int:
    """Append a placeholder slot and return its index (the node key)."""
    nodes.append(None)
    return len(nodes) - 1


def _split_node(tree: Tree, orig: int, left: int, right: int) -> dict:
    """Internal-node dict copying ``orig``'s split but pointing at new child keys.
    A categorical split carries its left-going ``categories`` instead of a threshold."""
    node = {
        "leaf": False,
        "feature": int(tree.feature[orig]),
        "default_left": bool(tree.default_left[orig]),
        "left": left,
        "right": right,
    }
    if tree.is_categorical[orig]:
        node["categories"] = tree.categories(orig)
    else:
        node["threshold"] = float(tree.threshold[orig])
    return node


def _copy_subtree(nodes: list, tree: Tree, slot: int, orig: int) -> None:
    """Copy node ``orig`` and all its descendants from ``tree`` into ``nodes[slot]``."""
    # TODO possibly find a faster implementation than recursion
    if tree.is_leaf(orig):
        nodes[slot] = {"leaf": True, "value": float(tree.leaf_value[orig])}
        return
    left = _alloc(nodes)
    right = _alloc(nodes)
    nodes[slot] = _split_node(tree, orig, left, right)
    _copy_subtree(nodes, tree, left, int(tree.left[orig]))
    _copy_subtree(nodes, tree, right, int(tree.right[orig]))


class SubtreeBuilder:
    """Builds ``treelite.Model`` objects for sub-trees and per-threshold groups.

    All built models are ``kRegressor`` with the identity post-processor and
    ``base_scores=[0.0]`` so they output raw leaf-value sums that compose
    additively with the full model's raw margin.
    """

    def __init__(self, ensemble: TreeEnsemble):
        self.ens = ensemble

    # -- node-list construction --------------------------------------------- #
    def _subtree_node_list(self, tree: Tree, n_id: int) -> list[dict]:
        """Node list (key == index, root == 0) for the sub-tree of ``n_id``:
        path root->n with off-path siblings replaced by zero leaves, plus the
        full descendant subtree of ``n_id``."""
        nodes: list[Optional[dict]] = []
        path = tree.path_to_root(n_id)
        cur = _alloc(nodes)  # root, key 0
        for orig, onpath in zip(path, path[1:]):
            left = _alloc(nodes)
            right = _alloc(nodes)
            path_next_node, zero_leaf = (
                (left, right) if int(tree.left[orig]) == onpath else (right, left)
            )
            nodes[zero_leaf] = {"leaf": True, "value": 0.0}
            nodes[cur] = _split_node(tree, orig, left, right)
            cur = path_next_node
        _copy_subtree(nodes, tree, cur, n_id)
        return nodes  # type: ignore[return-value]

    # -- treelite model assembly -------------------------------------------- #
    def _build_model(
        self, node_lists: list[list[dict]], base_scores: Optional[list[float]] = None
    ) -> treelite.Model:
        from treelite.model_builder import (
            Metadata,
            ModelBuilder,
            PostProcessorFunc,
            TreeAnnotation,
        )

        num_tree = len(node_lists)
        builder = ModelBuilder(
            threshold_type=self.ens.threshold_type,
            leaf_output_type=self.ens.leaf_output_type,
            metadata=Metadata(
                num_feature=self.ens.n_features,
                task_type="kRegressor",
                average_tree_output=False,
                num_target=1,
                num_class=[1],
                leaf_vector_shape=(1, 1),
            ),
            tree_annotation=TreeAnnotation(
                num_tree=num_tree,
                target_id=[0] * num_tree,
                class_id=[0] * num_tree,
            ),
            postprocessor=PostProcessorFunc(name="identity"),
            base_scores=base_scores if base_scores is not None else [0.0],
        )
        for nodes in node_lists:
            builder.start_tree()
            for key, node in enumerate(nodes):
                builder.start_node(key)
                if node["leaf"]:
                    builder.leaf(node["value"])
                elif "categories" in node:
                    builder.categorical_test(
                        feature_id=node["feature"],
                        default_left=node["default_left"],
                        category_list=node["categories"],
                        category_list_right_child=False,  # listed categories go left
                        left_child_key=node["left"],
                        right_child_key=node["right"],
                    )
                else:
                    builder.numerical_test(
                        feature_id=node["feature"],
                        threshold=node["threshold"],
                        default_left=node["default_left"],
                        opname=self.ens.comparison_op,
                        left_child_key=node["left"],
                        right_child_key=node["right"],
                    )
                builder.end_node()
            builder.end_tree()
        return builder.commit()

    # -- public builders ----------------------------------------------------- #
    def full_model(self) -> treelite.Model:
        """The whole forest rebuilt through the same path as the sub-trees, so the
        full-model margin and the sub-tree margins share identical dtype and split
        semantics -> the additive decomposition is exact (no float32 drift). Carries
        the original base scores; sub-trees carry 0."""
        node_lists = [self._subtree_node_list(t, 0) for t in self.ens.trees]
        base = list(self.ens.base_scores) if self.ens.base_scores else [0.0]
        return self._build_model(node_lists, base_scores=base)

    def original_seed_alg(self, feature: int) -> treelite.Model:
        """Backup of the original seed construction: one treelite tree per *topmost*
        f-node sub-tree (no f-ancestor). Correct, but shatters each source tree into
        many small treelite trees (re-encoding each root->f-node path), which inflates
        the tree count GTIL predict cost scales with. Kept as the equivalence oracle
        for :meth:`seed_model`."""
        node_lists = []
        for sn in self.ens.splits_by_feature()[feature]:
            t = self.ens.trees[sn.tree_idx]
            if t.has_feature_ancestor(sn.node_id, feature):
                continue
            node_lists.append(self._subtree_node_list(t, sn.node_id))
        return self._build_model(node_lists)

    def _subtree_has_feature(
        self, tree: Tree, node: int, feature: int, memo: dict[int, bool]
    ) -> bool:
        """Whether the subtree rooted at ``node`` contains any split on ``feature``.
        Memoized per tree so the whole seed-tree build stays O(nodes)."""
        if node in memo:
            return memo[node]
        if tree.is_leaf(node):
            result = False
        elif int(tree.feature[node]) == feature:
            result = True
        else:
            result = self._subtree_has_feature(tree, int(tree.left[node]), feature, memo) or \
                self._subtree_has_feature(tree, int(tree.right[node]), feature, memo)
        memo[node] = result
        return result

    def _seed_tree_node_list(self, tree: Tree, feature: int) -> list[dict]:
        """One merged seed tree for ``tree`` (which must contain an f-split): the
        original split skeleton down to the topmost f-nodes, with every branch that
        leads to no f-split pruned to a zero leaf, and the full original subtree kept
        as-is at (and below) each topmost f-node.

        Equivalent, row for row, to summing this tree's topmost-f-node sub-trees from
        :meth:`original_seed_alg`, but encodes the shared skeleton once and keeps
        branch points as a single node -> far fewer treelite trees and nodes."""
        memo: dict[int, bool] = {}
        nodes: list[Optional[dict]] = []

        def build(slot: int, orig: int) -> None:
            if tree.is_leaf(orig) or int(tree.feature[orig]) == feature:
                # leaf, or a topmost f-node: keep this node and its whole subtree as-is
                # (everything below an f-node is f-dependent -> Class A).
                _copy_subtree(nodes, tree, slot, orig)
                return
            # skeleton node: no f-ancestor (recursion guarantees it), has an f-descendant.
            left, right = int(tree.left[orig]), int(tree.right[orig])
            left_slot, right_slot = _alloc(nodes), _alloc(nodes)
            nodes[slot] = _split_node(tree, orig, left_slot, right_slot)
            for child_slot, child in ((left_slot, left), (right_slot, right)):
                if self._subtree_has_feature(tree, child, feature, memo):
                    build(child_slot, child)
                else:  # branch with no f-split -> prune to a zero leaf
                    nodes[child_slot] = {"leaf": True, "value": 0.0}

        build(_alloc(nodes), 0)  # root == key 0
        return nodes  # type: ignore[return-value]

    def seed_nodelists(self, feature: int) -> list[list[dict]]:
        """Merged seed-tree node lists, one per source tree that splits on
        ``feature`` (see :meth:`_seed_tree_node_list`), as raw node lists so a
        caller can transform them before building."""
        tree_indices = sorted({sn.tree_idx for sn in self.ens.splits_by_feature()[feature]})
        return [
            self._seed_tree_node_list(self.ens.trees[ti], feature) for ti in tree_indices
        ]

    def seed_model(self, feature: int) -> treelite.Model:
        """Ensemble of merged seed trees, one per source tree that splits on
        ``feature`` (see :meth:`_seed_tree_node_list`). Each source tree's
        f-contribution is counted exactly once -> no double counting in the seed.
        Semantically equal to :meth:`original_seed_alg` but with far fewer treelite
        trees, which is what GTIL predict cost scales with."""
        return self._build_model(self.seed_nodelists(feature))

    def threshold_group_nodelists(self, feature: int) -> list[tuple[float, list[list[dict]]]]:
        """One ``(threshold, [node_list, ...])`` per *distinct* threshold, sorted
        ascending, bundling every sub-tree splitting on ``feature`` at that threshold,
        as raw node lists so a caller can transform them before building."""
        groups: dict[float, list[list[dict]]] = {}
        for sn in self.ens.splits_by_feature()[feature]:
            t = self.ens.trees[sn.tree_idx]
            # This if should never happen, leave it for documentation.
            if t.has_same_threshold_feature_ancestor(sn.node_id, feature, sn.threshold):
                continue
            groups.setdefault(sn.threshold, []).append(
                self._subtree_node_list(t, sn.node_id)
            )
        return [(th, groups[th]) for th in sorted(groups)]

    def threshold_groups(self, feature: int) -> list[tuple[float, treelite.Model]]:
        """One ``(threshold, ensemble)`` per *distinct* threshold, sorted
        ascending. Each ensemble bundles every sub-tree splitting on ``feature``
        at that threshold, so duplicate thresholds collapse to a single predict."""
        return [
            (th, self._build_model(nls)) for th, nls in self.threshold_group_nodelists(feature)
        ]


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
def gtil_predict(model: treelite.Model, X: np.ndarray) -> np.ndarray:
    """Raw margin per row (pre-link). ``pred_margin=True`` is essential: it
    bypasses sigmoid/softmax so the leaf sums remain additive.

    ``nthread=1`` pins GTIL to a single thread. Its default is ``nthread=-1``
    (all cores), which would make the ``"fast"`` (v1) engine implicitly
    multi-threaded while the ``"path_sweep"`` (v2) numba engine stays
    single-threaded -- an apples-to-oranges timing comparison whose result
    swings with the machine's core count. Keeping v1 single-threaded matches v2
    (and single-threaded scikit-learn), so benchmarks are like-for-like and
    machine-independent."""
    pred = treelite.gtil.predict(model, X, pred_margin=True, nthread=1)
    return np.asarray(pred).reshape(X.shape[0], -1)[:, 0]


#: Row count above which the per-feature sweep shows a tqdm progress bar (when a
#: ``progress_desc`` is given and tqdm is installed). Big-data runs only.
PROGRESS_ROW_THRESHOLD = 100_000


def _maybe_progress(features: list, n_rows: int, desc: Optional[str]):
    """Wrap the per-feature loop in a tqdm bar for large data (``n_rows`` over
    :data:`PROGRESS_ROW_THRESHOLD`) when ``desc`` is set and tqdm is available;
    otherwise return ``features`` unchanged. Keeps tqdm an optional dependency."""
    if desc is None or n_rows <= PROGRESS_ROW_THRESHOLD:
        return features
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return features
    return tqdm(features, desc=desc, unit="feat")


# --------------------------------------------------------------------------- #
# The split-value prediction sweep
# --------------------------------------------------------------------------- #
@dataclass
class SplitPrediction:
    feature: int
    interval_index: int         # 0 == (-inf, th_1); k == [th_k, th_{k+1}); s+1 == NaN
    threshold: Optional[float]  # None for leftmost, nan for the NaN bin, else the split
    predictions: np.ndarray     # raw margin per row when feature := this interval
    is_nan: bool = False        # True for the NaN bin (feature set to NaN, routes via default)


class SplitValuePredictor:
    """Yields, per feature and per constant interval, the full-model raw margin
    when that feature is set across the whole dataset to that interval's value.

    Correctness recap (see fast_fpi notes):
      * seed = ``original - seed_model@X + seed_model@(below min threshold)`` gives
        the prediction in the leftmost interval; ``seed_model`` uses topmost-only
        sub-trees so it counts each f-tree once.
      * each subsequent interval telescopes: ``running += group@th - group@prev``
        where the group bundles all sub-trees sharing threshold ``th``. Because a
        sub-tree contains its full descendant subtree and thresholds are processed
        in global sorted order, nested f-splits are handled correctly.

    Per-feature stacking of this stream into a dense matrix lives on
    :meth:`treesweeper.algorithms.efpi_algorithm.EFPIAlgorithm.matrix_per_feature`.
    """

    def __init__(self, ensemble: TreeEnsemble):
        self.ens = ensemble
        self.full = ensemble.full_model()
        self.builder = SubtreeBuilder(ensemble)

    def _go_right_th(self, th: float) -> float:
        """Smallest value the split at ``th`` routes *right* (into the next interval).
        ``<``: ``th`` itself already goes right. ``<=``: the value just above ``th``."""
        if self.ens.comparison_op == "<=":
            return float(np.nextafter(np.float64(th), np.inf))
        return float(th)

    def iter_split_predictions(
        self,
        X: np.ndarray,
        features: Optional[set] = None,
        progress_desc: Optional[str] = None,
    ) -> Iterator[SplitPrediction]:
        X = self.ens.prepare_input(X)
        if not self.ens.supports_nan and np.isnan(X).any():
            raise ValueError(
                "X contains NaN but this model type (RandomForest / ExtraTrees) "
                "rejects NaN inputs."
            )
        original_pred = gtil_predict(self.full, X)
        data = X.copy()  # shared probe buffer; only column f is mutated, restored per feature
        selected_features = [
            f for f in self.ens.numerical_features if features is None or f in features
        ]
        for f in _maybe_progress(selected_features, X.shape[0], progress_desc):
            threshold_groups = self.builder.threshold_groups(f)
            seed_model = self.builder.seed_model(f)
            seed_pred_at_X = gtil_predict(seed_model, X)
            min_th = threshold_groups[0][0]
            f_lowest = float(np.nextafter(np.float64(min_th), -np.inf))  # routes all f-splits left

            data[:, f] = f_lowest
            seed_at_lowest_f_value = gtil_predict(seed_model, data)
            running = original_pred - seed_pred_at_X + seed_at_lowest_f_value
            yield SplitPrediction(f, 0, None, running.copy())

            previous_th = f_lowest
            for k, (th, gm) in enumerate(threshold_groups, start=1):
                data[:, f] = previous_th
                old = gtil_predict(gm, data)
                current_th = self._go_right_th(th)  # value in the interval that starts at th
                data[:, f] = current_th
                new = gtil_predict(gm, data)
                running = running - old + new
                yield SplitPrediction(f, k, th, running.copy())
                previous_th = current_th

            if self.ens.supports_nan:
                # NaN bin: feature set to NaN routes via default directions. Computed
                # like the seed (topmost sub-trees count each f-tree once); reaching a
                # topmost f-node is f-independent, so the decomposition holds for NaN too.
                data[:, f] = np.nan
                seed_at_nan_value = gtil_predict(seed_model, data)
                nan_pred = original_pred - seed_pred_at_X + seed_at_nan_value
                yield SplitPrediction(f, len(threshold_groups) + 1, float("nan"), nan_pred.copy(), is_nan=True)
            data[:, f] = X[:, f]  # restore before moving to the next feature
