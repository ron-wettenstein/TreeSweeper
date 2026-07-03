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

    Leaves are marked by ``feature == -1``.
    """

    feature: np.ndarray       # int64, split feature per node, -1 at leaves
    threshold: np.ndarray     # float64, split threshold (unused at leaves)
    left: np.ndarray          # int64 child id, -1 at leaves
    right: np.ndarray         # int64 child id, -1 at leaves
    default_left: np.ndarray  # bool, NaN routing (reserved; unused in v1)
    leaf_value: np.ndarray    # float64, leaf output (0 at internal nodes)
    parent: np.ndarray        # int64, parent id, -1 at root

    def is_leaf(self, n: int) -> bool:
        return self.feature[n] == -1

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
        supports_nan: bool = True,
        input_threshold_type: str = "float64",
    ):
        self.trees = trees
        self.n_features = n_features
        self.base_scores = base_scores
        self.threshold_type = threshold_type
        self.leaf_output_type = leaf_output_type
        self.comparison_op = comparison_op  # "<" or "<="
        self.task = task  # "regression" | "binary" (binary => sigmoid link)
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
        if self._splits is None:
            d: dict[int, list[SplitNode]] = {}
            for ti, t in enumerate(self.trees):
                internal = np.where(t.feature != -1)[0]
                for n in internal:
                    f = int(t.feature[n])
                    d.setdefault(f, []).append(
                        SplitNode(ti, int(n), f, float(t.threshold[n]))
                    )
            self._splits = d
        return self._splits

    def features_with_splits(self) -> list[int]:
        return sorted(self.splits_by_feature().keys())

    def distinct_thresholds(self, feature: int) -> np.ndarray:
        """Sorted distinct split thresholds of ``feature`` -- the interval starts of
        the sweep, aligned with ``SplitPrediction.interval_index`` (and ``bin_ids``)."""
        return np.unique([sn.threshold for sn in self.splits_by_feature()[feature]])

    def full_model(self) -> treelite.Model:
        """The float64 treelite rebuild of the whole forest (cached). The single
        prediction backend shared by ``FastFPI`` and ``NaiveReference``."""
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
    """Internal-node dict copying ``orig``'s split but pointing at new child keys."""
    return {
        "leaf": False,
        "feature": int(tree.feature[orig]),
        "threshold": float(tree.threshold[orig]),
        "default_left": bool(tree.default_left[orig]),
        "left": left,
        "right": right,
    }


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

    def seed_model(self, feature: int) -> treelite.Model:
        """Ensemble of the *topmost* f-node sub-trees (no f-ancestor). Their
        reach is pairwise disjoint, so each tree's f-contribution is counted
        exactly once -> no double counting in the seed."""
        node_lists = []
        for sn in self.ens.splits_by_feature()[feature]:
            t = self.ens.trees[sn.tree_idx]
            if t.has_feature_ancestor(sn.node_id, feature):
                continue
            node_lists.append(self._subtree_node_list(t, sn.node_id))
        return self._build_model(node_lists)

    def threshold_groups(self, feature: int) -> list[tuple[float, treelite.Model]]:
        """One ``(threshold, ensemble)`` per *distinct* threshold, sorted
        ascending. Each ensemble bundles every sub-tree splitting on ``feature``
        at that threshold, so duplicate thresholds collapse to a single predict."""
        groups: dict[float, list[list[dict]]] = {}
        for sn in self.ens.splits_by_feature()[feature]:
            t = self.ens.trees[sn.tree_idx]
            # This if should never happen, leave it for documentation.
            if t.has_same_threshold_feature_ancestor(sn.node_id, feature, sn.threshold):
                continue
            groups.setdefault(sn.threshold, []).append(
                self._subtree_node_list(t, sn.node_id)
            )
        return [(th, self._build_model(groups[th])) for th in sorted(groups)]


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
def gtil_predict(model: treelite.Model, X: np.ndarray) -> np.ndarray:
    """Raw margin per row (pre-link). ``pred_margin=True`` is essential: it
    bypasses sigmoid/softmax so the leaf sums remain additive."""
    pred = treelite.gtil.predict(model, X, pred_margin=True)
    return np.asarray(pred).reshape(X.shape[0], -1)[:, 0]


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

    def iter_split_predictions(self, X: np.ndarray) -> Iterator[SplitPrediction]:
        X = self.ens.prepare_input(X)
        if not self.ens.supports_nan and np.isnan(X).any():
            raise ValueError(
                "X contains NaN but this model type (RandomForest / ExtraTrees) "
                "rejects NaN inputs."
            )
        original_pred = gtil_predict(self.full, X)
        data = X.copy()  # shared probe buffer; only column f is mutated, restored per feature
        for f in self.ens.features_with_splits():
            threshold_groups = self.builder.threshold_groups(f)
            seed_model = self.builder.seed_model(f)
            seed_pred_at_X = gtil_predict(seed_model, X)
            min_th = threshold_groups[0][0]
            f_lowest = float(np.nextafter(np.float64(min_th), -np.inf))  # routes all f-splits left

            data[:, f] = f_lowest
            running = original_pred - seed_pred_at_X + gtil_predict(seed_model, data)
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
                nan_pred = original_pred - seed_pred_at_X + gtil_predict(seed_model, data)
                yield SplitPrediction(f, len(threshold_groups) + 1, float("nan"), nan_pred.copy(), is_nan=True)
            data[:, f] = X[:, f]  # restore before moving to the next feature

    def matrix_per_feature(
        self, X: np.ndarray
    ) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        """Yields ``(feature, thresholds[s], predictions[n, s+2])``. Columns 0..s are
        the finite intervals (``interval_index``); column s+1 is the NaN bin (always
        last), present only when the model supports NaN. Aligns 1:1 with
        :func:`bin_ids`."""
        current_feature: Optional[int] = None
        interval_preds: list[np.ndarray] = []
        thresholds: list[float] = []
        for split_pred in self.iter_split_predictions(X):
            if current_feature is not None and split_pred.feature != current_feature:
                yield current_feature, np.array(thresholds, dtype=np.float64), np.column_stack(
                    interval_preds
                )
                interval_preds, thresholds = [], []
            current_feature = split_pred.feature
            interval_preds.append(split_pred.predictions)  # the NaN bin is the last yield
            if split_pred.threshold is not None and not split_pred.is_nan:
                thresholds.append(split_pred.threshold)
        if current_feature is not None:
            yield current_feature, np.array(thresholds, dtype=np.float64), np.column_stack(
                interval_preds
            )
