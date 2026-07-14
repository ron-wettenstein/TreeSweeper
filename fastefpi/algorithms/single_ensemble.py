"""Single-ensemble backend for the split-prediction sweep.

An alternative to :meth:`fastefpi.core.model_operations.SplitValuePredictor.iter_split_predictions`
that produces the identical ``SplitPrediction`` stream, but folds every per-feature /
per-threshold ``gtil_predict`` into ONE compiled multi-target ensemble.

Idea
----
The current sweep mutates ``data[:, f]`` and predicts repeatedly. Here the feature
values are instead baked into the trees *structurally*, so the rows run unchanged and a
single predict yields everything:

  * **assign** ``feature := a`` -- drop every f-splitting node, reconnecting its parent
    to the child ``a`` routes to (NaN follows the learned ``default_left``). Predicting
    the assigned subtree on the raw rows equals ``data[:, f] = a; predict(original)``.
  * **negate** -- multiply every leaf by -1, so a target bundling ``assign(cur)`` with
    ``negate(assign(prev))`` sums to the interval delta ``new - old``.

Every quantity the reconstruction needs (the full-model margin, and per feature the seed
at X / below-min / NaN and the per-threshold deltas) is assigned its own output *target*
of one multi-target ``kRegressor``. The whole ensemble is compiled once to native C
(tl2cgen + gcc); one batched predict then feeds the same telescoping reconstruction as
the GTIL sweep. The build+compile cost is fixed, so this pays off only for large ``n``
(and/or when the compiled predictor is reused across many sweeps).

Output contract matches ``SplitValuePredictor.iter_split_predictions`` exactly (same
feature order, intervals, thresholds, and NaN bin), and is bit-for-bit equal on the
shared float64 backend.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np
import treelite

from fastefpi.core.model_operations import (
    SplitPrediction,
    SubtreeBuilder,
    TreeEnsemble,
    _alloc,
    _maybe_progress,
    gtil_predict,
)
from fastefpi.algorithms.base import EFPIAlgorithm


# --------------------------------------------------------------------------- #
# Node-list transforms (assign / negate)
# --------------------------------------------------------------------------- #
def _routes_left(threshold: float, default_left: bool, value: float, comparison_op: str) -> bool:
    """Whether ``value`` routes to the left child of a split at ``threshold``.
    NaN follows ``default_left``; otherwise mirror the ensemble's ``<`` / ``<=``."""
    if np.isnan(value):
        return default_left
    return value < threshold if comparison_op == "<" else value <= threshold


def _assign_feature_nodelist(
    nodes: list[dict], feature: int, value: float, comparison_op: str
) -> list[dict]:
    """New node list with every ``feature`` split bypassed for ``feature := value``.
    Predicting the result equals setting the column to ``value`` then predicting the
    original subtree (``value`` may be NaN -> route via ``default_left``)."""
    out: list[Optional[dict]] = []

    def rebuild(idx: int) -> int:
        node = nodes[idx]
        if node["leaf"]:
            slot = _alloc(out)
            out[slot] = {"leaf": True, "value": node["value"]}
            return slot
        if node["feature"] == feature:
            go_left = _routes_left(node["threshold"], node["default_left"], value, comparison_op)
            return rebuild(node["left"] if go_left else node["right"])  # drop this node
        slot = _alloc(out)
        left = rebuild(node["left"])
        right = rebuild(node["right"])
        out[slot] = {
            "leaf": False,
            "feature": node["feature"],
            "threshold": node["threshold"],
            "default_left": node["default_left"],
            "left": left,
            "right": right,
        }
        return slot

    rebuild(0)
    return out  # type: ignore[return-value]


def _negate_nodelist(nodes: list[dict]) -> list[dict]:
    """Copy ``nodes`` with every leaf value negated (internal nodes unchanged)."""
    return [
        {"leaf": True, "value": -n["value"]} if n["leaf"] else dict(n)
        for n in nodes
    ]


def build_multitarget_model(
    ens: TreeEnsemble,
    node_lists: list[list[dict]],
    target_ids: list[int],
    num_target: int,
    base_scores: list[float],
) -> treelite.Model:
    """Assemble one multi-target ``kRegressor``: tree ``i`` contributes to output
    ``target_ids[i]`` (trees sharing a target are summed). ``base_scores`` is a
    per-target vector. Powers the single-ensemble sweep, where each feature's seed /
    interval-delta quantities live on their own target."""
    from treelite.model_builder import (
        Metadata,
        ModelBuilder,
        PostProcessorFunc,
        TreeAnnotation,
    )

    num_tree = len(node_lists)
    builder = ModelBuilder(
        threshold_type=ens.threshold_type,
        leaf_output_type=ens.leaf_output_type,
        metadata=Metadata(
            num_feature=ens.n_features,
            task_type="kRegressor",
            average_tree_output=False,
            num_target=num_target,
            num_class=[1] * num_target,
            leaf_vector_shape=(1, 1),
        ),
        tree_annotation=TreeAnnotation(
            num_tree=num_tree,
            target_id=list(target_ids),
            class_id=[0] * num_tree,
        ),
        postprocessor=PostProcessorFunc(name="identity"),
        base_scores=list(base_scores),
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
                    opname=ens.comparison_op,
                    left_child_key=node["left"],
                    right_child_key=node["right"],
                )
            builder.end_node()
        builder.end_tree()
    return builder.commit()


# --------------------------------------------------------------------------- #
# Target layout + predictor
# --------------------------------------------------------------------------- #
@dataclass
class SingleEnsembleTargets:
    """Column layout of the single multi-target ensemble. Every quantity the sweep
    needs is one output target; reconstruction reads the columns by these ids."""

    num_target: int
    features: list[int]
    orig: int                        # full-model raw leaf sum (target 0; base score added at reconstruction)
    base_score: float                # added to ``orig`` in reconstruction (NOT baked into the model)
    seed_at_X: dict[int, int]        # feature -> target of seed model on X (unassigned)
    seed_at_lowest: dict[int, int]   # feature -> target of seed with f := below-min
    seed_at_nan: dict[int, int]      # feature -> target of seed with f := NaN ({} if unsupported)
    delta: dict[int, list[int]]      # feature -> per-threshold delta targets (ascending)
    thresholds: dict[int, np.ndarray]  # feature -> distinct thresholds (aligns with delta)


class SingleEnsemblePredictor:
    """Computes the split-prediction stream from one compiled multi-target ensemble.

    Drop-in for :meth:`SplitValuePredictor.iter_split_predictions`:
    :meth:`iter_split_predictions` yields the identical ``SplitPrediction`` stream.
    The build (:meth:`build_model`) and C compile (:meth:`compile`) are cached, so the
    fixed cost is paid once; only :meth:`iter_split_predictions` runs per sweep.
    """

    def __init__(self, ensemble: TreeEnsemble):
        self.ens = ensemble
        self.builder = SubtreeBuilder(ensemble)
        self._built: Optional[tuple[treelite.Model, SingleEnsembleTargets]] = None
        self._compiled: Optional[tuple] = None  # (tl2cgen.Predictor, SingleEnsembleTargets)

    def _go_right_th(self, th: float) -> float:
        """Smallest value the split at ``th`` routes *right* (into the next interval).
        ``<``: ``th`` itself already goes right. ``<=``: the value just above ``th``."""
        if self.ens.comparison_op == "<=":
            return float(np.nextafter(np.float64(th), np.inf))
        return float(th)

    def build_model(self) -> tuple[treelite.Model, SingleEnsembleTargets]:
        """Build (once, cached) the multi-target ensemble that folds every
        ``gtil_predict`` of the GTIL sweep into one predict. Each per-feature /
        per-interval quantity gets its own output target; trees are pre-transformed
        (assign / negate) so a plain predict on the unmodified rows yields them:
          * ``orig``           : the full model (target 0; base score added later).
          * ``seed_at_X``      : the seed model unchanged.
          * ``seed_at_lowest`` : the seed with f assigned below its min threshold.
          * ``seed_at_nan``    : the seed with f assigned NaN (routes via defaults).
          * ``delta[f][k]``    : per threshold, ``assign(cur) - assign(prev)`` summed
                                 over the group (the ``new - old`` telescope term)."""
        if self._built is not None:
            return self._built

        ens, builder, op = self.ens, self.builder, self.ens.comparison_op
        features = ens.features_with_splits()
        node_lists: list[list[dict]] = []
        target_ids: list[int] = []

        ORIG = 0
        for t in ens.trees:  # full model -> target 0 (base score added at reconstruction)
            node_lists.append(builder._subtree_node_list(t, 0))
            target_ids.append(ORIG)
        # NOTE: base score is NOT baked into the model. tl2cgen's bundled treelite
        # applies base_scores[0] to *every* target (ignoring the per-target vector),
        # which would corrupt all non-orig targets. We build with zero base scores and
        # add the base score to the orig column in _reconstruct_feature_matrix instead.
        base_score = float(sum(ens.base_scores)) if ens.base_scores else 0.0

        next_target = 1
        seed_at_X: dict[int, int] = {}
        seed_at_lowest: dict[int, int] = {}
        seed_at_nan: dict[int, int] = {}
        delta: dict[int, list[int]] = {}
        thresholds: dict[int, np.ndarray] = {}

        def new_target() -> int:
            nonlocal next_target
            t = next_target
            next_target += 1
            return t

        for f in features:
            seed_nls = builder.seed_nodelists(f)
            threshold_group_nls = builder.threshold_group_nodelists(f)
            thresholds[f] = ens.distinct_thresholds(f)
            min_th = threshold_group_nls[0][0]
            f_lowest = float(np.nextafter(np.float64(min_th), -np.inf))

            seed_at_X[f] = new_target()
            for nl in seed_nls:
                node_lists.append(nl)
                target_ids.append(seed_at_X[f])

            seed_at_lowest[f] = new_target()
            for nl in seed_nls:
                node_lists.append(_assign_feature_nodelist(nl, f, f_lowest, op))
                target_ids.append(seed_at_lowest[f])

            if ens.supports_nan:
                seed_at_nan[f] = new_target()
                for nl in seed_nls:
                    node_lists.append(_assign_feature_nodelist(nl, f, float("nan"), op))
                    target_ids.append(seed_at_nan[f])

            delta[f] = []
            previous_th = f_lowest
            for th, group_nls in threshold_group_nls:
                current_th = self._go_right_th(th)
                target = new_target()
                delta[f].append(target)
                for nl in group_nls:
                    node_lists.append(_assign_feature_nodelist(nl, f, current_th, op))
                    target_ids.append(target)
                    node_lists.append(
                        _negate_nodelist(_assign_feature_nodelist(nl, f, previous_th, op))
                    )
                    target_ids.append(target)
                previous_th = current_th

        num_target = next_target
        model = build_multitarget_model(
            ens, node_lists, target_ids, num_target, base_scores=[0.0] * num_target
        )
        targets = SingleEnsembleTargets(
            num_target, features, ORIG, base_score, seed_at_X, seed_at_lowest,
            seed_at_nan, delta, thresholds
        )
        self._built = (model, targets)
        return self._built

    def compile(self) -> tuple:
        """Compile the single ensemble to native C (tl2cgen + gcc), cached. Returns
        ``(tl2cgen.Predictor, SingleEnsembleTargets)``."""
        if self._compiled is not None:
            return self._compiled
        import os
        import tempfile

        import tl2cgen

        model, targets = self.build_model()
        tmpdir = tempfile.mkdtemp(prefix="fastefpi_single_ensemble_")
        libpath = os.path.join(tmpdir, "single_ensemble.so")
        params = {"parallel_comp": min(os.cpu_count() or 1, 16)}
        tl2cgen.export_lib(model, toolchain="gcc", libpath=libpath, params=params, verbose=False)
        predictor = tl2cgen.Predictor(libpath)
        self._compiled = (predictor, targets)
        return self._compiled

    def _reconstruct_feature_matrix(
        self, P: np.ndarray, targets: SingleEnsembleTargets, feature: int
    ) -> np.ndarray:
        """Rebuild one feature's ``(n_rows, s+1[+1])`` interval matrix from the
        predicted target columns ``P``: interval 0 is the seed decomposition, later
        intervals cumulative-sum the per-threshold deltas, NaN bin appended last."""
        base = (P[:, targets.orig] + targets.base_score) - P[:, targets.seed_at_X[feature]]
        n_rows = P.shape[0]
        delta_ids = targets.delta[feature]
        finite = np.empty((n_rows, len(delta_ids) + 1), dtype=np.float64)
        finite[:, 0] = base + P[:, targets.seed_at_lowest[feature]]
        if delta_ids:
            finite[:, 1:] = finite[:, 0][:, None] + np.cumsum(P[:, delta_ids], axis=1)
        if self.ens.supports_nan:
            nan_col = (base + P[:, targets.seed_at_nan[feature]])[:, None]
            return np.column_stack([finite, nan_col])
        return finite

    def iter_split_predictions(
        self,
        X: np.ndarray,
        features: Optional[set] = None,
        progress_desc: Optional[str] = None,
    ) -> Iterator[SplitPrediction]:
        """Same stream as ``SplitValuePredictor.iter_split_predictions``, computed from
        the single compiled multi-target ensemble (see :meth:`build_model`).

        The rows run unchanged through every tree; feature values are baked into the
        trees structurally (assign / negate), so one predict yields all targets. The
        ``(n, num_target)`` prediction is held once and reconstructed per feature (each
        feature streams an ``(n, s+2)`` matrix). A ``features`` subset skips the
        reconstruction of unselected features (the single predict computes all targets
        regardless). Intended for large ``n`` (the build/compile cost is fixed, so it
        only pays off past ~1e4 rows)."""
        X = self.ens.prepare_input(X)
        if not self.ens.supports_nan and np.isnan(X).any():
            raise ValueError(
                "X contains NaN but this model type (RandomForest / ExtraTrees) "
                "rejects NaN inputs."
            )
        import tl2cgen

        predictor, targets = self.compile()
        out = predictor.predict(tl2cgen.DMatrix(np.ascontiguousarray(X)))
        P = np.asarray(out).reshape(X.shape[0], targets.num_target)

        selected_features = [
            f for f in targets.features if features is None or f in features
        ]
        for f in _maybe_progress(selected_features, X.shape[0], progress_desc):
            M = self._reconstruct_feature_matrix(P, targets, f)
            feature_thresholds = targets.thresholds[f]
            s = feature_thresholds.shape[0]
            yield SplitPrediction(f, 0, None, M[:, 0].copy())
            for k in range(1, s + 1):
                yield SplitPrediction(f, k, float(feature_thresholds[k - 1]), M[:, k].copy())
            if self.ens.supports_nan:
                yield SplitPrediction(f, s + 1, float("nan"), M[:, s + 1].copy(), is_nan=True)


# --------------------------------------------------------------------------- #
# Algorithm wrapper
# --------------------------------------------------------------------------- #
class SingleEnsembleAlgorithm(EFPIAlgorithm):
    """Single compiled multi-target ensemble engine (``approach="single_ensemble"``).

    Wraps :class:`SingleEnsemblePredictor`, which emits the same split-prediction stream
    as the GTIL sweep from ONE tl2cgen-compiled model. Everything else (PDP, exact and
    sampled EFPI) comes from the shared consumers on the base class. The build + C compile
    are cached on first use, so this pays off only for large ``n`` (or repeated sweeps)."""

    def __init__(self, model):
        self._load(model)
        self._predictor = SingleEnsemblePredictor(self.ensemble)

    def predict_margin(self, X: np.ndarray) -> np.ndarray:
        X = self.ensemble.prepare_input(X)
        return gtil_predict(self.ensemble.full_model(), X)

    def iter_split_predictions(
        self,
        X: np.ndarray,
        features: Optional[set] = None,
        progress_desc: Optional[str] = None,
    ) -> Iterator[SplitPrediction]:
        return self._predictor.iter_split_predictions(
            X, features=features, progress_desc=progress_desc
        )
