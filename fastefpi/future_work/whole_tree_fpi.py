"""Whole-tree variant of the FastFPI sweep -- treelite, but no sub-trees.

The validated :class:`fastefpi.tree_operations.SplitValuePredictor` isolates each
f-node's contribution with a *sub-tree* (root->node skeleton + full descendant
subtree). That keeps every per-threshold GTIL predict small, but pays for it in
construction: the topmost-only seed (to avoid double counting nested same-feature
splits) and one pruned sub-tree per f-node.

This engine keeps the identical telescoping sweep but swaps the model builder for
*whole trees*:

  * **Seed** = the ensemble of every whole tree that splits on ``f``. This is just
    the exact decomposition ``F(v) = original - seed@X + seed@(f:=v)``: a tree not
    splitting on ``f`` is constant in ``v`` and cancels; each f-tree is counted
    once, by construction -- so no topmost-only pruning and no double-count guard
    is needed.
  * **Threshold step** ``th`` = the ensemble of every whole tree that owns an
    f-node at ``th``. Between two adjacent distinct-threshold probes only nodes
    whose threshold equals ``th`` flip their routing, so the whole tree's margin
    delta equals the sub-tree delta the validated engine computes -- exactly, row
    for row, including under nested f-splits (the tree function handles routing
    itself; there is nothing to sum).

Trade-off vs the sub-tree engine: far simpler construction (no skeletons, no
``_seed_tree_node_list`` / ``has_same_threshold_feature_ancestor`` bookkeeping),
but every per-threshold GTIL predict now runs a full-depth tree instead of a
pruned sub-tree, and a tree with several distinct f-thresholds is re-predicted at
each of them. :class:`WholeTreeFastFPI` is a drop-in ``FastFPI`` (same ``pdp`` /
``permutation_importance`` / ``predict``); only the per-feature model builder
differs, so results match the sub-tree engine to float64 noise.
"""
from __future__ import annotations

import treelite

from fastefpi.pdp_and_fpi import FastFPI
from fastefpi.tree_operations import (
    SplitValuePredictor,
    SubtreeBuilder,
    TreeEnsemble,
)


class WholeTreeBuilder(SubtreeBuilder):
    """``SubtreeBuilder`` that emits *whole* source trees instead of sub-trees.

    Reuses ``_subtree_node_list(tree, 0)`` -- which, at the root, copies the entire
    tree -- and the shared ``_build_model`` / metadata, so the built ensembles carry
    identical dtype and split semantics (``base_scores=[0.0]``, identity link) and
    compose additively with the full-model margin exactly like the sub-tree models.
    """

    def _whole_tree_node_lists(self, tree_indices: list[int]) -> list[list[dict]]:
        return [self._subtree_node_list(self.ens.trees[ti], 0) for ti in tree_indices]

    def seed_model(self, feature: int) -> treelite.Model:
        """Ensemble of every whole tree that splits on ``feature``. Each such tree
        appears once, so ``original - seed@X + seed@(f:=v)`` counts each tree's
        f-contribution exactly once with no topmost-only pruning."""
        tree_indices = sorted({sn.tree_idx for sn in self.ens.splits_by_feature()[feature]})
        return self._build_model(self._whole_tree_node_lists(tree_indices))

    def threshold_groups(self, feature: int) -> list[tuple[float, treelite.Model]]:
        """One ``(threshold, ensemble)`` per *distinct* threshold, sorted ascending;
        the ensemble is every whole tree that owns an f-node at that threshold (each
        tree once, even if it splits on ``feature`` at ``threshold`` more than once)."""
        trees_at_threshold: dict[float, set[int]] = {}
        for split_node in self.ens.splits_by_feature()[feature]:
            trees_at_threshold.setdefault(split_node.threshold, set()).add(split_node.tree_idx)
        return [
            (threshold, self._build_model(self._whole_tree_node_lists(sorted(tree_indices))))
            for threshold, tree_indices in sorted(trees_at_threshold.items())
        ]


class WholeTreeSplitValuePredictor(SplitValuePredictor):
    """``SplitValuePredictor`` driven by :class:`WholeTreeBuilder`. The sweep
    (``iter_split_predictions`` / ``matrix_per_feature``) is inherited unchanged --
    only the per-feature seed and per-threshold models differ."""

    def __init__(self, ensemble: TreeEnsemble):
        self.ens = ensemble
        self.full = ensemble.full_model()
        self.builder = WholeTreeBuilder(ensemble)


class WholeTreeFastFPI(FastFPI):
    """Drop-in ``FastFPI`` running the whole-tree builder instead of sub-trees."""

    def __init__(self, model):
        super().__init__(model)
        self._svp = WholeTreeSplitValuePredictor(self.ensemble)
