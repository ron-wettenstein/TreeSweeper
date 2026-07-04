"""fastefpi.future_work -- experimental / not-yet-integrated approaches.

Self-contained explorations that mirror the validated ``fastefpi`` engines but are
kept out of the main package's public surface until they earn their place:

  * :mod:`fastefpi.future_work.interval_dfs` -- a treelite-free, vectorized
    interval-DFS reimplementation of the split-prediction sweep (``TraversalFPI``).
  * :mod:`fastefpi.future_work.single_ensemble` -- the single compiled multi-target
    ensemble backend (``SingleEnsemblePredictor``): one tl2cgen-compiled model whose
    per-feature/per-interval quantities each occupy their own output target.
  * :mod:`fastefpi.future_work.benchmark_single_ensemble` -- benchmark of that backend
    against the GTIL sweep.

Nothing in the rest of ``fastefpi`` imports from here.
"""
