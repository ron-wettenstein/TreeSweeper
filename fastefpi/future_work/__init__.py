"""fastefpi.future_work -- experimental / not-yet-integrated approaches.

Self-contained explorations that mirror the validated ``fastefpi`` engines but are
kept out of the main package's public surface until they earn their place:

  * :mod:`fastefpi.future_work.path_sweep` -- the per-row pending-flip threshold
    sweep, a compiled numba kernel (``PathSweepFPI``); shares its
    preprocessing and fused consumers via :mod:`fastefpi.future_work.numba_forest`.
  * :mod:`fastefpi.future_work.single_ensemble` -- the single compiled multi-target
    ensemble backend (``SingleEnsemblePredictor``): one tl2cgen-compiled model whose
    per-feature/per-interval quantities each occupy their own output target.
  * :mod:`fastefpi.future_work.benchmark_single_ensemble` /
    :mod:`fastefpi.future_work.benchmark_engines` -- benchmarks of those backends
    against the GTIL sweep.

Nothing in the rest of ``fastefpi`` imports from here. The numba modules need
the ``future-work`` extra (``pip install -e .[future-work]``).
"""
