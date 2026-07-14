"""fastefpi.core -- shared internals used by every algorithm.

Nothing here depends on numba or tl2cgen, so importing :mod:`fastefpi` (and the
default GTIL-based engine) never requires the optional compiled-engine extras.

  * :mod:`fastefpi.core.model_operations` -- ``Tree`` / ``TreeEnsemble`` structural
    view, ``SubtreeBuilder``, GTIL prediction, and the ``SplitValuePredictor`` sweep.
  * :mod:`fastefpi.core.result_types` -- ``PDPResult`` plus the margin->prediction
    link and the binning helpers shared by the consumers.
  * :mod:`fastefpi.core.efpi` / :mod:`fastefpi.core.pdp` -- the engine-agnostic EFPI
    and PDP consumers that turn any algorithm's split-prediction stream into results.
"""
