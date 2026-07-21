"""treesweeper.core -- shared internals used by every algorithm.

Nothing here depends on numba, so importing :mod:`treesweeper` (and the default
GTIL-based engine) never requires the optional compiled-engine extra.

  * :mod:`treesweeper.core.model_operations` -- ``Tree`` / ``TreeEnsemble`` structural
    view, ``SubtreeBuilder``, GTIL prediction, and the ``SplitValuePredictor`` sweep.
  * :mod:`treesweeper.core.result_types` -- ``PDPResult`` plus the margin->prediction
    link and the binning helpers shared by the consumers.
  * :mod:`treesweeper.core.efpi` / :mod:`treesweeper.core.pdp` -- the engine-agnostic EFPI
    and PDP consumers that turn any algorithm's split-prediction stream into results.
"""
