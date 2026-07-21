"""treesweeper.algorithms -- the interchangeable EFPI/PDP engines.

Every engine subclasses :class:`treesweeper.algorithms.base.EFPIAlgorithm` and provides a
split-prediction stream; the shared consumers in :mod:`treesweeper.core` turn that stream
into PDP and expected permutation importance. Engines override the hot paths where they
have a faster specialization (PathSweep's fused numba kernels), falling back to the
shared consumers otherwise.

  * ``fast``            -> :class:`treesweeper.algorithms.fast_efpi.FastEFPIAlgorithm`
                          (treelite GTIL sweep; no optional deps).
  * ``path_sweep``      -> :class:`treesweeper.algorithms.path_sweep.PathSweepAlgorithm`
                          (compiled per-row sweep; needs the ``path-sweep`` extra: numba).

IMPORTANT: this package intentionally does NOT eagerly import ``path_sweep`` -- it pulls
in numba at module load. Import that submodule lazily (as :mod:`treesweeper.api` does) so
the base install works without the optional extra.
"""

from treesweeper.algorithms.base import EFPIAlgorithm
from treesweeper.algorithms.fast_efpi import FastEFPIAlgorithm

__all__ = ["EFPIAlgorithm", "FastEFPIAlgorithm"]
