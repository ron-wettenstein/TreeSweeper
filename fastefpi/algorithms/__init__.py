"""fastefpi.algorithms -- the interchangeable EFPI/PDP engines.

Every engine subclasses :class:`fastefpi.algorithms.base.EFPIAlgorithm` and provides a
split-prediction stream; the shared consumers in :mod:`fastefpi.core` turn that stream
into PDP and expected permutation importance. Engines override the hot paths where they
have a faster specialization (PathSweep's fused numba kernels), falling back to the
shared consumers otherwise.

  * ``fast``            -> :class:`fastefpi.algorithms.fast_efpi.FastEFPIAlgorithm`
                          (treelite GTIL sweep; no optional deps).
  * ``path_sweep``      -> :class:`fastefpi.algorithms.path_sweep.PathSweepAlgorithm`
                          (compiled per-row sweep; needs the ``path-sweep`` extra: numba).
  * ``single_ensemble`` -> :class:`fastefpi.algorithms.single_ensemble.SingleEnsembleAlgorithm`
                          (one tl2cgen-compiled multi-target ensemble; needs the
                          ``single-ensemble`` extra: tl2cgen).

IMPORTANT: this package intentionally does NOT eagerly import ``path_sweep`` or
``single_ensemble`` -- they pull in numba / tl2cgen at module load. Import those
submodules lazily (as :mod:`fastefpi.api` does) so the base install works without the
optional extras.
"""

from fastefpi.algorithms.base import EFPIAlgorithm
from fastefpi.algorithms.fast_efpi import FastEFPIAlgorithm

__all__ = ["EFPIAlgorithm", "FastEFPIAlgorithm"]
