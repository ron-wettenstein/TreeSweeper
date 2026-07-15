"""Public API: one explainer, three interchangeable engines.

:class:`FastEFPI` is the single entry point for expected feature permutation importance
and partial dependence. The ``approach`` selects the engine; ``"auto"`` (the default)
picks a sensible one from the model size, the data size, and whether the optional
compiled engines are installed:

  * ``"fast"``            -- treelite GTIL sweep. Always available, no compile step.
  * ``"path_sweep"``      -- compiled per-row sweep (numba). ~10x faster on large
                            problems, at a one-time ~8s first-run compile (cached on disk
                            afterwards).
  * ``"single_ensemble"`` -- one tl2cgen-compiled multi-target ensemble.
  * ``"auto"``            -- ``"fast"`` for small problems (where the compile step would
                            dominate) or when numba is missing; otherwise ``"path_sweep"``.

The engine is resolved per call, because ``"auto"`` needs the row count ``n`` (only
known once ``X`` arrives) -- so the same instance can answer a small call with ``"fast"``
and a large one with ``"path_sweep"``. This costs nothing extra: the model is parsed
exactly once (all engines share the one :class:`TreeEnsemble` and its cached float64
rebuild) and each engine is constructed at most once per instance.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from fastefpi.core.result_types import PDPResult
from fastefpi.model_io import load_model
from fastefpi.scoring import ScoringFunction

# Below these, the GTIL engine finishes fast enough that the compiled engine's one-time
# build/compile cost would dominate -- so "auto" stays on "fast".
AUTO_SMALL_ROWS = 2000
AUTO_SMALL_TREES = 300

_VALID_APPROACHES = ("auto", "fast", "path_sweep", "single_ensemble")

# Printed once per process when "auto" wanted the compiled engine but numba is missing.
_NUMBA_HINT = r"""
+------------------------------------------------------------------------+
| fastefpi: using the FastEFPI (GTIL) engine because numba is not         |
| installed. For ~10x faster importance/PDP on large problems, install    |
| numba and the compiled path-sweep engine will be selected automatically |
| (or pass approach="path_sweep"):                                        |
|                                                                         |
|     pip install "fastefpi[path-sweep]"        # or: pip install numba    |
|                                                                         |
| Note: the compiled engine has a one-time ~8s first-run compile, cached  |
| on disk afterwards.                                                     |
+------------------------------------------------------------------------+
"""
_numba_hint_shown = False


def _numba_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("numba") is not None


def _tl2cgen_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("tl2cgen") is not None


def _print_numba_hint() -> None:
    global _numba_hint_shown
    if not _numba_hint_shown:
        print(_NUMBA_HINT)
        _numba_hint_shown = True


def _select_approach(approach: str, ensemble, n_rows: int) -> str:
    """Resolve ``approach`` (possibly ``"auto"``) to a concrete engine name, validating
    that the requested optional dependency is installed."""
    if approach not in _VALID_APPROACHES:
        raise ValueError(
            f"Unknown approach {approach!r}; choose one of {_VALID_APPROACHES}."
        )
    if approach == "path_sweep":
        if not _numba_available():
            raise ImportError(
                "approach='path_sweep' needs numba. Install it with "
                "`pip install \"fastefpi[path-sweep]\"` (or `pip install numba`)."
            )
        return "path_sweep"
    if approach == "single_ensemble":
        if not _tl2cgen_available():
            raise ImportError(
                "approach='single_ensemble' needs tl2cgen. Install it with "
                "`pip install \"fastefpi[single-ensemble]\"` (or `pip install tl2cgen`)."
            )
        return "single_ensemble"
    if approach == "fast":
        return "fast"

    # auto: small problems (or no numba) stay on the always-available GTIL engine.
    is_small = n_rows < AUTO_SMALL_ROWS and len(ensemble.trees) < AUTO_SMALL_TREES
    if is_small:
        return "fast"
    if _numba_available():
        return "path_sweep"
    _print_numba_hint()
    return "fast"


def _construct(approach_name: str, ensemble):
    """Build the concrete algorithm for a resolved engine name (lazy imports so the base
    install never needs numba / tl2cgen)."""
    if approach_name == "fast":
        from fastefpi.algorithms.fast_efpi import FastEFPIAlgorithm

        return FastEFPIAlgorithm(ensemble)
    if approach_name == "path_sweep":
        from fastefpi.algorithms.path_sweep import PathSweepAlgorithm

        return PathSweepAlgorithm(ensemble)
    if approach_name == "single_ensemble":
        from fastefpi.algorithms.single_ensemble import SingleEnsembleAlgorithm

        return SingleEnsembleAlgorithm(ensemble)
    raise ValueError(f"Unknown engine {approach_name!r}.")  # unreachable via _select_approach


class FastEFPI:
    """Expected feature permutation importance and partial dependence for tree ensembles.

    Parameters
    ----------
    model
        A fitted tree ensemble: XGBoost, LightGBM, or scikit-learn HistGradientBoosting /
        RandomForest / ExtraTrees (regression or binary classification).
    approach : {"auto", "fast", "path_sweep", "single_ensemble"}, default "auto"
        The engine to use (see the module docstring). ``"auto"`` decides from the model
        and data size and the available optional dependencies.

    Notes
    -----
    The engine is resolved per ``permutation_importance`` / ``pdp`` / ``predict`` call
    (``"auto"`` selects from that call's row count), while the model itself is parsed
    exactly once and each selected engine is constructed at most once per instance --
    so one instance serves both tasks, and small and large calls, from a single model
    parse. ``approach_used`` reports the engine used by the most recent call.
    """

    def __init__(self, model, approach: str = "auto"):
        if approach not in _VALID_APPROACHES:
            raise ValueError(
                f"Unknown approach {approach!r}; choose one of {_VALID_APPROACHES}."
            )
        self._model = model
        self.approach = approach
        self._ensemble = None
        # resolved engine name -> constructed algorithm; every engine shares the one
        # parsed ensemble (and its cached float64 rebuild), so switching is cheap
        self._algorithms: dict = {}
        self.approach_used: Optional[str] = None

    def _resolve(self, n_rows: int):
        if self._ensemble is None:
            self._ensemble = load_model(self._model)  # the model is parsed exactly once
        engine_name = _select_approach(self.approach, self._ensemble, n_rows)
        if engine_name not in self._algorithms:
            self._algorithms[engine_name] = _construct(engine_name, self._ensemble)
        self.approach_used = engine_name
        return self._algorithms[engine_name]

    @property
    def ensemble(self):
        """The parsed :class:`TreeEnsemble` (loaded lazily on first use)."""
        if self._ensemble is None:
            self._ensemble = load_model(self._model)
        return self._ensemble

    def predict(self, X) -> np.ndarray:
        """Model prediction per row (probabilities for a classifier, values otherwise)."""
        return self._resolve(np.shape(X)[0]).predict(X)

    def permutation_importance(
        self,
        X,
        y,
        metric: Optional[ScoringFunction] = None,
        repetitions: Optional[int] = None,
        random_state=None,
        batch_size: Optional[int] = None,
    ) -> dict[int, float]:
        """Expected feature permutation importance ``{feature: importance}``.

        For a row-linear ``metric`` (MSE, MAE, LogLoss, Accuracy, R2, Recall) this is the
        exact closed-form expectation over all permutations. Non-row-linear metrics (F1,
        Precision, AUCROC) use the sampled estimator and require ``repetitions``. ``metric``
        defaults to ``LogLoss`` for classifiers and ``MSE`` for regressors.

        ``batch_size`` (sampled estimator only) processes the repetitions in batches,
        capping the estimator's working memory at O(batch_size * n) in exchange for one
        sweep pass per batch -- the results are identical for every batch size (same
        permutation draws, same score order). Default ``None``: all repetitions in one
        batch (one sweep pass, O(repetitions * n) memory). See ``SAMPLED_EFPI.md``."""
        return self._resolve(np.shape(X)[0]).permutation_importance(
            X, y, metric=metric, repetitions=repetitions, random_state=random_state,
            batch_size=batch_size,
        )

    def pdp(self, X, features=None, centered: bool = True) -> dict[int, PDPResult]:
        """Full-resolution partial dependence ``{feature: PDPResult}`` (every split point).

        ``features`` restricts the computed set (default: all features with splits);
        ``centered`` subtracts the mean prediction. Returns values -- call
        :meth:`PDPResult.plot` to render one with matplotlib."""
        return self._resolve(np.shape(X)[0]).pdp(X, features=features, centered=centered)


# --------------------------------------------------------------------------- #
# Functional API (sklearn-shaped one-shot calls)
# --------------------------------------------------------------------------- #
def permutation_importance(
    model,
    X,
    y,
    approach: str = "auto",
    metric: Optional[ScoringFunction] = None,
    repetitions: Optional[int] = None,
    random_state=None,
    batch_size: Optional[int] = None,
) -> dict[int, float]:
    """One-shot expected feature permutation importance. Equivalent to
    ``FastEFPI(model, approach).permutation_importance(X, y, ...)``."""
    return FastEFPI(model, approach).permutation_importance(
        X, y, metric=metric, repetitions=repetitions, random_state=random_state,
        batch_size=batch_size,
    )


def partial_dependence(
    model, X, approach: str = "auto", features=None, centered: bool = True
) -> dict[int, PDPResult]:
    """One-shot partial dependence. Equivalent to
    ``FastEFPI(model, approach).pdp(X, ...)``."""
    return FastEFPI(model, approach).pdp(X, features=features, centered=centered)
