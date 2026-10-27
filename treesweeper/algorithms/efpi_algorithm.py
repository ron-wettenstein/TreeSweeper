"""The algorithm base class + the FastEFPI engine: one split-prediction contract, shared consumers.

Every engine is piecewise-constant in a single feature, so it can enumerate, per feature,
the full-model prediction on each of that feature's constant intervals. An engine only
has to provide that stream (:meth:`iter_split_predictions`) and a margin predictor
(:meth:`predict_margin`); PDP and both EFPI paths then come from the engine-agnostic
consumers in :mod:`treesweeper.core`. This keeps the algorithms free of scoring logic and
guarantees they agree with each other (and with ``NaiveReference``) by construction.

An engine overrides :meth:`permutation_importance` / :meth:`pdp` / :meth:`matrix_per_feature`
only when it has a genuinely faster specialization (e.g. PathSweep's fused numba kernels);
the base implementations remain the correctness reference and the fallback.

:class:`FastEFPIAlgorithm` (``approach="fast"``) lives here too: the treelite GTIL sweep
engine that overrides nothing, using the shared consumers unchanged. It is the default
engine and the fallback when numba is unavailable.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator, Optional

import numpy as np

from treesweeper.core import efpi as _efpi_consumers
from treesweeper.core import pdp as _pdp_consumers
from treesweeper.core.model_operations import (
    SplitPrediction,
    SplitValuePredictor,
    TreeEnsemble,
    gtil_predict,
)
from treesweeper.core.result_types import to_prediction
from treesweeper.model_io import load_model
from treesweeper.scoring import LogLoss, MSE, ScoringFunction, prepare_labels


class EFPIAlgorithm(ABC):
    """Base class for the interchangeable EFPI/PDP engines.

    Subclasses set ``self.ensemble`` / ``self.is_classifier`` / ``self.link`` (see
    :meth:`_load`) and implement :meth:`predict_margin` and :meth:`iter_split_predictions`.
    """

    ensemble: TreeEnsemble
    is_classifier: bool
    link: str

    def _load(self, model) -> TreeEnsemble:
        """Accept either a raw fitted model or an already-parsed ``TreeEnsemble`` (the
        explainer parses once and shares it across the chosen engine)."""
        ensemble = model if isinstance(model, TreeEnsemble) else load_model(model)
        self.ensemble = ensemble
        self.is_classifier = ensemble.is_classifier
        self.link = ensemble.link
        return ensemble

    # -- prediction ---------------------------------------------------------- #
    @abstractmethod
    def predict_margin(self, X: np.ndarray) -> np.ndarray:
        """Raw model margin per row (pre-link)."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Prediction per row: the margin through the model's inverse link
        (probabilities for a classifier, values otherwise)."""
        return to_prediction(self.predict_margin(X), self.link)

    # -- the split-prediction stream (the engine's one required producer) ----- #
    @abstractmethod
    def iter_split_predictions(
        self,
        X: np.ndarray,
        features: Optional[set] = None,
        progress_desc: Optional[str] = None,
    ) -> Iterator[SplitPrediction]:
        """Yield, per feature and per constant interval (finite intervals in order,
        then the NaN bin when supported), the full-model raw margin with that feature
        pinned to the interval. Features are yielded in ascending order. ``features``
        restricts the stream to that subset -- engines must skip the sweep work for
        unselected features, not just filter the yields (``None`` = all features with
        splits). Every interval ``0..s`` (+ NaN bin) must be yielded, empty or not:
        consumers align thresholds with values positionally."""

    def matrix_per_feature(
        self, X: np.ndarray, progress_desc: Optional[str] = None
    ) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
        """Stack the stream into ``(feature, thresholds[s], predictions[n, s+2])`` per
        feature: columns ``0..s`` are the finite intervals, column ``s+1`` the NaN bin
        (present only when the model supports NaN). Aligns 1:1 with
        :func:`treesweeper.core.result_types.bin_ids`. Engines with a native dense sweep
        override this; the default builds it from :meth:`iter_split_predictions`."""
        current_feature: Optional[int] = None
        interval_preds: list[np.ndarray] = []
        thresholds: list[float] = []
        for split_pred in self.iter_split_predictions(X, progress_desc=progress_desc):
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

    # -- public API: PDP + EFPI (dispatch to the shared consumers) ------------ #
    def pdp(self, X, features=None, centered: bool = True):
        X = self.ensemble.prepare_input(X)
        return _pdp_consumers.pdp(self, X, features, centered)

    def permutation_importance(
        self,
        X,
        y,
        metric: Optional[ScoringFunction] = None,
        repetitions: Optional[int] = None,
        random_state=None,
    ) -> dict[int, float]:
        if metric is None:
            metric = LogLoss() if self.is_classifier else MSE()
        X = self.ensemble.prepare_input(X)
        y = prepare_labels(y, X.shape[0])

        if metric.is_row_linear:
            return self._efpi_exact(X, y, metric)
        if repetitions is None:
            raise ValueError(
                "A non-row-separable scoring function (e.g. F1, AUCROC) requires "
                "`repetitions` for the sampled estimator."
            )
        rng = np.random.default_rng(random_state)
        return self._efpi_sampled(X, y, metric, repetitions, rng)

    # Overridable seams: engines with a fused fast path replace these.
    def _efpi_exact(self, X, y, metric: ScoringFunction) -> dict[int, float]:
        return _efpi_consumers.efpi_exact(self, X, y, metric)

    def _efpi_sampled(self, X, y, metric: ScoringFunction, repetitions: int, rng) -> dict[int, float]:
        return _efpi_consumers.efpi_sampled(self, X, y, metric, repetitions, rng)


class FastEFPIAlgorithm(EFPIAlgorithm):
    """FastEFPI engine (``approach="fast"``): the treelite GTIL sweep.

    Produces the split-prediction stream from :class:`SplitValuePredictor` -- a telescoping
    per-threshold sweep over per-feature sub-tree ensembles, predicted with treelite GTIL (no
    compilation). No optional dependencies, so this is the default engine and the fallback
    when numba is unavailable. Uses the base class's shared EFPI / PDP consumers unchanged.
    """

    def __init__(self, model):
        self._load(model)
        self._svp = SplitValuePredictor(self.ensemble)

    def predict_margin(self, X: np.ndarray) -> np.ndarray:
        X = self.ensemble.prepare_input(X)
        return gtil_predict(self.ensemble.full_model(), X)

    def iter_split_predictions(
        self,
        X: np.ndarray,
        features: Optional[set] = None,
        progress_desc: Optional[str] = None,
    ) -> Iterator[SplitPrediction]:
        return self._svp.iter_split_predictions(X, features=features, progress_desc=progress_desc)
