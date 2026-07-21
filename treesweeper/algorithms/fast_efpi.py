"""FastEFPI engine: the treelite GTIL sweep (the always-available default).

Produces the split-prediction stream from :class:`SplitValuePredictor` -- a telescoping
per-threshold sweep over per-feature sub-tree ensembles, predicted with treelite GTIL (no
compilation). No optional dependencies, so this is the default engine and the fallback
when numba is unavailable. Uses the base class's shared EFPI / PDP consumers unchanged.
"""
from __future__ import annotations

from typing import Iterator, Optional

import numpy as np

from treesweeper.core.model_operations import SplitPrediction, SplitValuePredictor, gtil_predict
from treesweeper.algorithms.base import EFPIAlgorithm


class FastEFPIAlgorithm(EFPIAlgorithm):
    """GTIL-based engine (``approach="fast"``)."""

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
