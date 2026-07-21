"""Engine-agnostic partial-dependence (PDP) consumer.

Streams ``algo.iter_split_predictions`` and averages each interval's predictions into a
:class:`treesweeper.core.result_types.PDPResult` (NaN bin separated out for NaN-capable
models). Shared by every algorithm; an engine may override with a faster specialization
(PathSweep's fused kernel), keeping this as the reference and the fallback.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from treesweeper.core.result_types import PDPResult, to_prediction


def pdp(algo, X: np.ndarray, features=None, centered: bool = True) -> dict[int, PDPResult]:
    """Per feature ``(thresholds, per-interval PDP value)`` from the split stream.

    Each interval's PDP value is the mean prediction when the feature is pinned to that
    interval, minus the (optional) global-prediction center. The NaN bin, yielded last,
    becomes ``PDPResult.nan_value`` (``None`` for models that reject NaN)."""
    center = float(np.mean(algo.predict(X))) if centered else 0.0
    wanted_features = None if features is None else set(features)
    # feature -> (thresholds, per-interval PDP values)
    pdp_by_feature: dict[int, tuple[list[float], list[float]]] = {}
    nan_values: dict[int, float] = {}  # absent when the model rejects NaN
    # the subset goes into the stream itself so engines skip the sweep work for
    # unselected features (filtering the yields here would still pay the full sweep)
    for split_pred in algo.iter_split_predictions(
        X, features=wanted_features, progress_desc="PDP"
    ):
        pdp_value = float(to_prediction(split_pred.predictions, algo.is_classifier).mean()) - center
        if split_pred.is_nan:
            nan_values[split_pred.feature] = pdp_value
        else:
            thresholds, values = pdp_by_feature.setdefault(split_pred.feature, ([], []))
            values.append(pdp_value)
            if split_pred.threshold is not None:
                thresholds.append(split_pred.threshold)
    return {
        feature: PDPResult(
            feature,
            np.array(thresholds, dtype=np.float64),
            np.array(values, dtype=np.float64),
            nan_values.get(feature),
            algo.ensemble.searchsorted_side,
        )
        for feature, (thresholds, values) in pdp_by_feature.items()
    }
