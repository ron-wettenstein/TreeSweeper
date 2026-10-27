"""Result types and the margin->prediction boundary shared by every engine.

Predictions flow through the pipeline as raw margins; the inverse link (sigmoid for a
binary classifier, exp for a log-link regressor, identity otherwise) is applied only
here, at the scoring / PDP boundary. ``PDPResult`` is the public partial-dependence result; ``bin_ids`` /
``interval_counts`` map feature values onto the sweep's interval columns.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


# --------------------------------------------------------------------------- #
# Margin -> prediction
# --------------------------------------------------------------------------- #
def _sigmoid(margins: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-margins))


def to_prediction(margins: np.ndarray, link: str) -> np.ndarray:
    """Raw margin -> prediction through the model's inverse ``link`` (``TreeEnsemble.link``):
    "sigmoid" (binary classifier, logistic regression), "exp" (Poisson / gamma / Tweedie /
    Cox objectives), or "identity"."""
    if link == "sigmoid":
        return _sigmoid(margins)
    if link == "exp":
        return np.exp(margins)
    return margins


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@dataclass
class PDPResult:
    feature: int
    thresholds: np.ndarray  # (s,) split points
    values: np.ndarray      # (s+1,) per finite-interval PDP value (centered unless centered=False)
    nan_value: Optional[float]  # PDP value when the feature is NaN; None if the model rejects NaN
    side: str = "right"     # searchsorted side: "right" for "<", "left" for "<="

    def evaluate(self, x) -> np.ndarray:
        """PDP value at arbitrary x (floor into the containing interval); NaN -> nan_value."""
        x = np.asarray(x, dtype=np.float64)
        scalar = x.ndim == 0
        x = np.atleast_1d(x)
        idx = np.clip(
            np.searchsorted(self.thresholds, x, side=self.side), 0, len(self.values) - 1
        )
        nan_fill = np.nan if self.nan_value is None else self.nan_value
        out = np.where(np.isnan(x), nan_fill, self.values[idx])
        return float(out[0]) if scalar else out

    def plot(self, ax=None, show_nan: bool = True):
        """Plot the partial dependence as a step function of the feature.

        The PDP is piecewise-constant between split points; the outer (unbounded)
        intervals are drawn with a small margin. If ``show_nan`` and the model has a
        NaN bin for this feature, its value is drawn as a dashed reference line
        (models that reject NaN have none). Returns the axes."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()

        ths = self.thresholds
        if len(ths) == 0:  # no splits -> constant PDP
            ax.axhline(self.values[0])
        else:
            span = ths[-1] - ths[0]
            margin = 0.05 * span if span > 0 else max(abs(ths[0]), 1.0)
            edges = np.concatenate(([ths[0] - margin], ths, [ths[-1] + margin]))
            # step (where="post"): values[k] holds on [edges[k], edges[k+1])
            ax.step(edges, np.append(self.values, self.values[-1]), where="post")

        nan_value = self.nan_value
        if show_nan and nan_value is not None and np.isfinite(nan_value):
            ax.axhline(nan_value, linestyle="--", color="gray", label="NaN")
            ax.legend()

        ax.set_xlabel(f"feature {self.feature}")
        ax.set_ylabel("partial dependence")
        return ax


# --------------------------------------------------------------------------- #
# Binning: value -> interval column
# --------------------------------------------------------------------------- #
def bin_ids(col: np.ndarray, thresholds: np.ndarray, side: str = "right") -> np.ndarray:
    """Interval id per value: 0..s for finite values, s+1 for NaN (routes via default
    direction). ``side="right"`` matches ``x < threshold`` (XGBoost); ``side="left"``
    matches ``x <= threshold`` (LightGBM, HistGBDT)."""
    ids = np.searchsorted(thresholds, col, side=side)
    return np.where(np.isnan(col), len(thresholds) + 1, ids)


def interval_counts(
    X: np.ndarray, feature: int, thresholds: np.ndarray, side: str = "right"
) -> np.ndarray:
    """Row counts per bin, aligned with the s+2 prediction columns (NaN bin last)."""
    return np.bincount(bin_ids(X[:, feature], thresholds, side), minlength=len(thresholds) + 2)
