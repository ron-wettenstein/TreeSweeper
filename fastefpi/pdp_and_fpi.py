"""Margin-to-prediction and the public :class:`FastFPI` entry point for fast PDP
and expected feature permutation importance.

Predictions flow as raw margins; the inverse link (sigmoid for binary, identity for
regression) is applied only at the scoring / PDP boundary. Scoring functions live in
:mod:`fastefpi.scoring`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .model_io import load_model
from .scoring import LogLoss, MSE, ScoringFunction
from .tree_operations import SplitValuePredictor, gtil_predict


# --------------------------------------------------------------------------- #
# Margin -> prediction
# --------------------------------------------------------------------------- #
def _sigmoid(margins: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-margins))


def to_prediction(margins: np.ndarray, is_classifier: bool) -> np.ndarray:
    """Raw margin -> prediction: sigmoid for a (binary) classifier, identity otherwise."""
    return _sigmoid(margins) if is_classifier else margins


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


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
class FastFPI:
    def __init__(self, model):
        self.ensemble = load_model(model)
        self.is_classifier = self.ensemble.is_classifier  # -> sigmoid on the margins
        self._svp = SplitValuePredictor(self.ensemble)

    # -- helpers ------------------------------------------------------------- #
    def predict_margin(self, X) -> np.ndarray:
        X = self.ensemble.prepare_input(X)
        return gtil_predict(self.ensemble.full_model(), X)

    def predict(self, X) -> np.ndarray:
        return to_prediction(self.predict_margin(X), self.is_classifier)

    # -- PDP ----------------------------------------------------------------- #
    def pdp(self, X, features=None, centered: bool = True) -> dict[int, PDPResult]:
        X = self.ensemble.prepare_input(X)
        center = float(np.mean(self.predict(X))) if centered else 0.0
        wanted_features = None if features is None else set(features)
        # feature -> (thresholds, per-interval PDP values)
        pdp_by_feature: dict[int, tuple[list[float], list[float]]] = {}
        nan_values: dict[int, float] = {}  # absent when the model rejects NaN
        for split_pred in self._svp.iter_split_predictions(X, progress_desc="PDP"):
            if wanted_features is not None and split_pred.feature not in wanted_features:
                continue
            pdp_value = float(to_prediction(split_pred.predictions, self.is_classifier).mean()) - center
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
                self.ensemble.searchsorted_side,
            )
            for feature, (thresholds, values) in pdp_by_feature.items()
        }

    # -- permutation importance --------------------------------------------- #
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
        y = np.asarray(y)

        if metric.is_row_linear:
            return self._efpi_linear(X, y, metric)
        if repetitions is None:
            raise ValueError(
                "A non-row-separable scoring function (e.g. F1, AUCROC) requires "
                "`repetitions` for the sampled estimator."
            )
        rng = np.random.default_rng(random_state)
        return self._efpi_sampled(X, y, metric, repetitions, rng)

    def _efpi_linear(self, X, y, metric: ScoringFunction) -> dict[int, float]:
        baseline_score = metric(y, self.predict(X))
        n_rows = X.shape[0]
        expected_score: dict[int, float] = {}
        interval_row_counts = np.empty(0, dtype=np.intp)
        for split_pred in self._svp.iter_split_predictions(X, progress_desc="EFPI (exact)"):
            if split_pred.feature not in expected_score:  # first interval of a new feature
                expected_score[split_pred.feature] = 0.0
                thresholds = self.ensemble.distinct_thresholds(split_pred.feature)
                interval_row_counts = interval_counts(
                    X, split_pred.feature, thresholds, self.ensemble.searchsorted_side
                )
            row_count = interval_row_counts[split_pred.interval_index]
            if row_count:  # empty intervals contribute exactly 0 -> skip the metric
                interval_pred = to_prediction(split_pred.predictions, self.is_classifier)
                expected_score[split_pred.feature] += metric(y, interval_pred) * row_count / n_rows
        return {
            feature: metric.signed_importance(score - baseline_score)
            for feature, score in expected_score.items()
        }

    def _efpi_sampled(self, X, y, metric: ScoringFunction, repetitions: int, rng) -> dict[int, float]:
        baseline_score = metric(y, self.predict(X))
        n_rows = X.shape[0]
        importance: dict[int, float] = {}
        for feature, thresholds, interval_preds in self._svp.matrix_per_feature(
            X, progress_desc="EFPI (sampled)"
        ):
            # Permuting the column == permuting its precomputed bin ids (NaN
            # included), so we bin once and the rest is fancy indexing into
            # `interval_preds`.
            row_bins = bin_ids(X[:, feature], thresholds, self.ensemble.searchsorted_side)
            perms = np.empty((repetitions, n_rows), dtype=np.intp)
            for rep in range(repetitions):
                perms[rep] = rng.permutation(n_rows)
            permuted_bins = row_bins[perms]                                    # [reps, n]
            permuted_margins = interval_preds[np.arange(n_rows)[None, :], permuted_bins]  # gather
            permuted_preds = to_prediction(permuted_margins, self.is_classifier)
            score_sum = 0.0
            for rep in range(repetitions):
                score_sum += metric(y, permuted_preds[rep])
            importance[feature] = metric.signed_importance(score_sum / repetitions - baseline_score)
        return importance
