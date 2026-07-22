"""Ground-truth oracles for tests, benchmarks, and the paper.

Two independent references:
  * :class:`NaiveReference` -- our own brute force, predicting the *full* model on
    modified data with no algorithmic shortcuts. Validates the sweep/decomposition.
  * :class:`SklearnReference` -- cross-check against scikit-learn's standard
    randomized permutation importance and partial dependence.
"""
from __future__ import annotations

import numpy as np

from treesweeper.core.model_operations import gtil_predict
from treesweeper.core.result_types import to_prediction
from treesweeper.model_io import load_model
from treesweeper.scoring import ScoringFunction, prepare_labels


class NaiveReference:
    """Brute-force oracle. Uses the *same* float64 full-model backend as the engines
    (so any disagreement is the algorithm, not the predictor), but every
    evaluation re-predicts on explicitly modified data with no shortcuts."""

    def __init__(self, model):
        self.ensemble = load_model(model)
        self.is_classifier = self.ensemble.is_classifier

    def _predict(self, X) -> np.ndarray:
        X = self.ensemble.prepare_input(X)
        return to_prediction(gtil_predict(self.ensemble.full_model(), X), self.is_classifier)

    def _features(self):
        return self.ensemble.features_with_splits()

    def full_pdp(self, X, centered: bool = True) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Per feature: ``(unique_values, mean_prediction - center)`` evaluated by
        setting the column to each unique value and predicting the whole model."""
        X = self.ensemble.prepare_input(X)
        center = float(np.mean(self._predict(X))) if centered else 0.0
        X_modified = X.copy()  # shared probe buffer; column restored after each feature
        pdp_by_feature: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for feature in self._features():
            column = X[:, feature]
            unique_values = np.unique(column[~np.isnan(column)])
            if np.isnan(column).any():  # NaN is just another value to probe (routes via default)
                unique_values = np.append(unique_values, np.nan)
            pdp_values = np.empty(unique_values.shape[0])
            for value_index, value in enumerate(unique_values):
                X_modified[:, feature] = value
                pdp_values[value_index] = float(np.mean(self._predict(X_modified))) - center
            X_modified[:, feature] = column
            pdp_by_feature[feature] = (unique_values, pdp_values)
        return pdp_by_feature

    def expected_importance_exact(self, X, y, metric: ScoringFunction) -> dict[int, float]:
        """Exact n-replacement expectation: average the metric over replacing the
        column with *every* value present in it. The oracle for the row-separable
        (closed-form) EFPI path. ``O(n)`` full predicts per feature."""
        X = self.ensemble.prepare_input(X)
        y = prepare_labels(y, X.shape[0])
        baseline_score = metric(y, self._predict(X))
        n_rows = X.shape[0]
        X_modified = X.copy()  # shared probe buffer; column restored after each feature
        importance: dict[int, float] = {}
        for feature in self._features():
            column = X[:, feature]  # X is never mutated, so a view is safe
            score_sum = 0.0
            for replacement_value in column:
                X_modified[:, feature] = replacement_value
                score_sum += metric(y, self._predict(X_modified))
            X_modified[:, feature] = column
            importance[feature] = metric.signed_importance(score_sum / n_rows - baseline_score)
        return importance

    def importance_sampled(self, X, y, metric: ScoringFunction, repetitions: int, rng) -> dict[int, float]:
        """Randomized FPI: shuffle the column and re-predict the full model.
        Oracle for the sampled path. Matches ``treesweeper.core.efpi.efpi_sampled``
        bit-for-bit under a shared seed (same feature order, same ``rng.permutation``
        draws)."""
        X = self.ensemble.prepare_input(X)
        y = prepare_labels(y, X.shape[0])
        baseline_score = metric(y, self._predict(X))
        n_rows = X.shape[0]
        X_modified = X.copy()  # shared probe buffer; column restored after each feature
        importance: dict[int, float] = {}
        for feature in self._features():
            score_sum = 0.0
            for _ in range(repetitions):
                permutation = rng.permutation(n_rows)
                X_modified[:, feature] = X[permutation, feature]
                score_sum += metric(y, self._predict(X_modified))
            X_modified[:, feature] = X[:, feature]
            importance[feature] = metric.signed_importance(score_sum / repetitions - baseline_score)
        return importance


class SklearnReference:
    """Cross-check against the scikit-learn ecosystem (randomized FPI / PDP)."""

    @staticmethod
    def permutation_importance(estimator, X, y, scoring, n_repeats, random_state):
        from sklearn.inspection import permutation_importance

        result = permutation_importance(
            estimator, X, y, scoring=scoring, n_repeats=n_repeats, random_state=random_state
        )
        return result.importances_mean

    @staticmethod
    def pdp(estimator, X, features, grid_resolution: int = 100, response_method: str = "auto"):
        from sklearn.inspection import partial_dependence

        return {
            feature: partial_dependence(
                estimator, X, [feature], grid_resolution=grid_resolution, kind="average",
                response_method=response_method,
            )
            for feature in features
        }

    @staticmethod
    def full_pdp(estimator, X, feature_points: dict, response_method: str = "auto",
                 method: str = "brute"):
        """Brute-force full-resolution PDP: one ``partial_dependence`` call per feature
        with ``custom_values`` set to that feature's exact grid (e.g. every split
        threshold), instead of a percentile-based grid. ``feature_points`` maps a
        feature (index or name, matching ``features`` passed to ``partial_dependence``)
        to its 1-D array of grid values. ``method="brute"`` forces the same PDP
        definition we compute -- the average model output over the passed data with the
        column overwritten -- rather than the tree-``"recursion"`` marginalization
        scikit-learn defaults to for forests (which integrates over the training
        distribution encoded in the trees, a different quantity)."""
        from sklearn.inspection import partial_dependence

        return {
            feature: partial_dependence(
                estimator, X, [feature], custom_values={feature: np.asarray(values)},
                kind="average", response_method=response_method, method=method,
            )
            for feature, values in feature_points.items()
        }
