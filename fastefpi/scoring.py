"""Scoring functions for expected feature permutation importance.

Naming follows scikit-learn's scoring conventions. Every scoring function inherits
:class:`ScoringFunction` and sets two class attributes:

  * ``is_row_linear`` -- whether the score is an affine function of a sum of
    independent per-row terms (coefficients may depend on the fixed labels). If so it
    admits the exact closed-form EFPI (`_efpi_linear`); otherwise it needs sampling.
  * ``greater_is_better`` -- score (higher is better) vs. loss (lower is better);
    this sets the sign of the reported importance.

Predictions passed to ``__call__`` are already mapped through the model's inverse
link (probabilities for classifiers), so scoring functions never apply sigmoid.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class ScoringFunction(ABC):
    is_row_linear: bool
    greater_is_better: bool

    @abstractmethod
    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        pass

    def signed_importance(self, delta: float) -> float:
        """``permuted - original`` -> importance (positive == feature matters):
        a score drops under permutation, a loss rises, so flip scores."""
        return -delta if self.greater_is_better else delta


def prepare_labels(y, n_rows: int) -> np.ndarray:
    """Validate ``y`` and return it as a flat ``(n,)`` array.

    A single-column ``(n, 1)`` label array (``df[["target"]].values``, ``y.reshape(-1, 1)``)
    is flattened; any other 2-D shape or a row-count mismatch raises. Without this, an
    ``(n, 1)`` ``y`` silently broadcasts against the ``(n,)`` predictions to an ``(n, n)``
    matrix inside every scoring function, and ``np.mean`` reduces it to a plausible-looking
    but wrong score -- no error is ever raised."""
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()
    if y.ndim != 1:
        raise ValueError(
            f"y must be 1-D of length n (or a single (n, 1) column); got shape {y.shape}."
        )
    if y.shape[0] != n_rows:
        raise ValueError(f"y has {y.shape[0]} rows but X has {n_rows}.")
    return y


# --------------------------------------------------------------------------- #
# Regression
# --------------------------------------------------------------------------- #
class MSE(ScoringFunction):
    is_row_linear = True
    greater_is_better = False

    def __call__(self, y, p):
        return float(np.mean((np.asarray(y, float) - p) ** 2))


class MAE(ScoringFunction):
    is_row_linear = True
    greater_is_better = False

    def __call__(self, y, p):
        return float(np.mean(np.abs(np.asarray(y, float) - p)))


class R2(ScoringFunction):
    # Affine in the row-separable SS_res: SS_tot uses only the (fixed) labels, so it
    # is constant under permutation -> R2 = 1 - SS_res/SS_tot admits the exact EFPI.
    is_row_linear = True
    greater_is_better = True

    def __call__(self, y, p):
        y = np.asarray(y, float)
        ss_res = float(np.sum((y - p) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


# --------------------------------------------------------------------------- #
# Classification (expect p = probabilities; classes thresholded at 0.5)
# --------------------------------------------------------------------------- #
class LogLoss(ScoringFunction):
    is_row_linear = True
    greater_is_better = False

    def __init__(self, eps: float = 1e-12):
        self.eps = eps

    def __call__(self, y, p):
        p = np.clip(p, self.eps, 1.0 - self.eps)
        y = np.asarray(y, float)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


class Accuracy(ScoringFunction):
    # Row-separable: each row's correctness depends only on its own prediction.
    is_row_linear = True
    greater_is_better = True

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def __call__(self, y, p):
        return float(np.mean((np.asarray(p) >= self.threshold).astype(int) == np.asarray(y)))


def _confusion(y, p) -> tuple[float, float, float]:
    """(TP, FP, FN) at a 0.5 probability threshold."""
    y = np.asarray(y) == 1
    pred = np.asarray(p) >= 0.5
    return float((pred & y).sum()), float((pred & ~y).sum()), float((~pred & y).sum())


def _ratio(num: float, denom: float) -> float:
    return num / denom if denom > 0 else 0.0


class Recall(ScoringFunction):
    # TP/(TP+FN) = TP/P. The positive count P depends only on the (fixed) labels ->
    # constant under permutation, so Recall is affine in the row-separable TP -> exact.
    is_row_linear = True
    greater_is_better = True

    def __call__(self, y, p):
        tp, _, fn = _confusion(y, p)
        return _ratio(tp, tp + fn)


class Precision(ScoringFunction):
    # TP/(TP+FP) = TP/PP. Predicted-positive count PP varies with the predictions ->
    # ratio of two varying sums -> not row-separable -> sampled path.
    is_row_linear = False
    greater_is_better = True

    def __call__(self, y, p):
        tp, fp, _ = _confusion(y, p)
        return _ratio(tp, tp + fp)


class F1(ScoringFunction):
    # 2TP/(2TP+FP+FN) = 2TP/(PP+P). Denominator has the varying PP -> not separable.
    is_row_linear = False
    greater_is_better = True

    def __call__(self, y, p):
        tp, fp, fn = _confusion(y, p)
        return _ratio(2 * tp, 2 * tp + fp + fn)


class AUCROC(ScoringFunction):
    # Pairwise ranking metric -> couples rows -> not separable -> sampled path.
    is_row_linear = False
    greater_is_better = True

    def __call__(self, y, p):
        from sklearn.metrics import roc_auc_score

        y = np.asarray(y)
        if np.unique(y).size < 2:
            return 0.5
        return float(roc_auc_score(y, np.asarray(p)))


class Correlation(ScoringFunction):
    # Pearson r between labels and predictions. Its denominator (predicted-value std)
    # varies under permutation -> ratio of varying sums -> not row-separable, like
    # F1/AUCROC -> sampled path.
    is_row_linear = False
    greater_is_better = True

    def __call__(self, y, p):
        y = np.asarray(y, float)
        p = np.asarray(p, float)
        if np.std(y) == 0 or np.std(p) == 0:
            return 0.0
        return float(np.corrcoef(y, p)[0, 1])
