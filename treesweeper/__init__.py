"""treesweeper -- fast expected feature permutation importance and PDP for tree ensembles.

Supports XGBoost, LightGBM, and scikit-learn HistGradientBoosting / RandomForest /
ExtraTrees; numerical features (also in models with categorical splits), regression and
binary classification.

The single entry point is :class:`FastEFPI` (or the functional :func:`permutation_importance`
/ :func:`partial_dependence`), which dispatches to one of two interchangeable engines via
its ``approach`` argument -- see :mod:`treesweeper.api`.
"""
from treesweeper.api import (
    FastEFPI,
    partial_dependence,
    permutation_importance,
)
from treesweeper.core.result_types import PDPResult
from treesweeper.model_io import load_model
from treesweeper.reference import NaiveReference, SklearnReference
from treesweeper.scoring import (
    AUCROC,
    Accuracy,
    Correlation,
    F1,
    LogLoss,
    MAE,
    MSE,
    Precision,
    R2,
    Recall,
    ScoringFunction,
)

__all__ = [
    "FastEFPI",
    "permutation_importance",
    "partial_dependence",
    "load_model",
    "PDPResult",
    "ScoringFunction",
    "MSE",
    "MAE",
    "LogLoss",
    "Accuracy",
    "R2",
    "Recall",
    "Precision",
    "F1",
    "AUCROC",
    "Correlation",
    "NaiveReference",
    "SklearnReference",
]
