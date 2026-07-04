"""fastefpi -- fast expected feature permutation importance and PDP.

Supports XGBoost, LightGBM, and scikit-learn HistGradientBoosting; numerical
features, regression and binary classification.
"""
from .model_io import load_model
from .pdp_and_fpi import FastFPI, PDPResult
from .reference import NaiveReference, SklearnReference
from .scoring import (
    AUCROC,
    Accuracy,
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
    "load_model",
    "FastFPI",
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
    "NaiveReference",
    "SklearnReference",
]
