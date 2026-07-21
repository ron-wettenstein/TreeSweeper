"""Parse a gradient-boosted tree model into our internal :class:`TreeEnsemble`
(structural analysis; prediction goes through its float64 treelite rebuild).

Supported: XGBoost, LightGBM, scikit-learn HistGradientBoosting, and scikit-learn
RandomForest / ExtraTrees — regression and binary classification, numerical features
(missing values via learned default directions). Gradient-boosted models are already
additive (sum-of-trees). Averaging ensembles (RandomForest / ExtraTrees) are converted
to the same additive form by :func:`_standardize_averaging_ensemble`, so the rest of
the pipeline is identical. The split comparison may be ``<`` (XGBoost) or ``<=``
(the others); it is detected and threaded through. Multiclass is rejected.
"""
from __future__ import annotations

import json

import numpy as np
import treelite
from treelite import frontend

from treesweeper.core.model_operations import Tree, TreeEnsemble


def _to_treelite(model) -> treelite.Model:
    import xgboost as xgb

    if isinstance(model, xgb.Booster):
        return frontend.from_xgboost(model)

    if hasattr(model, "get_booster"):  # XGBRegressor / XGBClassifier
        return frontend.from_xgboost(model.get_booster())

    try:
        import lightgbm as lgb

        if isinstance(model, lgb.Booster):
            return frontend.from_lightgbm(model)
        if isinstance(model, lgb.LGBMModel):
            return frontend.from_lightgbm(model.booster_)
    except ImportError:
        pass

    try:
        from sklearn.ensemble import (
            ExtraTreesClassifier,
            ExtraTreesRegressor,
            HistGradientBoostingClassifier,
            HistGradientBoostingRegressor,
            RandomForestClassifier,
            RandomForestRegressor,
        )

        sklearn_supported = (
            HistGradientBoostingRegressor,
            HistGradientBoostingClassifier,
            RandomForestRegressor,
            RandomForestClassifier,
            ExtraTreesRegressor,
            ExtraTreesClassifier,
        )
        if isinstance(model, sklearn_supported):
            import treelite.sklearn

            return treelite.sklearn.import_model(model)
    except ImportError:
        pass

    raise TypeError(
        f"Unsupported model type {type(model)!r}. Supported: XGBoost, LightGBM, and "
        "scikit-learn HistGradientBoosting / RandomForest / ExtraTrees "
        "(regression / binary classification)."
    )


def _standardize_averaging_ensemble(j: dict) -> bool:
    """Rewrite an averaging forest (RandomForest / ExtraTrees) JSON *in place* into
    the standard additive (sum-of-trees) form the rest of the pipeline expects.
    Returns True when the model was such a forest (False for the no-op case):

      * fold the averaging weight ``1/T`` into every leaf, so summing the ``T`` trees
        reproduces the mean;
      * for a 2-class classifier, replace each vector leaf ``[p0, p1]`` with the
        positive-class probability ``p1`` -- already a probability, so the link stays
        identity (no sigmoid), which is correct for a forest;
      * flip the metadata to a single-output ``kRegressor`` with zero base score.

    No-op for models that are already additive (``average_tree_output`` falsy)."""
    if not j.get("average_tree_output"):
        return False

    n_tree = len(j["trees"])
    is_classifier = j["task_type"] == "kMultiClf"
    if is_classifier and j.get("num_class", [1])[0] != 2:
        raise NotImplementedError("Only binary (2-class) classification forests are supported.")
    positive_class = 1  # P(y == 1); matches the `y == 1` convention in the metrics

    for tree in j["trees"]:
        for node in tree["nodes"]:
            if "split_feature_id" in node:
                continue
            value = node["leaf_value"]
            if isinstance(value, (list, tuple)):
                value = value[positive_class]
            node["leaf_value"] = float(value) / n_tree

    j["task_type"] = "kRegressor"        # identity link downstream (no sigmoid)
    j["average_tree_output"] = False     # now a plain sum of trees
    j["num_class"] = [1]
    j["num_target"] = 1
    j["leaf_vector_shape"] = [1, 1]
    j["postprocessor"] = "identity"
    j["base_scores"] = [0.0]
    j["target_id"] = [0] * n_tree
    j["class_id"] = [0] * n_tree
    return True


def _model_comparison_op(j: dict) -> str:
    ops = {
        nd.get("comparison_op", "<")
        for t in j["trees"]
        for nd in t["nodes"]
        if "split_feature_id" in nd
    }
    if not ops:
        return "<"
    if len(ops) > 1:
        raise NotImplementedError(f"Mixed comparison operators {ops} are not supported.")
    op = ops.pop()
    if op not in ("<", "<="):
        raise NotImplementedError(f"Unsupported comparison operator {op!r}.")
    return op


def _extract_trees(tl_json: dict) -> list[Tree]:
    trees: list[Tree] = []
    for t in tl_json["trees"]:
        nodes = t["nodes"]
        idmap = {nd["node_id"]: i for i, nd in enumerate(nodes)}
        n = len(nodes)
        feature = np.full(n, -1, dtype=np.int64)
        threshold = np.zeros(n, dtype=np.float64)
        left = np.full(n, -1, dtype=np.int64)
        right = np.full(n, -1, dtype=np.int64)
        default_left = np.zeros(n, dtype=bool)
        leaf_value = np.zeros(n, dtype=np.float64)
        parent = np.full(n, -1, dtype=np.int64)

        for nd in nodes:
            i = idmap[nd["node_id"]]
            if "split_feature_id" not in nd:  # leaf
                val = nd["leaf_value"]
                if isinstance(val, (list, tuple)):
                    raise NotImplementedError(
                        "Vector leaf outputs (multiclass) are not supported in v1."
                    )
                leaf_value[i] = float(val)
                continue
            if nd.get("node_type") == "categorical_test_node" or "category_list" in nd:
                raise NotImplementedError("Categorical splits are not supported in v1.")
            feature[i] = int(nd["split_feature_id"])
            threshold[i] = float(nd["threshold"])
            l = idmap[nd["left_child"]]
            r = idmap[nd["right_child"]]
            left[i] = l
            right[i] = r
            default_left[i] = bool(nd.get("default_left", False))
            parent[l] = i
            parent[r] = i

        trees.append(Tree(feature, threshold, left, right, default_left, leaf_value, parent))
    return trees


def _infer_task(task_type: str) -> str:
    if task_type == "kRegressor":
        return "regression"
    if task_type == "kBinaryClf":
        return "binary"
    raise NotImplementedError(
        f"Unsupported task_type {task_type!r}; v1 supports kRegressor and "
        "kBinaryClf only (no multiclass)."
    )


def load_model(model) -> TreeEnsemble:
    tl = _to_treelite(model)
    j = json.loads(tl.dump_as_json())
    was_averaging = _standardize_averaging_ensemble(j)  # RandomForest / ExtraTrees -> additive form

    # Use float64 for threshold and leaf output to avoid precision issues.
    return TreeEnsemble(
        trees=_extract_trees(j),
        n_features=int(j["num_feature"]),
        base_scores=tuple(float(b) for b in j.get("base_scores", [])),
        threshold_type="float64",
        leaf_output_type="float64",
        comparison_op=_model_comparison_op(j),
        task=_infer_task(j["task_type"]),
        # The averaging forests (RandomForest / ExtraTrees) reject NaN inputs, so
        # they get no NaN bin in the sweep and no NaN section in PDP results.
        supports_nan=not was_averaging,
        # Source split precision (XGBoost float32, LightGBM / sklearn float64); inputs
        # are rounded to it so routing matches the native model. See prepare_input.
        input_threshold_type=j.get("threshold_type", "float64"),
    )
