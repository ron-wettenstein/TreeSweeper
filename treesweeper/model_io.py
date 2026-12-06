"""Parse a gradient-boosted tree model into our internal :class:`TreeEnsemble`
(structural analysis; prediction goes through its float64 treelite rebuild).

Supported: XGBoost, LightGBM, scikit-learn HistGradientBoosting, and scikit-learn
RandomForest / ExtraTrees — regression and binary classification (missing values via
learned default directions). Categorical splits are parsed and routed like the native
model, but only numerically split features are swept (see
``TreeEnsemble.splits_by_feature``). Gradient-boosted models are already
additive (sum-of-trees). Averaging ensembles (RandomForest / ExtraTrees, LightGBM's
``rf`` mode) are converted to the same additive form by
:func:`_standardize_averaging_ensemble`, so the rest of the pipeline is identical. The
split comparison may be ``<`` (XGBoost) or ``<=`` (the others); it is detected and
threaded through. The model's output transform becomes ``TreeEnsemble.link`` (identity,
sigmoid, or exp); other transforms and multiclass are rejected.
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


def _standardize_averaging_ensemble(j: dict) -> None:
    """Rewrite an averaging forest (scikit-learn RandomForest / ExtraTrees, LightGBM
    ``boosting_type="rf"``) JSON *in place* into the standard additive (sum-of-trees)
    form the rest of the pipeline expects:

      * fold the averaging weight ``1/T`` into every leaf, so summing the ``T`` trees
        reproduces the mean; a scalar-leaf forest keeps its task, output transform and
        base score (LightGBM's rf mode applies its sigmoid / exp to the averaged margin);
      * for a scikit-learn 2-class classifier, replace each vector leaf ``[p0, p1]`` with
        the positive-class probability ``p1`` -- already a probability, so the link is
        identity (no sigmoid), which is correct for a forest -- and flip the metadata to
        a single-output ``kRegressor`` with zero base score.

    No-op for models that are already additive (``average_tree_output`` falsy)."""
    if not j.get("average_tree_output"):
        return

    n_tree = len(j["trees"])
    has_vector_leaves = j["task_type"] == "kMultiClf"  # scikit-learn forest classifier
    if has_vector_leaves and j.get("num_class", [1])[0] != 2:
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

    j["average_tree_output"] = False     # now a plain sum of trees
    if not has_vector_leaves:
        return
    j["task_type"] = "kRegressor"        # identity link downstream (no sigmoid)
    j["num_class"] = [1]
    j["num_target"] = 1
    j["leaf_vector_shape"] = [1, 1]
    j["postprocessor"] = "identity"
    j["base_scores"] = [0.0]
    j["target_id"] = [0] * n_tree
    j["class_id"] = [0] * n_tree


def _is_sklearn_forest(model) -> bool:
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        ExtraTreesRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )

    return isinstance(
        model,
        (RandomForestRegressor, RandomForestClassifier, ExtraTreesRegressor, ExtraTreesClassifier),
    )


def _restore_hist_gradient_boosting_log_link(model, j: dict) -> None:
    """treelite's scikit-learn importer drops HistGradientBoostingRegressor's log link
    (``loss="poisson"`` / ``"gamma"`` arrive with an identity postprocessor, which would
    score the model on the log scale). Restore it *in place*."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    if isinstance(model, HistGradientBoostingRegressor) and model.loss in ("poisson", "gamma"):
        j["postprocessor"] = "exponential"


def _is_categorical_node(nd: dict) -> bool:
    return nd.get("node_type") == "categorical_test_node" or "category_list" in nd


def _model_comparison_op(j: dict) -> str:
    ops = {
        nd.get("comparison_op", "<")
        for t in j["trees"]
        for nd in t["nodes"]
        if "split_feature_id" in nd and not _is_categorical_node(nd)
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
        is_categorical = np.zeros(n, dtype=bool)
        categories_of_node: dict[int, list[int]] = {}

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
            feature[i] = int(nd["split_feature_id"])
            l = idmap[nd["left_child"]]
            r = idmap[nd["right_child"]]
            default_left[i] = bool(nd.get("default_left", False))
            if _is_categorical_node(nd):
                # Normalize to "listed categories go left": a list routed right (XGBoost)
                # swaps the children and flips the NaN direction -- same routing.
                if nd.get("category_list_right_child", False):
                    l, r = r, l
                    default_left[i] = not default_left[i]
                is_categorical[i] = True
                threshold[i] = np.nan
                categories_of_node[i] = sorted({int(c) for c in nd["category_list"]})
            else:
                threshold[i] = float(nd["threshold"])
            left[i] = l
            right[i] = r
            parent[l] = i
            parent[r] = i

        category_counts = np.zeros(n, dtype=np.int64)
        for i, categories in categories_of_node.items():
            category_counts[i] = len(categories)
        category_offsets = np.concatenate(([0], np.cumsum(category_counts)))
        category_values = np.array(
            [c for i in sorted(categories_of_node) for c in categories_of_node[i]],
            dtype=np.int64,
        )
        trees.append(Tree(
            feature, threshold, left, right, default_left, leaf_value, parent,
            is_categorical, category_offsets, category_values,
        ))
    _check_split_kinds(trees)
    return trees


def _check_split_kinds(trees: list[Tree]) -> None:
    """A feature must be split either numerically (swept) or categorically (not swept,
    its splits are plain routing) -- never both, which no supported library produces."""
    numerical = {int(f) for t in trees for f in t.feature[(t.feature >= 0) & ~t.is_categorical]}
    categorical = {int(f) for t in trees for f in t.feature[t.is_categorical]}
    mixed = numerical & categorical
    if mixed:
        raise NotImplementedError(
            f"Features {sorted(mixed)} have both numerical and categorical splits."
        )


def _infer_task(task_type: str) -> str:
    if task_type == "kRegressor":
        return "regression"
    if task_type == "kBinaryClf":
        return "binary"
    raise NotImplementedError(
        f"Unsupported task_type {task_type!r}; v1 supports kRegressor and "
        "kBinaryClf only (no multiclass)."
    )


# treelite output transform ("postprocessor") -> inverse link (see TreeEnsemble.link)
_LINK_OF_POSTPROCESSOR = {"identity": "identity", "sigmoid": "sigmoid", "exponential": "exp"}


def _infer_link(j: dict) -> str:
    postprocessor = j.get("postprocessor", "identity")
    link = _LINK_OF_POSTPROCESSOR.get(postprocessor)
    if link is None:
        raise NotImplementedError(
            f"Unsupported output transform {postprocessor!r} (e.g. XGBoost binary:hinge, "
            "LightGBM cross_entropy_lambda or reg_sqrt); supported: identity, sigmoid, "
            "exponential."
        )
    if link == "sigmoid" and float(j.get("sigmoid_alpha", 1.0)) != 1.0:
        raise NotImplementedError(
            f"Scaled sigmoid output (sigmoid_alpha={j['sigmoid_alpha']}, e.g. LightGBM "
            "sigmoid != 1) is not supported."
        )
    if j["task_type"] == "kBinaryClf" and link != "sigmoid":
        raise NotImplementedError(
            f"Binary classifier with output transform {postprocessor!r} (e.g. XGBoost "
            "binary:logitraw) is not supported; use a logistic objective."
        )
    return link


def load_model(model) -> TreeEnsemble:
    tl = _to_treelite(model)
    j = json.loads(tl.dump_as_json())
    _restore_hist_gradient_boosting_log_link(model, j)
    _standardize_averaging_ensemble(j)  # RandomForest / ExtraTrees / LightGBM rf -> additive form

    # Use float64 for threshold and leaf output to avoid precision issues.
    return TreeEnsemble(
        trees=_extract_trees(j),
        n_features=int(j["num_feature"]),
        base_scores=tuple(float(b) for b in j.get("base_scores", [])),
        threshold_type="float64",
        leaf_output_type="float64",
        comparison_op=_model_comparison_op(j),
        task=_infer_task(j["task_type"]),
        link=_infer_link(j),
        # scikit-learn's averaging forests (RandomForest / ExtraTrees) reject NaN inputs,
        # so they get no NaN bin in the sweep and no NaN section in PDP results.
        # (LightGBM's rf mode routes NaN via default directions like any LightGBM model.)
        supports_nan=not _is_sklearn_forest(model),
        # Source split precision (XGBoost float32, LightGBM / sklearn float64); inputs
        # are rounded to it so routing matches the native model. See prepare_input.
        input_threshold_type=j.get("threshold_type", "float64"),
    )
